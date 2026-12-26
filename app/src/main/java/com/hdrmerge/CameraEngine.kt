package com.hdrmerge

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import java.util.concurrent.Executor
import android.hardware.camera2.params.MeteringRectangle
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Size
import android.view.Surface
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.delay
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withTimeout
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.ConcurrentHashMap
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.pow
import kotlin.math.roundToInt

/** satu kemungkinan keluaran RAW (format + ukuran) */
data class RawOpt(val format: Int, val size: Size) {
    val label get() = "${fmtName(format)} ${size.width}x${size.height}"
}

data class LensInfo(
    val id: String, val label: String, val raw: Boolean, val manual: Boolean,
    val isoMin: Int, val isoMax: Int, val expMin: Long, val expMax: Long,
    val rawOpts: List<RawOpt>, val sensorDeg: Int, val af: Boolean,
    val minFocus: Float = 0f, val flash: Boolean = false, val aeStep: Float = 0.1667f, val aeMin: Int = 0, val aeMax: Int = 0,
)

/** satu frame burst: waktu rana (ns), ISO, EV target relatif frame dasar */
data class Shot(val expNs: Long, val iso: Int, val ev: Float)

fun fmtName(f: Int) = when (f) {
    ImageFormat.RAW_SENSOR -> "RAW_SENSOR"; ImageFormat.RAW10 -> "RAW10"; ImageFormat.RAW12 -> "RAW12"
    ImageFormat.YUV_420_888 -> "YUV"; else -> "fmt$f"
}

/** Camera2 tanpa UI. Semua callback kamera di thread "cam", penulisan frame di thread "io". */
class CameraEngine(ctx: Context, private val log: (String) -> Unit) {
    private val mgr = ctx.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val camThread = HandlerThread("cam").apply { start() }
    private val ioThread = HandlerThread("io").apply { start() }
    private val handler = Handler(camThread.looper)
    private val io = Handler(ioThread.looper)

    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var rawReader: ImageReader? = null
    private var yuvReader: ImageReader? = null
    private var yuvInSession = false
    private var previewSurface: Surface? = null
    private var chars: CameraCharacteristics? = null
    private var opt: RawOpt? = null
    var lens: LensInfo? = null; private set
    var previewSize: Size? = null; private set
    @Volatile var fullSensor = true              // v33: coba mode sesi vendor 40971 (RAW10 4656x3496 penuh di OnePlus 8)
    var sessionMode = 0; private set

    // kontrol viewfinder / burst (dipertahankan antar pembukaan kamera)
    @Volatile var focusMode = 0                 // 0 = AF kontinu, 1 = manual (focusDist dioptri), 2 = AF sentuh (kunci di titik ketukan)
    @Volatile var focusDist = 0f
    @Volatile var aeComp = 0                    // indeks kompensasi EV (satuan CONTROL_AE_COMPENSATION_STEP)
    @Volatile var nrOn = false                  // noise reduction + edge enhancement dari kamera saat burst (bawaan MATI: NR dikerjakan saat merge/Studio)
    @Volatile var flashOn = false               // senter menyala terus selama viewfinder + burst (cahaya konsisten antar frame)
    private var afRegion: MeteringRectangle? = null
    @Volatile var lscOn = true                  // v24: koreksi lens shading dari peta kamera
    @Volatile var antiVeil = true               // v24: anti-kabut saat merge

    @Volatile var lastResult: TotalCaptureResult? = null; private set
    @Volatile var hist = IntArray(256); private set          // histogram luma viewfinder (YUV kecil) untuk rencana bracket

    // ---------------------------------------------------------------- daftar lensa
    fun lenses(): List<LensInfo> = mgr.cameraIdList.mapNotNull { id ->
        runCatching {
            val c = mgr.getCameraCharacteristics(id)
            if (c.get(CameraCharacteristics.LENS_FACING) != CameraMetadata.LENS_FACING_BACK) return@runCatching null
            val caps = c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
            val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
            val rawOpts = listOf(ImageFormat.RAW10, ImageFormat.RAW_SENSOR, ImageFormat.RAW12).flatMap { f ->
                (runCatching { map.getOutputSizes(f) }.getOrNull() ?: emptyArray()).sortedByDescending { it.width * it.height }.map { RawOpt(f, it) }
            }
            val rawOk = CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_RAW in caps && rawOpts.isNotEmpty()
            // v42: tanpa RAW (mis. Sony XZ2): YUV, maksimal ~12,6 MP (memori), 4:3 didahulukan
            val yuvOpts = (runCatching { map.getOutputSizes(ImageFormat.YUV_420_888) }.getOrNull() ?: emptyArray())
                .filter { it.width >= 1280 && it.width % 2 == 0 && it.height % 2 == 0 && it.width.toLong() * it.height <= 12_600_000L }
                .sortedWith(compareBy<Size>({ abs(it.width.toFloat() / it.height - 4f / 3f) > 0.02f }, { -(it.width * it.height) }))
                .take(4).map { RawOpt(ImageFormat.YUV_420_888, it) }
            val opts = if (rawOk) rawOpts else yuvOpts
            val f = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 0f
            val phys = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
            val eq = if (phys != null && f > 0) (f * 43.27f / hypot(phys.width, phys.height)).roundToInt() else 0
            val iso = c.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
            val exp = c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
            val afModes = c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: IntArray(0)
            LensInfo(
                id, if (eq > 0) "${eq}mm" else "Kamera $id",
                rawOk,
                CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR in caps,
                iso?.lower ?: 100, iso?.upper ?: 1600, exp?.lower ?: 100_000L, exp?.upper ?: 500_000_000L,
                opts, c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90,
                CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE in afModes,
                c.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f,
                c.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true,
                c.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toFloat() ?: 0.1667f,
                c.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE)?.lower ?: 0,
                c.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE)?.upper ?: 0,
            )
        }.onFailure { log("lensa $id: ${it.message}") }.getOrNull()
    }

    // ---------------------------------------------------------------- buka / tutup
    @SuppressLint("MissingPermission")
    suspend fun open(l: LensInfo, o: RawOpt, tex: SurfaceTexture) {
        close()
        val c = mgr.getCameraCharacteristics(l.id); chars = c; lens = l; opt = o
        val dev = suspendCancellableCoroutine<CameraDevice> { cont ->
            mgr.openCamera(l.id, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) { if (cont.isActive) cont.resume(d) else d.close() }
                override fun onDisconnected(d: CameraDevice) { d.close(); log("kamera terputus"); if (cont.isActive) cont.resumeWithException(RuntimeException("kamera terputus")) }
                override fun onError(d: CameraDevice, e: Int) { d.close(); log("kamera galat $e"); if (cont.isActive) cont.resumeWithException(RuntimeException("openCamera galat $e")) }
            }, handler)
        }
        device = dev
        val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
        val ar = o.size.width.toFloat() / o.size.height
        val pv = map.getOutputSizes(SurfaceTexture::class.java)
            .filter { abs(it.width.toFloat() / it.height - ar) < 0.02f && it.width <= 1920 && it.height <= 1440 }
            .maxByOrNull { it.width * it.height } ?: Size(1440, 1080)
        tex.setDefaultBufferSize(pv.width, pv.height)
        previewSize = pv
        val ps = Surface(tex); previewSurface = ps
        val rr = ImageReader.newInstance(o.size.width, o.size.height, o.format, if (o.format == ImageFormat.YUV_420_888) 6 else 10); rawReader = rr
        val ys = map.getOutputSizes(ImageFormat.YUV_420_888)
            .filter { abs(it.width.toFloat() / it.height - ar) < 0.02f && it.width >= 320 }.minByOrNull { it.width * it.height }
        val yr = ImageReader.newInstance(ys?.width ?: 640, ys?.height ?: 480, ImageFormat.YUV_420_888, 2); yuvReader = yr
        var n = 0
        yr.setOnImageAvailableListener({ r ->
            val img = r.acquireLatestImage() ?: return@setOnImageAvailableListener
            try {
                if (n++ % 4 == 0) {
                    val p = img.planes[0]; val b = p.buffer; val h = IntArray(256)
                    for (y in 0 until img.height step 4) for (x in 0 until img.width step 4) h[b.get(y * p.rowStride + x * p.pixelStride).toInt() and 255]++
                    hist = h
                }
            } finally { img.close() }
        }, io)
        // v33: 40971 dulu (hanya preview+RAW = susunan yang terbukti di PRO_RAW10), lalu mode biasa
        val vendor = fullSensor && Build.MANUFACTURER.equals("OnePlus", true) && o.format == ImageFormat.RAW10 && o.size.width >= 4600
        var s: CameraCaptureSession? = null
        if (vendor) {
            s = runCatching { withTimeout(4000) { makeSession(listOf(ps, rr.surface), VENDOR_MODE) } }
                .onFailure { log("mode sesi $VENDOR_MODE ditolak (${it.message}); pakai mode 0") }.getOrNull()
        }
        if (s != null) { sessionMode = VENDOR_MODE; yuvInSession = false; hist = IntArray(256) }
        else {
            sessionMode = 0
            s = try { yuvInSession = true; makeSession(listOf(ps, yr.surface, rr.surface)) }
            catch (e: Exception) { log("sesi preview+YUV+RAW gagal (${e.message}); coba tanpa YUV"); yuvInSession = false; makeSession(listOf(ps, rr.surface)) }
        }
        session = s
        log("mode sesi: $sessionMode")
        log("lensa ${l.label} (id ${l.id}) terbuka: ${o.label}, preview ${pv.width}x${pv.height}, analisis ${if (yuvInSession) "${yr.width}x${yr.height}" else "mati"}, manual ${l.manual}")
    }

    private suspend fun makeSession(s: List<Surface>, opMode: Int = 0): CameraCaptureSession = suspendCancellableCoroutine { cont ->
        val cb = object : CameraCaptureSession.StateCallback() {
            override fun onConfigured(cs: CameraCaptureSession) { if (cont.isActive) cont.resume(cs) }
            override fun onConfigureFailed(cs: CameraCaptureSession) { if (cont.isActive) cont.resumeWithException(RuntimeException("konfigurasi sesi gagal")) }
        }
        try {
            if (opMode == 0) {
                @Suppress("DEPRECATION")
                device!!.createCaptureSession(s, cb, handler)
            } else {
                @Suppress("WrongConstant")
                val cfg = SessionConfiguration(opMode, s.map { OutputConfiguration(it) }, Executor { r -> handler.post(r) }, cb)
                device!!.createCaptureSession(cfg)
            }
        } catch (e: Exception) { if (cont.isActive) cont.resumeWithException(e) }
    }

    fun close() {
        runCatching { session?.close() }; runCatching { device?.close() }
        runCatching { rawReader?.close() }; runCatching { yuvReader?.close() }; runCatching { previewSurface?.release() }
        session = null; device = null; rawReader = null; yuvReader = null; previewSurface = null; lastResult = null
    }

    fun release() { close(); camThread.quitSafely(); ioThread.quitSafely() }

    // ---------------------------------------------------------------- preview
    /** manual != null (mode Pro): viewfinder memakai ISO/rana manual (rana dibatasi 1/15 s, sisanya lewat ISO, agar tetap lancar) */
    fun startPreview(manual: Shot?) {
        val d = device ?: return; val s = session ?: return; val l = lens ?: return
        val b = d.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
        previewSurface?.let { b.addTarget(it) }
        if (yuvInSession) yuvReader?.let { b.addTarget(it.surface) }
        b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        applyFocus(b, l)
        if (flashOn && l.flash) b.set(CaptureRequest.FLASH_MODE, CameraMetadata.FLASH_MODE_TORCH)
        if (manual != null && l.manual) {
            val t = minOf(manual.expNs, 66_000_000L); val iso = (manual.iso * manual.expNs.toDouble() / t).roundToInt().coerceIn(l.isoMin, l.isoMax)
            b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, t); b.set(CaptureRequest.SENSOR_SENSITIVITY, iso)
        } else {
            b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
            b.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, aeComp.coerceIn(l.aeMin, l.aeMax))
        }
        runCatching {
            s.setRepeatingRequest(b.build(), object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(cs: CameraCaptureSession, rq: CaptureRequest, r: TotalCaptureResult) { lastResult = r }
            }, handler)
        }.onFailure { log("preview gagal: ${it.message}") }
    }

    private fun applyFocus(b: CaptureRequest.Builder, l: LensInfo) {
        if (!l.af) return
        when (focusMode) {
            1 -> { b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF); b.set(CaptureRequest.LENS_FOCUS_DISTANCE, focusDist.coerceIn(0f, l.minFocus)) }
            2 -> { b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_AUTO); afRegion?.let { b.set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(it)) } }
            else -> b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        }
    }

    /** ketuk di viewfinder (u, v 0..1, tegak): fokus ke titik itu lalu kunci. Koordinat tegak -> koordinat sensor menurut orientasi sensor */
    fun tapFocus(u: Float, v: Float, manual: Shot?) {
        val d = device ?: return; val s = session ?: return; val l = lens ?: return; val c = chars ?: return
        if (!l.af) return
        val a = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: return
        val (sx, sy) = when (l.sensorDeg) { 90 -> v to 1f - u; 270 -> (1f - v) to u; 180 -> (1f - u) to (1f - v); else -> u to v }
        val r = (0.07f * minOf(a.width(), a.height())).toInt()
        val x = (a.left + sx * a.width()).toInt().coerceIn(a.left + r, a.right - r - 1); val y = (a.top + sy * a.height()).toInt().coerceIn(a.top + r, a.bottom - r - 1)
        afRegion = MeteringRectangle(x - r, y - r, 2 * r, 2 * r, MeteringRectangle.METERING_WEIGHT_MAX - 1)
        focusMode = 2
        startPreview(manual)
        runCatching {
            val b = d.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
            previewSurface?.let { b.addTarget(it) }
            applyFocus(b, l); b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_START)
            s.capture(b.build(), null, handler)
        }.onFailure { log("fokus sentuh gagal: ${it.message}") }
    }

    fun autoFocus() { focusMode = 0; afRegion = null }

    /** kompensasi AE untuk satu frame (kamera tanpa kontrol manual): EV frame + EV yang diatur pengguna */
    private fun compFor(sh: Shot, l: LensInfo, user: Int = aeComp): Int = (user + (sh.ev / l.aeStep).roundToInt()).coerceIn(l.aeMin, l.aeMax)

    /** eksposur viewfinder saat ini (AE) sebagai frame dasar */
    fun meterShot(): Shot {
        val r = lastResult
        return Shot(r?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 33_000_000L, r?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 400, 0f)
    }

    // ---------------------------------------------------------------- burst
    /** menangkap semua `shots` berurutan sebagai RAW; tiap frame -> f_<ts>.raw + f_<ts>.json (metadata lengkap) di `dir` */
    suspend fun burst(shots: List<Shot>, dir: File, orient: Int, onFrame: (Int) -> Unit = {}): Int {
        val s = session ?: error("kamera belum siap"); val d = device!!; val rr = rawReader!!; val l = lens!!; val o = opt!!
        dir.mkdirs()
        val n = shots.size
        val files = ConcurrentHashMap<Long, IntArray>()                     // ts -> [rowStride, pixelStride, w, h, bytes]
        val results = ConcurrentHashMap<Long, TotalCaptureResult>()
        var failed = 0
        val done = CompletableDeferred<Unit>()
        fun check() { if (files.size + failed >= n && results.size + failed >= n) done.complete(Unit) }
        rr.setOnImageAvailableListener({ r ->
            val img = runCatching { r.acquireNextImage() }.getOrNull() ?: return@setOnImageAvailableListener
            try {
                val p = img.planes[0]; val b = p.buffer; b.rewind(); val bytes = b.remaining()
                FileOutputStream(File(dir, "f_${img.timestamp}.raw")).channel.use { ch -> while (b.hasRemaining()) ch.write(b) }
                // v33: validasi buffer (cukup panjang dan tidak kosong); tata letak diperiksa lagi di Python
                var any = false; var k = 0
                while (!any && k < minOf(bytes, 200_000)) { any = b.get(k).toInt() != 0; k += 97 }
                val yuv = img.format == ImageFormat.YUV_420_888
                if (yuv) {                                                   // v42: bidang U dan V ditulis sesudah Y
                    FileOutputStream(File(dir, "f_${img.timestamp}.raw"), true).channel.use { ch ->
                        for (k2 in 1..2) { val bb = img.planes[k2].buffer; bb.rewind(); while (bb.hasRemaining()) ch.write(bb) }
                    }
                }
                if (any && bytes >= p.rowStride) {
                    files[img.timestamp] = if (yuv) intArrayOf(p.rowStride, p.pixelStride, img.width, img.height, bytes,
                        img.planes[1].rowStride, img.planes[1].pixelStride, img.planes[1].buffer.limit(),
                        img.planes[2].rowStride, img.planes[2].pixelStride, img.planes[2].buffer.limit())
                    else intArrayOf(p.rowStride, p.pixelStride, img.width, img.height, bytes)
                    onFrame(files.size)
                }
                else { failed++; File(dir, "f_${img.timestamp}.raw").delete(); log("frame dibuang: buffer kosong/pendek ($bytes byte)") }
            } catch (e: Exception) { log("tulis frame gagal: $e") } finally { img.close() }
            check()
        }, io)
        val minFd = runCatching { chars!!.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!.getOutputMinFrameDuration(o.format, o.size) }.getOrDefault(0L)
        val focus = lastResult?.get(CaptureResult.LENS_FOCUS_DISTANCE)
        val srgbCurve = o.format == ImageFormat.YUV_420_888 &&
            (chars!!.get(CameraCharacteristics.TONEMAP_AVAILABLE_TONE_MAP_MODES) ?: IntArray(0)).contains(CameraMetadata.TONEMAP_MODE_PRESET_CURVE)
        val reqs = shots.map { sh ->
            d.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                addTarget(rr.surface); previewSurface?.let { addTarget(it) }
                set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
                if (l.manual) {
                    set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                    set(CaptureRequest.SENSOR_EXPOSURE_TIME, sh.expNs); set(CaptureRequest.SENSOR_SENSITIVITY, sh.iso)
                    set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(sh.expNs, minFd))
                } else {
                    set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                    set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, compFor(sh, l))
                }
                if (srgbCurve) {                                              // v42: kurva nada diketahui -> bisa dibalik tepat
                    set(CaptureRequest.TONEMAP_MODE, CameraMetadata.TONEMAP_MODE_PRESET_CURVE)
                    set(CaptureRequest.TONEMAP_PRESET_CURVE, CameraMetadata.TONEMAP_PRESET_CURVE_SRGB)
                }
                if (l.af && focusMode == 1) {                                 // fokus manual
                    set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF); set(CaptureRequest.LENS_FOCUS_DISTANCE, focusDist.coerceIn(0f, l.minFocus))
                } else if (l.af && focus != null) {                           // fokus dikunci: semua frame sama tajam di bidang yang sama
                    set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF); set(CaptureRequest.LENS_FOCUS_DISTANCE, focus)
                }
                if (flashOn && l.flash) set(CaptureRequest.FLASH_MODE, CameraMetadata.FLASH_MODE_TORCH)
                if ((chars!!.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_LENS_SHADING_MAP_MODES) ?: IntArray(0)).contains(CameraMetadata.STATISTICS_LENS_SHADING_MAP_MODE_ON))
                    set(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE, CameraMetadata.STATISTICS_LENS_SHADING_MAP_MODE_ON)
                if (o.format != ImageFormat.YUV_420_888) {                    // YUV: biarkan NR / edge bawaan ISP
                    val nrWant = if (nrOn) CameraMetadata.NOISE_REDUCTION_MODE_FAST else CameraMetadata.NOISE_REDUCTION_MODE_OFF
                    if ((chars!!.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES) ?: IntArray(0)).contains(nrWant)) set(CaptureRequest.NOISE_REDUCTION_MODE, nrWant)
                    val edgeWant = if (nrOn) CameraMetadata.EDGE_MODE_FAST else CameraMetadata.EDGE_MODE_OFF
                    if ((chars!!.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES) ?: IntArray(0)).contains(edgeWant)) set(CaptureRequest.EDGE_MODE, edgeWant)
                }
            }.build()
        }
        val t0 = System.currentTimeMillis()
        val cb = object : CameraCaptureSession.CaptureCallback() {
            override fun onCaptureCompleted(cs: CameraCaptureSession, rq: CaptureRequest, r: TotalCaptureResult) {
                r.get(CaptureResult.SENSOR_TIMESTAMP)?.let { results[it] = r }; check()
            }
            override fun onCaptureFailed(cs: CameraCaptureSession, rq: CaptureRequest, f: CaptureFailure) {
                failed++; log("frame gagal: alasan ${f.reason}"); check()
            }
        }
        if (l.manual) s.captureBurst(reqs, cb, handler)
        else {                                                                // v42: AE perlu waktu mengikuti kompensasi EV sebelum tiap frame
            val old = aeComp
            try {
                for (k in reqs.indices) { aeComp = compFor(shots[k], l, old); startPreview(null); delay(700); s.capture(reqs[k], cb, handler) }
                delay(300)
            } finally { aeComp = old; startPreview(null) }
        }
        val budget = 6000L + shots.sumOf { it.expNs } / 1_000_000L * 3 + 1500L * n
        try { withTimeout(budget) { done.await() } }
        catch (e: Exception) { log("burst timeout ${budget} ms: frame ${files.size}/$n, hasil ${results.size}/$n") }
        finally { rr.setOnImageAvailableListener(null, null) }
        val ms = System.currentTimeMillis() - t0
        val c = chars!!; var ok = 0
        files.keys.sorted().forEachIndexed { i, ts ->
            val info = files[ts]!!; val r = results[ts]
            if (r == null) { log("frame ts $ts tanpa metadata: dibuang"); File(dir, "f_$ts.raw").delete(); return@forEachIndexed }
            val mj = meta(c, r, info, o.format, orient, i, shots.getOrNull(i)?.ev ?: 0f)
            if (info.size >= 11) {
                mj.put("planes", JSONArray(listOf(JSONArray(listOf(info[0], info[1], info[4])), JSONArray(listOf(info[5], info[6], info[7])), JSONArray(listOf(info[8], info[9], info[10])))))
                if (srgbCurve) mj.put("tonemap", "srgb")
            }
            File(dir, "f_$ts.json").writeText(mj.toString(1)); ok++
        }
        log("burst: $ok/$n frame dalam $ms ms (${o.label}, buffer ${files.values.firstOrNull()?.get(4) ?: 0} byte, rowStride ${files.values.firstOrNull()?.get(0) ?: 0})")
        return ok
    }

    private fun meta(c: CameraCharacteristics, r: TotalCaptureResult, info: IntArray, fmt: Int, orient: Int, idx: Int, ev: Float): JSONObject {
        val black: List<Double> = r.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)?.map { it.toDouble() }
            ?: c.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.let { p ->
                listOf(p.getOffsetForIndex(0, 0), p.getOffsetForIndex(1, 0), p.getOffsetForIndex(0, 1), p.getOffsetForIndex(1, 1)).map { it.toDouble() }
            } ?: List(4) { 64.0 }
        val white = r.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL) ?: c.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)
            ?: if (fmt == ImageFormat.RAW12) 4095 else 1023
        val neutral: List<Double> = r.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)?.map { it.toDouble() }
            ?: r.get(CaptureResult.COLOR_CORRECTION_GAINS)?.let { g -> val gg = (g.greenEven + g.greenOdd) / 2.0; listOf(gg / g.red, 1.0, gg / g.blue) }
            ?: listOf(0.5, 1.0, 0.7)
        val il1 = c.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1) ?: 21
        val il2 = c.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2)?.toInt() ?: 0
        val t1 = c.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1); val t2 = c.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2)
        val useT2 = il2 == 21 && t2 != null && il1 != 21                       // pilih matriks D65 bila ada
        val tr = if (useT2) t2 else t1
        val cm: List<Double> = tr?.let { m -> (0 until 9).map { k -> m.getElement(k % 3, k / 3).toDouble() } }
            ?: listOf(3.2404542, -1.5371385, -0.4985314, -0.969266, 1.8760108, 0.041556, 0.0556434, -0.2040259, 1.0572252)
        return JSONObject().apply {
            put("format", fmtName(fmt)); put("w", info[2]); put("h", info[3]); put("rowStride", info[0]); put("pixelStride", info[1]); put("bytes", info[4])
            put("cfa", c.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT) ?: 0)
            put("black", JSONArray(black)); put("white", white); put("neutral", JSONArray(neutral))
            put("cm", JSONArray(cm)); put("illum", if (useT2) il2 else il1)
            put("iso", r.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0); put("exp_ns", r.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L)
            put("frame_ns", r.get(CaptureResult.SENSOR_FRAME_DURATION) ?: 0L); put("ev", ev.toDouble()); put("idx", idx)
            put("focus", (r.get(CaptureResult.LENS_FOCUS_DISTANCE) ?: -1f).toDouble())
            put("aperture", (r.get(CaptureResult.LENS_APERTURE) ?: 0f).toDouble())
            put("orient", orient); put("make", Build.MANUFACTURER); put("model", Build.MODEL); put("camera", lens?.id ?: "")
            put("ts", r.get(CaptureResult.SENSOR_TIMESTAMP) ?: 0L)
            // v24: data kalibrasi untuk Wave A
            put("antiveil", antiVeil)
            put("il1", il1); put("il2", il2)
            fun mat(t: android.hardware.camera2.params.ColorSpaceTransform?, key: String) {
                if (t != null) put(key, JSONArray((0 until 9).map { k -> t.getElement(k % 3, k / 3).toDouble() }))
            }
            mat(t1, "cm1"); mat(t2, "cm2")
            mat(c.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX1), "fm1"); mat(c.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX2), "fm2")
            r.get(CaptureResult.COLOR_CORRECTION_GAINS)?.let { g -> put("gains", JSONArray(listOf(g.red, g.greenEven, g.greenOdd, g.blue).map { it.toDouble() })) }
            r.get(CaptureResult.SENSOR_NOISE_PROFILE)?.let { np -> put("noise", JSONArray(np.map { JSONArray(listOf(it.first.toDouble(), it.second.toDouble())) })) }
            put("lsc_applied", c.get(CameraCharacteristics.SENSOR_INFO_LENS_SHADING_APPLIED) == true)
            val map = r.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP)
            if (lscOn && map != null) {
                val g = JSONArray()
                for (row in 0 until map.rowCount) for (col in 0 until map.columnCount) for (ch in 0 until 4) g.put(map.getGainFactor(ch, col, row).toDouble())
                put("lsc", JSONObject().put("cols", map.columnCount).put("rows", map.rowCount).put("g", g))
            }
        }
    }

    // ---------------------------------------------------------------- diagnostik RAW
    /** semua karakteristik lensa sebagai teks (untuk laporan diagnostik) */
    @Suppress("UNCHECKED_CAST")
    fun dumpChars(id: String): String {
        val c = mgr.getCameraCharacteristics(id); val sb = StringBuilder()
        sb.append("perangkat: ${Build.MANUFACTURER} ${Build.MODEL} Android ${Build.VERSION.RELEASE} (SDK ${Build.VERSION.SDK_INT})\nkamera $id\n")
        if (Build.VERSION.SDK_INT >= 28) sb.append("kamera fisik: ${c.physicalCameraIds}\n")
        for (k in c.keys) sb.append(k.name).append(" = ").append(valStr(c.get(k as CameraCharacteristics.Key<Any>))).append('\n')
        val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        if (map != null) for (f in listOf(ImageFormat.RAW_SENSOR, ImageFormat.RAW10, ImageFormat.RAW12, ImageFormat.YUV_420_888)) {
            val sizes = runCatching { map.getOutputSizes(f) }.getOrNull() ?: continue
            for (s in sizes) sb.append("${fmtName(f)} ${s.width}x${s.height}: minFrame ${map.getOutputMinFrameDuration(f, s) / 1e6} ms, stall ${map.getOutputStallDuration(f, s) / 1e6} ms\n")
        }
        return sb.toString()
    }

    @Suppress("UNCHECKED_CAST")
    fun dumpResult(r: TotalCaptureResult?): String {
        if (r == null) return "(tidak ada hasil)"
        val sb = StringBuilder()
        for (k in r.keys) sb.append(k.name).append(" = ").append(valStr(r.get(k as CaptureResult.Key<Any>))).append('\n')
        return sb.toString()
    }

    private fun valStr(v: Any?): String = when (v) {
        null -> "null"; is IntArray -> v.contentToString(); is FloatArray -> v.contentToString(); is LongArray -> v.contentToString()
        is BooleanArray -> v.contentToString(); is ByteArray -> v.contentToString(); is DoubleArray -> v.contentToString()
        is Array<*> -> v.joinToString(prefix = "[", postfix = "]") { valStr(it) }
        else -> v.toString()
    }

    /** satu frame untuk SETIAP format/ukuran RAW lensa ini: <dir>/<FORMAT>_<WxH>/f_*.raw|json + hasil.txt */
    suspend fun diag(l: LensInfo, tex: SurfaceTexture, dir: File, orient: Int) {
        File(dir, "characteristics.txt").writeText(dumpChars(l.id))
        for (o in l.rawOpts) {
            val sub = File(dir, "${fmtName(o.format)}_${o.size.width}x${o.size.height}").apply { mkdirs() }
            try {
                open(l, o, tex); startPreview(null); delay(1800)              // AE menyesuaikan
                val sh = meterShot(); log("diag ${o.label}: ISO ${sh.iso}, ${sh.expNs / 1e6} ms")
                burst(listOf(sh), sub, orient)
                File(sub, "hasil.txt").writeText(dumpResult(lastResult))
            } catch (e: Exception) {
                log("diag ${o.label} GAGAL: $e"); File(sub, "gagal.txt").writeText(e.toString())
            }
        }
    }
}

const val VENDOR_MODE = 40971

/** v33: 9-12 frame, tiga kelompok -1,5 / 0 / +1,5 EV (sisa di atas 9 ditambahkan ke 0 EV) */
fun planNine(base: Shot, l: LensInfo, count: Int, maxNs: Long, shadow: Boolean = false): Pair<List<Shot>, String> {
    val n = count.coerceIn(9, 12)
    // v35 fokus bayangan: 2 x -2 (sorotan), 2 x 0 (acuan), sisanya +2 EV (mengurangi noise di area gelap)
    val evs = if (shadow) List(2) { -2f } + List(2) { 0f } + List(n - 4) { 2f }
              else List(3) { -1.5f } + List(n - 6) { 0f } + List(3) { 1.5f }
    val shots = evs.map { shotFor(base, it, l, maxNs) }
    val txt = "bracket $n frame | pusat ${expStr(base.expNs)} ISO ${base.iso}: " +
        shots.distinct().joinToString { "%+.1f EV = ISO %d %s".format(it.ev, it.iso, expStr(it.expNs)) }
    return shots to txt
}

/** rencana bracket otomatis dari histogram viewfinder: 3-7 frame, langkah 2 EV, frame terpanjang diulang bila bayangan banyak */
fun planAuto(base: Shot, hist: IntArray, l: LensInfo, brightEv: Float = 2f, handheldMaxNs: Long = 66_000_000L): Pair<List<Shot>, String> {
    val tot = hist.sum().coerceAtLeast(1).toFloat()
    val hi = (250..255).sumOf { hist[it] } / tot
    val lo = (0..16).sumOf { hist[it] } / tot
    // PUSAT = eksposur aktif (AE + kompensasi EV yang Anda atur): frame 0 EV persis itu, lalu frame lebih gelap DAN lebih terang di kedua sisinya.
    // Bayangan dinaikkan secara alami lewat frame lebih terang (rana lebih lambat) dalam batas brightEv, bukan lewat angkat bayangan agresif di editor.
    val evs = mutableListOf(-2f, 0f)
    if (hi > 0.03f) evs.add(0, -4f)
    if (brightEv >= 1f) evs.add(if (brightEv >= 2f) 2f else 1f)
    if (brightEv >= 4f && lo > 0.20f) evs.add(4f)
    val shots = evs.map { shotFor(base, it, l, handheldMaxNs) }
    val txt = "pusat %s ISO %d | sorotan clip %.1f%%, gelap %.1f%% -> %d frame: %s".format(expStr(base.expNs), base.iso, 100 * hi, 100 * lo, shots.size,
        shots.joinToString { "%+.0f EV (ISO %d %s)".format(it.ev, it.iso, expStr(it.expNs)) })
    return shots to txt
}

/** n frame berjarak `step` EV di sekitar titik tengah (AE atau manual): ISO TETAP, hanya rana yang bergerak (step 0 = eksposur sama) */
fun planShutter(center: Shot, n: Int, step: Float, l: LensInfo, label: String): Pair<List<Shot>, String> {
    val iso = center.iso.coerceIn(l.isoMin, l.isoMax)
    val shots = (0 until n).map { i ->
        val ev = (i - (n - 1) / 2f) * step
        val t = (center.expNs * 2.0.pow(ev.toDouble())).coerceIn(l.expMin.toDouble(), l.expMax.toDouble()).toLong()
        Shot(t, iso, ev)
    }
    return shots to "%s: ISO %d tetap, %d frame: %s".format(label, iso, n, shots.joinToString { "%+.1f EV %s".format(it.ev, expStr(it.expNs)) })
}

fun shotFor(base: Shot, ev: Float, l: LensInfo, maxNs: Long): Shot {
    var t = base.expNs * 2.0.pow(ev.toDouble()); var iso = base.iso.toDouble()
    val tMax = minOf(maxNs, l.expMax).toDouble()
    if (t > tMax) { iso *= t / tMax; t = tMax }
    if (t < l.expMin) { iso *= t / l.expMin; t = l.expMin.toDouble() }
    return Shot(t.toLong(), iso.roundToInt().coerceIn(l.isoMin, l.isoMax), ev)
}

fun expStr(ns: Long): String = if (ns >= 250_000_000L) "%.1f s".format(ns / 1e9) else "1/%d s".format((1e9 / ns).roundToInt())
