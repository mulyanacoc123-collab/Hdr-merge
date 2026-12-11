package com.hdrmerge

import android.app.Application
import android.graphics.BitmapFactory
import android.graphics.SurfaceTexture
import android.view.TextureView
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.lifecycle.viewModelScope
import com.chaquo.python.Python
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToLong

/** satu foto yang menunggu diproses (merge + JPEG) di background */
private class CamJob(val dir: File, val stamp: String, val params: String, val presetIdx: Int, val scale: Double, val keepDng: Boolean, val toStudio: Boolean) {
    /** job.json di folder burst: antrean bisa dipulihkan setelah aplikasi tertutup; attempts mencegah ulang tanpa henti bila proses membuat aplikasi mati */
    fun save(attempts: Int) = File(dir, "job.json").writeText(JSONObject().apply {
        put("stamp", stamp); put("params", params); put("preset", presetIdx); put("scale", scale)
        put("keepDng", keepDng); put("toStudio", toStudio); put("attempts", attempts)
    }.toString())

    companion object {
        fun load(dir: File): Pair<CamJob, Int>? = runCatching {
            val o = JSONObject(File(dir, "job.json").readText())
            CamJob(dir, o.getString("stamp"), o.getString("params"), o.optInt("preset"), o.optDouble("scale", 0.5),
                o.optBoolean("keepDng"), false) to o.optInt("attempts")
        }.getOrNull()
    }
}

/** state + logika kamera. Python dipanggil lewat dispatcher yang sama dengan Studio (satu per satu). */
class CamCtl(private val vm: MainVm, private val app: Application) {
    val engine = CameraEngine(app) { log(it) }
    private val camLock = Mutex()
    private val jobs = Channel<CamJob>(Channel.UNLIMITED)
    private val logFile = File(app.filesDir, "camera_log.txt")
    private var tex: SurfaceTexture? = null

    var lenses by mutableStateOf<List<LensInfo>>(emptyList())
    var lensIdx by mutableIntStateOf(0)
    var optIdx by mutableIntStateOf(0)                     // format/ukuran RAW lensa terpilih
    var mode by mutableIntStateOf(0)                       // 0 = FOTO (otomatis), 1 = PRO
    var presetIdx by mutableIntStateOf(0)
    var iso by mutableFloatStateOf(400f)
    var expNs by mutableFloatStateOf(33_000_000f)
    var proFrames by mutableIntStateOf(3)
    var proStep by mutableFloatStateOf(2f)
    var half by mutableStateOf(true)                       // hasil cepat: render setengah resolusi
    var keepDng by mutableStateOf(false)
    var toStudio by mutableStateOf(false)
    var capturing by mutableStateOf(false)
    var queue by mutableIntStateOf(0)
    var thumb by mutableStateOf<ImageBitmap?>(null)
    var lastDng: File? = null; private set
    var status by mutableStateOf("")
    var meter by mutableStateOf("")
    var lines by mutableStateOf<List<String>>(emptyList())
    @Volatile var deviceDeg = 0                            // orientasi HP (OrientationEventListener)

    init {
        recover()
        vm.viewModelScope.launch { for (j in jobs) { process(j); queue -= 1 } }
        vm.viewModelScope.launch {                         // info eksposur viewfinder
            while (isActive) {
                engine.lastResult?.let { r ->
                    val e = r.get(android.hardware.camera2.CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
                    val s = r.get(android.hardware.camera2.CaptureResult.SENSOR_SENSITIVITY) ?: 0
                    meter = "ISO $s · ${if (e > 0) expStr(e) else "-"}"
                }
                delay(500)
            }
        }
    }

    /** saat aplikasi dibuka: burst yang belum selesai diproses ulang (maks. 2 kali percobaan), sisa lainnya dihapus */
    private fun recover() {
        val root = File(app.filesDir, "camera")
        File(root, "last.dng").takeIf { it.exists() }?.let { lastDng = it }
        (root.listFiles() ?: emptyArray()).filter { it.isDirectory }.forEach { d ->
            val j = if (d.name.startsWith("burst_")) CamJob.load(d) else null
            if (j != null && j.second < 2) { queue += 1; jobs.trySend(j.first); log("dipulihkan dari sesi sebelumnya: ${d.name} (percobaan ${j.second + 1})") }
            else { log("dihapus sisa: ${d.name} (${mb(sizeOf(d))} MB)"); d.deleteRecursively() }
        }
        (app.cacheDir.listFiles() ?: emptyArray()).filter { it.name.startsWith("diag_RAW") || it.name.startsWith("mm_") || it.name.startsWith("tmp") }
            .forEach { it.deleteRecursively() }
    }

    private fun sizeOf(f: File): Long = if (f.isDirectory) (f.listFiles() ?: emptyArray()).sumOf { sizeOf(it) } else f.length()
    private fun mb(b: Long) = b / 1_000_000

    /** ukuran data sementara (folder kamera + cache) */
    fun tempMb(): Long = mb(sizeOf(File(app.filesDir, "camera")) + sizeOf(app.cacheDir))

    /** hapus semua data sementara bila antrean kosong (foto yang sudah jadi di Galeri tidak tersentuh) */
    fun cleanTemp() {
        if (queue > 0 || capturing) { status = "Antrean belum kosong"; return }
        val before = tempMb()
        (File(app.filesDir, "camera").listFiles() ?: emptyArray()).filter { it.name != "last.dng" }.forEach { it.deleteRecursively() }
        (app.cacheDir.listFiles() ?: emptyArray()).forEach { it.deleteRecursively() }
        status = "Dibersihkan: ${before - tempMb()} MB"; log(status)
    }

    fun exportLog() {
        vm.viewModelScope.launch {
            val r = withContext(kotlinx.coroutines.Dispatchers.IO) {
                runCatching { val f = File(app.cacheDir, "camera_log_${stampNow()}.txt"); logFile.copyTo(f, true); val p = vm.export(f, f.name, "text/plain"); f.delete(); p }
            }
            status = r.fold({ "Log disimpan: $it" }, { "Gagal menyimpan log: ${it.message}" })
        }
    }

    fun log(s: String) {
        val line = SimpleDateFormat("HH:mm:ss", Locale.US).format(Date()) + " " + s
        runCatching { logFile.appendText(line + "\n"); if (logFile.length() > 2_000_000) logFile.writeText("") }
        vm.viewModelScope.launch { lines = (lines + line).takeLast(200) }
    }

    val lens: LensInfo? get() = lenses.getOrNull(lensIdx)
    val opt: RawOpt? get() = lens?.rawOpts?.getOrNull(optIdx)

    fun loadLenses() {
        if (lenses.isNotEmpty()) return
        lenses = runCatching { engine.lenses() }.onFailure { log("daftar lensa gagal: $it") }.getOrDefault(emptyList())
        log("lensa belakang: " + lenses.joinToString { "${it.id}=${it.label} raw=${it.raw} manual=${it.manual} ISO ${it.isoMin}-${it.isoMax} [${it.rawOpts.joinToString { o -> o.label }}]" })
        if (lenses.isEmpty()) status = "Tidak ada kamera belakang yang terbaca"
    }

    val texListener = object : TextureView.SurfaceTextureListener {
        override fun onSurfaceTextureAvailable(st: SurfaceTexture, w: Int, h: Int) { tex = st; reopen() }
        override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, w: Int, h: Int) {}
        override fun onSurfaceTextureDestroyed(st: SurfaceTexture): Boolean { tex = null; stop(); return true }
        override fun onSurfaceTextureUpdated(st: SurfaceTexture) {}
    }

    fun proShot(): Shot = Shot(expNs.roundToLong(), iso.toInt(), 0f)

    fun reopen() {
        val t = tex ?: return; val l = lens ?: return
        if (!l.raw) { status = "Lensa ${l.label} tidak mendukung RAW (jalur YUV belum dibuat)"; return }
        val o = opt ?: l.rawOpts.first()
        vm.viewModelScope.launch {
            camLock.withLock {
                runCatching { engine.open(l, o, t); engine.startPreview(if (mode == 1) proShot() else null); status = "" }
                    .onFailure { status = "Kamera gagal dibuka: ${it.message}"; log(status) }
            }
        }
    }

    fun stop() { vm.viewModelScope.launch { camLock.withLock { engine.close() } } }
    fun release() { engine.release() }

    fun selectLens(i: Int) { if (i != lensIdx) { lensIdx = i; optIdx = 0; reopen() } }
    fun selectOpt(i: Int) { optIdx = i; reopen() }
    fun switchMode(m: Int) {
        if (m == 1 && mode != 1) { val b = engine.meterShot(); iso = b.iso.toFloat(); expNs = b.expNs.toFloat() }   // Pro mulai dari eksposur otomatis
        mode = m; engine.startPreview(if (m == 1) proShot() else null)
    }
    fun setPro(isoV: Float? = null, exp: Float? = null) {
        isoV?.let { iso = it }; exp?.let { expNs = it }
        if (mode == 1) engine.startPreview(proShot())
    }

    /** TIFF Orientation dari orientasi sensor + orientasi HP (kamera belakang) */
    private fun orientTiff(): Int = when (((lens?.sensorDeg ?: 90) + deviceDeg) % 360) { 90 -> 6; 180 -> 3; 270 -> 8; else -> 1 }

    private fun stampNow() = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    // ---------------------------------------------------------------- memotret
    fun shoot() {
        val l = lens ?: return
        if (capturing || engine.lens == null) return
        capturing = true
        val stamp = stampNow()
        val dir = File(app.filesDir, "camera/burst_$stamp")
        val (shots, txt) = if (mode == 1) planPro(proShot(), proFrames, proStep, l) else planAuto(engine.meterShot(), engine.hist, l)
        val pIdx = presetIdx
        val params = JSONObject().apply { vm.presetVals(pIdx).forEach { (k, v) -> put(k, v.toDouble()) } }.toString()
        log("POTRET ${if (mode == 1) "PRO" else "FOTO"} | lensa ${l.label} | ${opt?.label} | preset ${vm.allPresets.getOrNull(pIdx)?.name} | orientasi ${orientTiff()}")
        log(txt)
        if (!l.manual) log("PERINGATAN: lensa tanpa kontrol manual -> semua frame memakai eksposur otomatis yang sama")
        vm.viewModelScope.launch {
            val n = runCatching { camLock.withLock { engine.burst(shots, dir, orientTiff()) } }
                .onFailure { log("burst GAGAL: $it") }.getOrDefault(0)
            if (mode == 1) engine.startPreview(proShot())
            capturing = false
            if (n >= 2) {
                val job = CamJob(dir, stamp, params, pIdx, if (half) 0.5 else 1.0, keepDng, toStudio)
                runCatching { job.save(0) }
                queue += 1; jobs.trySend(job); status = "Diproses di background… (ketuk angka di thumbnail = lihat proses)"
            }
            else { dir.deleteRecursively(); status = "Burst gagal ($n frame), lihat log" }
        }
    }

    private suspend fun process(j: CamJob) {
        val lf = File(app.cacheDir, "cam_progress.txt").apply { writeText("") }
        val dng = File(j.dir, "HDR_${j.stamp}.dng"); val jpg = File(j.dir, "HDR_${j.stamp}.jpg")
        val t0 = System.currentTimeMillis()
        val att = CamJob.load(j.dir)?.second ?: 0
        runCatching { j.save(att + 1) }
        log("PROSES ${j.dir.name} mulai (skala ${j.scale}, percobaan ${att + 1})")
        var seen = 0
        fun pump() {                                                         // baris log Python langsung masuk log kamera
            val ls = runCatching { lf.readLines() }.getOrDefault(emptyList())
            for (k in seen until ls.size) log("  py: " + ls[k])
            if (ls.size > seen) status = "Proses (${(System.currentTimeMillis() - t0) / 1000} s): " + ls.last().trim().take(60)
            seen = maxOf(seen, ls.size)
        }
        val poller = vm.viewModelScope.launch { while (isActive) { pump(); delay(700) } }
        val r = withContext(vm.pyDispatcher) {
            runCatching {
                Python.getInstance().getModule("pipeline").callAttr("cam_process", j.dir.absolutePath, dng.absolutePath, jpg.absolutePath,
                    j.params, j.scale, lf.absolutePath).toString()
            }.getOrElse { "ERROR $it" }
        }
        poller.cancel(); pump()
        if (r != "OK" || !jpg.exists()) { status = "Proses GAGAL (lihat log)"; log("proses gagal: $r"); j.dir.deleteRecursively(); return }
        val saved = withContext(kotlinx.coroutines.Dispatchers.IO) {
            runCatching {
                val p = vm.export(jpg, jpg.name, "image/jpeg")
                if (j.keepDng) vm.export(dng, dng.name, "image/x-adobe-dng")
                val keep = File(app.filesDir, "camera/last.dng"); keep.delete(); dng.renameTo(keep); lastDng = keep
                thumb = BitmapFactory.decodeFile(jpg.absolutePath, BitmapFactory.Options().apply { inSampleSize = 8 })?.asImageBitmap()
                p
            }
        }
        j.dir.deleteRecursively()
        saved.onSuccess { status = "Tersimpan: $it (${(System.currentTimeMillis() - t0) / 1000} s)"; log(status); if (j.toStudio && queue <= 1) openStudio(j.presetIdx, fromJob = true) }
            .onFailure { status = "Gagal menyimpan: ${it.message}"; log(status) }
    }

    /** buka foto terakhir di Studio (resolusi penuh). Hanya bila antrean kosong: Studio dan kamera memakai sesi Python yang sama */
    fun openStudio(pIdx: Int = presetIdx, fromJob: Boolean = false) {
        val f = lastDng ?: run { status = "Belum ada foto"; return }
        if (capturing || (!fromJob && queue > 0)) { status = "Tunggu antrean selesai dulu"; return }
        vm.openStudioFromFile(f, pIdx)
    }

    // ---------------------------------------------------------------- diagnostik RAW
    fun diag() {
        val l = lens ?: return; val t = tex ?: return
        if (capturing) return
        capturing = true; status = "Diagnostik RAW berjalan… (jangan gerakkan HP)"
        val stamp = stampNow(); val dir = File(app.filesDir, "camera/diag_$stamp").apply { mkdirs() }
        vm.viewModelScope.launch {
            log("DIAGNOSTIK RAW lensa ${l.label}: ${l.rawOpts.size} format/ukuran")
            camLock.withLock { runCatching { engine.diag(l, t, dir, orientTiff()) }.onFailure { log("diag gagal: $it") } }
            capturing = false; reopen()
            runCatching { logFile.copyTo(File(dir, "camera_log.txt"), true) }
            val small = File(app.cacheDir, "diag_RAW_ringkas_$stamp.zip"); val full = File(app.cacheDir, "diag_RAW_lengkap_$stamp.zip")
            val lf = File(app.cacheDir, "cam_progress.txt").apply { writeText("") }
            status = "Diagnostik: menganalisis…"
            val r = withContext(vm.pyDispatcher) {
                runCatching { Python.getInstance().getModule("pipeline").callAttr("cam_diag", dir.absolutePath, small.absolutePath, full.absolutePath, lf.absolutePath).toString() }
                    .getOrElse { "ERROR $it" }
            }
            runCatching { lf.readLines().forEach { log("  py: $it") } }
            val out = withContext(kotlinx.coroutines.Dispatchers.IO) {
                runCatching { listOfNotNull(small.takeIf { it.exists() }?.let { vm.export(it, it.name, "application/zip") },
                                            full.takeIf { it.exists() }?.let { vm.export(it, it.name, "application/zip") }) }
            }
            small.delete(); full.delete(); dir.deleteRecursively()
            status = out.fold({ if (r == "OK") "Diagnostik selesai: ${it.joinToString()}" else "Diagnostik selesai sebagian ($r): ${it.joinToString()}" }, { "Diagnostik gagal disimpan: ${it.message}" })
            log(status)
        }
    }
}
