package com.hdrmerge

import android.app.Application
import android.graphics.BitmapFactory
import android.graphics.SurfaceTexture
import android.content.Context
import android.media.AudioManager
import android.media.ToneGenerator
import java.security.MessageDigest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import androidx.compose.runtime.snapshotFlow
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
import kotlin.math.roundToInt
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
    private val prefs = app.getSharedPreferences("cam", Context.MODE_PRIVATE)
    private var savedLensId = prefs.getString("lens", "") ?: ""
    private var savedOpt = prefs.getString("opt", "") ?: ""
    val renderer = LutRenderer({ st -> vm.viewModelScope.launch { tex = st; reopen() } }, { log("GL: $it") })

    var recording by mutableStateOf(false)                 // v43: video
    var recSec by mutableIntStateOf(0)
    private val recorder = VideoRecorder(app) { log(it) }
    private var recTimer: Job? = null
    var lenses by mutableStateOf<List<LensInfo>>(emptyList())
    var lensIdx by mutableIntStateOf(0)
    var optIdx by mutableIntStateOf(0)                     // format/ukuran RAW lensa terpilih
    var mode by mutableIntStateOf(0)                       // 0 = FOTO (otomatis), 1 = PRO
    var presetIdx by mutableIntStateOf(0)
    var proCenter by mutableIntStateOf(0)                  // Pro: 0 = pusat dari AE, 1 = pusat manual (ISO tetap, rana bergerak)
    var lutOn by mutableStateOf(true)                      // pratinjau preset di viewfinder
    var focusMode by mutableIntStateOf(0)                  // 0 = AF kontinu, 1 = manual, 2 = kunci di titik sentuhan
    var focusVal by mutableFloatStateOf(0f)                // dioptri (0 = tak terhingga, besar = dekat)
    var evComp by mutableFloatStateOf(0f)                  // kompensasi EV (mode FOTO dan Pro-AE)
    var flashOn by mutableStateOf(false)
    var nrOn by mutableStateOf(false)                      // NR/edge kamera saat memotret
    var brightEv by mutableFloatStateOf(2f)                // FOTO: frame terang maksimum relatif pusat (0 = tanpa frame lebih terang, 1, 2, 4 EV)
    var lscOn by mutableStateOf(true)                      // v24: koreksi lens shading dari peta kamera
    var antiVeil by mutableStateOf(true)                   // v24: anti-kabut saat merge
    var sound by mutableStateOf(true)                      // bunyi tit tiap frame tertangkap
    var smartAe by mutableStateOf(true)                    // FOTO: rana/ISO diatur menurut scene
    var tripod by mutableStateOf(false)                    // HP disandarkan: rana boleh sampai 1/2 s
    var scene by mutableStateOf("")
    var shadowBurst by mutableStateOf(true)                // v35: frame terbanyak untuk bayangan
    var nine by mutableStateOf(true)                       // v33: FOTO/MALAM = bracket 3x3
    var fullSensor by mutableStateOf(true)                 // v33: mode sesi 40971
    fun toggleFullSensor(on: Boolean) { fullSensor = on; engine.fullSensor = on; reopen() }
    var handCapMs by mutableFloatStateOf(66f)              // rana terpanjang saat dipegang tangan (ms)
    val steady = Steady(app)
    var done by mutableIntStateOf(0)                       // kemajuan burst (bukan merge)
    var total by mutableIntStateOf(0)
    var focusPt by mutableStateOf<Pair<Float, Float>?>(null)
    private val tone by lazy { runCatching { ToneGenerator(AudioManager.STREAM_MUSIC, 100) }.getOrNull() }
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
        loadSettings()
        recover()
        vm.viewModelScope.launch {                         // semua pengaturan tersimpan otomatis tiap berubah
            snapshotFlow { listOf<Any>(half, keepDng, toStudio, mode, iso, expNs, proFrames, proStep, proCenter, lutOn, lensIdx, optIdx, presetIdx, sound, nrOn, brightEv, lscOn, antiVeil, smartAe, tripod, handCapMs, nine, fullSensor, shadowBurst) }
                .collect { saveSettings() }
        }
        vm.viewModelScope.launch { for (j in jobs) { try { process(j) } finally { queue -= 1; if (queue <= 0) Proc.done(app, "cam") } } }
        vm.viewModelScope.launch {                         // info eksposur viewfinder
            while (isActive) {
                engine.lastResult?.let { r ->
                    val e = r.get(android.hardware.camera2.CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
                    val s = r.get(android.hardware.camera2.CaptureResult.SENSOR_SENSITIVITY) ?: 0
                    val fd = r.get(android.hardware.camera2.CaptureResult.LENS_FOCUS_DISTANCE)
                    val si = analyzeScene(engine.meterShot(), engine.hist, r.get(android.hardware.camera2.CaptureResult.LENS_APERTURE) ?: 0f)
                    scene = si.label + (if (si.noisy) " · rawan noise" else "") + (if (steady.steady) " · HP stabil" else "")
                    meter = "ISO $s · ${if (e > 0) expStr(e) else "-"}" + if (fd != null && lens?.af == true) " · F %.1f".format(fd) else ""
                }
                delay(500)
            }
        }
    }

    private fun loadSettings() {
        half = prefs.getBoolean("half", false); keepDng = prefs.getBoolean("keepDng", false); toStudio = prefs.getBoolean("toStudio", false)
        mode = prefs.getInt("mode", 0); iso = prefs.getFloat("iso", 400f); expNs = prefs.getFloat("expNs", 33_000_000f)
        proFrames = prefs.getInt("proFrames", 3); proStep = prefs.getFloat("proStep", 2f); proCenter = prefs.getInt("proCenter", 0)
        lutOn = prefs.getBoolean("lutOn", true); sound = prefs.getBoolean("sound", true); nrOn = prefs.getBoolean("nrOn", false); brightEv = prefs.getFloat("brightEv", 2f)
        engine.nrOn = nrOn
        nine = prefs.getBoolean("nine", true); shadowBurst = prefs.getBoolean("shadowBurst", true); fullSensor = prefs.getBoolean("fullSensor", true); engine.fullSensor = fullSensor
        smartAe = prefs.getBoolean("smartAe", true); tripod = prefs.getBoolean("tripod", false); handCapMs = prefs.getFloat("handCap", 66f)
        lscOn = prefs.getBoolean("lscOn", true); antiVeil = prefs.getBoolean("antiVeil", true)
        engine.lscOn = lscOn; engine.antiVeil = antiVeil
        val pn = prefs.getString("preset", "") ?: ""
        presetIdx = vm.allPresets.indexOfFirst { it.name == pn }.coerceAtLeast(0)
    }

    private fun saveSettings() {
        prefs.edit().putBoolean("shadowBurst", shadowBurst).putBoolean("nine", nine).putBoolean("fullSensor", fullSensor).putBoolean("smartAe", smartAe).putBoolean("tripod", tripod).putFloat("handCap", handCapMs).putBoolean("half", half).putBoolean("keepDng", keepDng).putBoolean("toStudio", toStudio).putInt("mode", mode)
            .putFloat("iso", iso).putFloat("expNs", expNs).putInt("proFrames", proFrames).putFloat("proStep", proStep).putInt("proCenter", proCenter)
            .putBoolean("lutOn", lutOn).putBoolean("sound", sound).putBoolean("nrOn", nrOn).putFloat("brightEv", brightEv).putBoolean("lscOn", lscOn).putBoolean("antiVeil", antiVeil).putString("lens", lens?.id ?: savedLensId).putString("opt", opt?.label ?: savedOpt)
            .putString("preset", vm.allPresets.getOrNull(presetIdx)?.name ?: "").apply()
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
        (app.cacheDir.listFiles() ?: emptyArray()).filter { it.name != "chaquopy" }.forEach { it.deleteRecursively() }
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
        lensIdx = lenses.indexOfFirst { it.id == savedLensId }.coerceAtLeast(0)                 // pulihkan pilihan terakhir
        optIdx = lens?.rawOpts?.indexOfFirst { it.label == savedOpt }?.coerceAtLeast(0) ?: 0
    }

    fun proShot(): Shot = Shot(expNs.roundToLong(), iso.toInt(), 0f)

    /** eksposur manual untuk viewfinder hanya bila Pro dengan pusat manual; selain itu AE */
    private fun previewShot(): Shot? = if (mode == 1 && proCenter == 1) proShot() else null

    /** ISO dan rana manual diambil dari eksposur AE saat ini */
    fun fromMeter() { val b = engine.meterShot(); iso = b.iso.toFloat(); expNs = b.expNs.toFloat(); setPro() }

    // ---- LUT preset di viewfinder: dibuat Python (cache per isi preset), digambar shader GPU
    private var lutJob: Job? = null
    fun selectPreset(i: Int) { presetIdx = i; updateLut() }
    fun updateLut() {
        lutJob?.cancel()
        lutJob = vm.viewModelScope.launch {
            val js = JSONObject().apply { vm.presetVals(presetIdx).toSortedMap().forEach { (k, v) -> put(k, v.toDouble()) } }.toString()
            val name = MessageDigest.getInstance("MD5").digest(js.toByteArray()).joinToString("") { "%02x".format(it) }
            val f = File(File(app.filesDir, "luts").apply { mkdirs() }, "$name.lut")
            val bytes = withContext(Dispatchers.Default) {                       // bukan antrean proses: LUT tidak menunggu merge
                runCatching {
                    if (f.length() != 33 * 33 * 33 * 3L) {
                        val r = Python.getInstance().getModule("pipeline").callAttr("make_lut", js, f.absolutePath).toString()
                        check(r == "OK") { r }
                    }
                    f.readBytes()
                }.onFailure { log("LUT gagal: ${it.message}") }.getOrNull()
            }
            renderer.setLut(bytes)
        }
    }

    fun reopen() {
        val t = tex ?: return; val l = lens ?: return
        if (l.rawOpts.isEmpty()) { status = "Lensa ${l.label} tidak punya keluaran RAW maupun YUV yang bisa dipakai"; return }
        val o = opt ?: l.rawOpts.first()
        vm.viewModelScope.launch {
            camLock.withLock {
                runCatching { engine.open(l, o, t); engine.startPreview(previewShot()); status = "" }
                    .onFailure {
                        status = "Kamera gagal dibuka: ${it.message}"; log(status)
                        if (!l.raw && optIdx + 1 < l.rawOpts.size) { optIdx += 1; log("coba ukuran YUV lebih kecil: ${opt?.label}"); reopen() }
                    }
            }
        }
    }

    fun stop() { stopVideo(); vm.viewModelScope.launch { camLock.withLock { engine.close() } } }
    fun release() { stopVideo(); engine.release(); runCatching { tone?.release() } }

    // ---- v43: video dengan preset (hanya bagian global preset, sama seperti viewfinder)
    fun startVideo() {
        if (recording || capturing || engine.lens == null) return
        val pv = engine.previewSize ?: return
        val audio = app.checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) == android.content.pm.PackageManager.PERMISSION_GRANTED
        val t = recorder.start(pv.height / 2 * 2, pv.width / 2 * 2, deviceDeg, audio)
        if (t == null) { status = "Video gagal dimulai (lihat log)"; return }
        renderer.attachEncoder(t.surface, t.w, t.h)
        recording = true; recSec = 0; status = if (audio) "" else "Merekam tanpa suara (izin mikrofon belum ada)"
        recTimer = vm.viewModelScope.launch { while (isActive) { delay(1000); recSec += 1 } }
    }

    fun stopVideo() {
        if (!recording) return
        recording = false
        recTimer?.cancel()
        renderer.detachEncoder()
        val path = recorder.stop()
        status = if (path != null) "Video tersimpan: $path" else "Video tidak tersimpan (lihat log)"
        log(status)
    }

    fun selectLens(i: Int) { if (!recording && i != lensIdx) { lensIdx = i; optIdx = 0; autoFocus(); reopen() } }

    // ---- fokus, EV, flash
    fun autoFocus() { focusMode = 0; focusPt = null; engine.autoFocus(); engine.startPreview(previewShot()) }
    fun setFocus(d: Float) { focusVal = d; focusMode = 1; focusPt = null; engine.focusMode = 1; engine.focusDist = d; engine.startPreview(previewShot()) }
    fun tapFocus(u: Float, v: Float) {
        if (capturing || lens?.af != true) return
        focusMode = 2; focusPt = u to v; engine.tapFocus(u, v, previewShot())
        vm.viewModelScope.launch { delay(1800); if (focusPt?.first == u) focusPt = null }
    }
    fun setEv(e: Float) {
        evComp = e; val l = lens ?: return
        engine.aeComp = (e / l.aeStep).roundToInt().coerceIn(l.aeMin, l.aeMax); engine.startPreview(previewShot())
    }
    fun setNr(on: Boolean) { nrOn = on; engine.nrOn = on }
    fun toggleLsc(on: Boolean) { lscOn = on; engine.lscOn = on }
    fun toggleAntiVeil(on: Boolean) { antiVeil = on; engine.antiVeil = on }
    /** setelah slider fokus dilepas: catat fokus yang diminta vs yang dilaporkan kamera (bukti lensa benar-benar bergerak) */
    fun logFocus() {
        val want = focusVal
        vm.viewModelScope.launch {
            delay(500)
            val r = engine.lastResult
            log("fokus manual diminta %.2f dpt (%.0f cm) | kamera melaporkan %.2f dpt, AF state %s".format(want, if (want > 0.05f) 100f / want else 9999f,
                r?.get(android.hardware.camera2.CaptureResult.LENS_FOCUS_DISTANCE) ?: -1f, r?.get(android.hardware.camera2.CaptureResult.CONTROL_AF_STATE)))
        }
    }
    fun toggleFlash() { flashOn = !flashOn; engine.flashOn = flashOn; engine.startPreview(previewShot()) }
    private fun beep(long: Boolean = false) { if (sound) runCatching { tone?.startTone(if (long) ToneGenerator.TONE_PROP_BEEP2 else ToneGenerator.TONE_PROP_BEEP, if (long) 200 else 70) } }
    fun selectOpt(i: Int) { if (recording) return; optIdx = i; reopen() }
    fun switchMode(m: Int) {
        if (recording) return
        if (m == 1 && mode != 1 && !prefs.contains("iso")) fromMeter()                       // pertama kali: Pro mulai dari eksposur AE
        mode = m; engine.startPreview(previewShot())
    }
    fun selectCenter(c: Int) { proCenter = c; engine.startPreview(previewShot()) }
    fun setPro(isoV: Float? = null, exp: Float? = null) {
        isoV?.let { iso = it }; exp?.let { expNs = it }
        if (mode == 1 && proCenter == 1) engine.startPreview(proShot())
    }

    /** TIFF Orientation dari orientasi sensor + orientasi HP (kamera belakang) */
    private fun orientTiff(): Int = when (((lens?.sensorDeg ?: 90) + deviceDeg) % 360) { 90 -> 6; 180 -> 3; 270 -> 8; else -> 1 }

    private fun stampNow() = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    // ---------------------------------------------------------------- memotret
    fun shoot() {
        if (mode == 3) { if (recording) stopVideo() else startVideo(); return }
        val l = lens ?: return
        if (capturing || engine.lens == null) return
        capturing = true
        val stamp = stampNow()
        val dir = File(app.filesDir, "camera/burst_$stamp")
        val info = analyzeScene(engine.meterShot(), engine.hist, engine.lastResult?.get(android.hardware.camera2.CaptureResult.LENS_APERTURE) ?: 0f)
        val freeB = android.os.StatFs(app.filesDir.path).availableBytes
        val night = if (mode != 2) 0 else ((freeB - 600_000_000L) / 200_000_000L).toInt().coerceIn(if (nine) 9 else 2, 12)     // ~200 MB ruang per frame
        if (nine && mode != 1 && freeB < 2_500_000_000L) log("PERINGATAN: ruang kosong ${freeB / 1_000_000} MB; merge 9 frame 16 MP butuh sekitar 2 GB")
        val handNs = (handCapMs * 1e6f).toLong()
        val (shots, txt) = when {
            mode == 2 && nine && l.manual -> planNight(engine.meterShot(), info, l, steady.rms, tripod, night)
            mode == 0 && nine && l.manual -> planAdaptive(engine.meterShot(), info, l, if (tripod || steady.steady) 500_000_000L else handNs, shadowBurst)
            mode == 2 -> planSmart(engine.meterShot(), info, l, tripod || steady.steady, night, (maxOf(handCapMs, 100f) * 1e6f).toLong())
            mode == 0 && smartAe && l.manual -> planSmart(engine.meterShot(), info, l, tripod || steady.steady, 0, (handCapMs * 1e6f).toLong())
            mode == 0 -> planAuto(engine.meterShot(), engine.hist, l, brightEv)
            proCenter == 0 -> planShutter(engine.meterShot(), proFrames, proStep, l, "AE")
            else -> planShutter(proShot(), proFrames, proStep, l, "Rana manual")
        }
        val pIdx = presetIdx
        val centerEv = if (mode == 1 && proCenter == 1) 0f else evComp                        // kecerahan hasil mengikuti eksposur pusat yang dipilih
        val params = JSONObject().apply { vm.presetVals(pIdx).forEach { (k, v) -> put(k, v.toDouble()) }; put("ev", centerEv.toDouble())
            if (mode != 1 && (mode == 2 || info.noisy)) {                 // scene rawan noise: redam bayangan walau preset tidak memintanya
                put("nr_mg", maxOf(optDouble("nr_mg", 0.0), 1.0))
            }
        }.toString()
        log("POTRET ${if (mode == 1) "PRO-" + (if (proCenter == 0) "AE" else "RANA") else if (mode == 2) "MALAM" else "FOTO"} | lensa ${l.label} | ${opt?.label} | preset ${vm.allPresets.getOrNull(pIdx)?.name} | orientasi ${orientTiff()}")
        log(txt)
        if (!l.manual) log("lensa tanpa kontrol manual: bracket lewat kompensasi EV (frame diambil satu per satu, tahan HP tetap diam)")
        vm.viewModelScope.launch {
            done = 0; total = shots.size
            val r = runCatching { camLock.withLock { engine.burst(shots, dir, orientTiff()) { n -> done = n; beep() } } }
                .onFailure { log("burst GAGAL: $it") }
            var n = r.getOrDefault(0)
            val need = minOf(9, shots.size)
            if (nine && mode != 1 && r.isSuccess && n in 1 until need) {           // v33: satu kali susulan untuk memenuhi minimum
                log("hanya $n/$need frame sah: menangkap susulan")
                val mid = shots.minByOrNull { kotlin.math.abs(it.ev) }!!
                n += runCatching { camLock.withLock { engine.burst(List(need - n) { mid }, dir, orientTiff()) { beep() } } }.getOrDefault(0)
                if (n < need) log("PERINGATAN: tetap $n/$need frame; diproses seadanya")
            }
            engine.startPreview(previewShot())                      // selalu hidupkan lagi viewfinder setelah burst
            if (r.isFailure) reopen()                               // sesi mungkin rusak: buka ulang agar bisa memotret lagi tanpa keluar aplikasi
            capturing = false
            if (n >= 2) beep(long = true)                           // selesai menangkap: HP boleh digerakkan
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
        var pct = 2
        fun pump() {                                                         // baris log Python langsung masuk log kamera
            val ls = runCatching { lf.readLines() }.getOrDefault(emptyList())
            for (k in seen until ls.size) log("  py: " + ls[k])
            if (ls.size > seen) status = "Proses (${(System.currentTimeMillis() - t0) / 1000} s): " + ls.last().trim().take(60)
            seen = maxOf(seen, ls.size)
            val last = ls.lastOrNull()?.trim() ?: ""
            val step = when {                                              // persen = perkiraan dari tahap di log
                ls.any { it.startsWith("done:") } -> 95 to "menyimpan"
                ls.any { it.startsWith("merge selesai") } -> 70 to "tuning, denoise, tajam"
                ls.any { it.startsWith("wrote") } -> 65 to "menulis DNG"
                ls.any { it.startsWith("reference frame") } -> 30 to "menyelaraskan & menggabung"
                ls.any { it.startsWith("ingest selesai") } -> 20 to "merge"
                else -> 5 to "membaca RAW"
            }
            pct = maxOf(pct, step.first)
            if (last.isNotEmpty() || pct < 10) Proc.show(app, "cam", "${step.second} · antrean $queue", pct)
        }
        val poller = vm.viewModelScope.launch { while (isActive) { pump(); delay(700) } }
        val r = withContext(vm.pyDispatcher) {
            runCatching {
                Python.getInstance().getModule("pipeline").callAttr("cam_process", j.dir.absolutePath, dng.absolutePath, jpg.absolutePath,
                    j.params, j.scale, lf.absolutePath, vm.aiCfgPath()).toString()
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
        if (!l.raw) { status = "Diagnostik RAW hanya untuk kamera yang mendukung RAW"; return }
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
