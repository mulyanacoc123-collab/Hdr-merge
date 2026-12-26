package com.hdrmerge

import android.Manifest
import android.app.Activity
import android.content.pm.ActivityInfo
import android.content.pm.PackageManager
import android.view.OrientationEventListener
import android.opengl.GLSurfaceView
import android.view.SurfaceHolder
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import kotlin.math.ln
import kotlin.math.exp
import kotlin.math.roundToInt

private val Gold = Color(0xFFFFC94D)
private val Dim = Color(0xB3FFFFFF)

@Composable
fun CameraScreen(vm: MainVm) {
    val cam = vm.cam
    val ctx = LocalContext.current
    var granted by remember { mutableStateOf(ContextCompat.checkSelfPermission(ctx, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) }
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted = it }
    var showSettings by remember { mutableStateOf(false) }
    var showLog by remember { mutableStateOf(false) }

    BackHandler { if (cam.recording) cam.stopVideo() else if (showSettings) showSettings = false else vm.cameraOn = false }
    val askMic = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { }
    LaunchedEffect(cam.mode) {
        if (cam.mode == 3 && ContextCompat.checkSelfPermission(ctx, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) askMic.launch(Manifest.permission.RECORD_AUDIO)
    }
    LaunchedEffect(Unit) { cam.loadLenses(); cam.updateLut(); if (!granted) ask.launch(Manifest.permission.CAMERA) }
    LaunchedEffect(cam.lutOn) { cam.renderer.lutOn = cam.lutOn; cam.renderer.view?.requestRender() }
    DisposableEffect(Unit) {
        val act = ctx as? Activity
        val old = act?.requestedOrientation ?: ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
        act?.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
        val ol = object : OrientationEventListener(ctx) {
            override fun onOrientationChanged(o: Int) { if (o != ORIENTATION_UNKNOWN) cam.deviceDeg = ((o + 45) / 90 * 90) % 360 }
        }
        ol.enable(); cam.steady.start()
        onDispose { ol.disable(); cam.steady.stop(); act?.requestedOrientation = old; cam.stop() }
    }

    Box(Modifier.fillMaxSize().background(Color.Black)) {
    Column(Modifier.fillMaxSize()) {
        Spacer(Modifier.height(56.dp))                              // ruang bar atas (digambar belakangan, lihat bawah)

        // ---- viewfinder 3:4
        Box(Modifier.fillMaxWidth(if (cam.mode == 1) 0.76f else 1f).aspectRatio(3f / 4f).align(Alignment.CenterHorizontally)) {      // Pro: viewfinder lebih kecil agar panel muat
            if (granted) AndroidView(factory = { c ->
                GLSurfaceView(c).apply {
                    setEGLContextClientVersion(3)
                    cam.renderer.view = this
                    setEGLConfigChooser(RecordableConfig)
                    setRenderer(cam.renderer)
                    renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY
                    holder.addCallback(object : SurfaceHolder.Callback {
                        override fun surfaceCreated(h: SurfaceHolder) {}
                        override fun surfaceChanged(h: SurfaceHolder, f: Int, w: Int, ht: Int) {}
                        override fun surfaceDestroyed(h: SurfaceHolder) { cam.stop() }
                    })
                }
            }, modifier = Modifier.fillMaxSize())
            else Text("Izin kamera dibutuhkan", color = Color.White, modifier = Modifier.align(Alignment.Center).clickable { ask.launch(Manifest.permission.CAMERA) })
            Canvas(Modifier.fillMaxSize().pointerInput(Unit) { detectTapGestures { o -> cam.tapFocus(o.x / size.width, o.y / size.height) } }) {
                cam.focusPt?.let { (u, v) -> drawCircle(Gold, radius = 38.dp.toPx(), center = Offset(u * size.width, v * size.height), style = Stroke(3.dp.toPx())) }
            }
            if (cam.capturing) Box(Modifier.align(Alignment.Center), contentAlignment = Alignment.Center) {
                if (cam.total > 0) CircularProgressIndicator(progress = cam.done.toFloat() / cam.total, color = Gold, trackColor = Color(0x55FFFFFF), strokeWidth = 6.dp, modifier = Modifier.size(96.dp))
                else CircularProgressIndicator(color = Gold, strokeWidth = 6.dp, modifier = Modifier.size(96.dp))
                if (cam.total > 0) Text("${cam.done}/${cam.total}", color = Color.White, fontSize = 20.sp, fontWeight = FontWeight.Bold)
            }
            Text(cam.meter + (if (cam.scene.isNotEmpty()) "\n" + cam.scene else "") + if (cam.lutOn) "  ·  pratinjau preset" else "", color = Color.White, fontSize = 12.sp, fontFamily = FontFamily.Monospace,
                modifier = Modifier.align(Alignment.TopStart).padding(8.dp).background(Color(0x66000000), RoundedCornerShape(6.dp)).padding(horizontal = 6.dp, vertical = 2.dp))
            if (cam.status.isNotEmpty()) Text(cam.status, color = Color.White, fontSize = 12.sp,
                modifier = Modifier.align(Alignment.BottomCenter).padding(8.dp).background(Color(0x99000000), RoundedCornerShape(8.dp)).padding(horizontal = 10.dp, vertical = 4.dp))
            if (cam.recording) Text("● %02d:%02d  ketuk tombol merah untuk berhenti".format(cam.recSec / 60, cam.recSec % 60), color = Color(0xFFFF5252), fontSize = 14.sp, fontWeight = FontWeight.Bold,
                modifier = Modifier.align(Alignment.TopCenter).padding(top = 48.dp).background(Color(0x99000000), RoundedCornerShape(8.dp)).padding(horizontal = 10.dp, vertical = 4.dp))
            if (showSettings) CamSettings(vm, Modifier.align(Alignment.TopCenter)) { showLog = !showLog; showSettings = false }
            if (showLog) Text(cam.lines.takeLast(22).joinToString("\n"), color = Color(0xFF9EFF9E), fontSize = 9.sp, fontFamily = FontFamily.Monospace,
                modifier = Modifier.align(Alignment.TopCenter).fillMaxWidth().padding(top = 28.dp).background(Color(0xAA000000)).padding(6.dp).clickable { showLog = false })
        }

        // ---- area tengah: dapat digulir (preset, fokus/EV, panel Pro). Mode dan rana di bawahnya TETAP di layar.
        Column(Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState())) {
        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 8.dp, vertical = 6.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            vm.allPresets.forEachIndexed { i, p ->
                val on = i == cam.presetIdx
                Text(if (p.user) "★ ${p.name}" else p.name, color = if (on) Color.Black else Color.White, fontSize = 12.sp,
                    modifier = Modifier.clip(RoundedCornerShape(14.dp)).background(if (on) Gold else Color(0x22FFFFFF))
                        .clickable { cam.selectPreset(i) }.padding(horizontal = 12.dp, vertical = 5.dp))
            }
        }

        FocusEvRow(cam)
        if (cam.mode == 1) ProPanel(cam)
        }

        // ---- mode
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.Center) {
            listOf("MALAM" to 2, "FOTO" to 0, "PRO" to 1, "VIDEO" to 3).forEach { (name, m) ->
                val on = m == cam.mode
                Text(name, color = if (on) Gold else Color.White, fontSize = 13.sp,
                    fontWeight = if (on) FontWeight.Bold else FontWeight.Normal,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp).clickable(enabled = !cam.capturing && !cam.recording) { cam.switchMode(m) })
            }
        }

        // ---- rana
        Row(Modifier.fillMaxWidth().padding(bottom = 24.dp, top = 4.dp), horizontalArrangement = Arrangement.SpaceEvenly, verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(56.dp).clip(RoundedCornerShape(10.dp)).background(Color(0xFF222222)).border(1.dp, Color(0x55FFFFFF), RoundedCornerShape(10.dp))
                .clickable { if (cam.queue > 0) showLog = true else cam.openStudio() }, contentAlignment = Alignment.Center) {
                cam.thumb?.let { Image(it, null, Modifier.fillMaxSize(), contentScale = ContentScale.Crop) }
                if (cam.queue > 0) Text("${cam.queue}", color = Color.Black, fontSize = 12.sp, fontWeight = FontWeight.Bold,
                    modifier = Modifier.align(Alignment.TopEnd).padding(2.dp).clip(CircleShape).background(Gold).padding(horizontal = 6.dp))
            }
            Box(Modifier.size(78.dp).clip(CircleShape).border(4.dp, Color.White, CircleShape).padding(8.dp).clip(CircleShape)
                .background(if (cam.capturing) Color(0xFF888888) else if (cam.mode == 3) Color(0xFFE53935) else if (cam.mode == 1) Gold else Color.White)
                .clickable(enabled = granted && !cam.capturing) { cam.shoot() })
            Box(Modifier.size(56.dp).clip(CircleShape).background(Color(0xFF222222)).clickable {
                if (cam.lenses.isNotEmpty()) cam.selectLens((cam.lensIdx + 1) % cam.lenses.size)
            }, contentAlignment = Alignment.Center) { Text("⟲", color = Color.White, fontSize = 22.sp) }
        }
    }
    // ---- bar atas: kembali, lensa, flash, pengaturan. Digambar PALING AKHIR: GLSurfaceView (SurfaceView) menghapus apa pun yang digambar sebelumnya
    Row(Modifier.align(Alignment.TopStart).fillMaxWidth().padding(horizontal = 8.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        TextButton({ vm.cameraOn = false }) { Text("←", color = Color.White, fontSize = 22.sp) }
        Spacer(Modifier.weight(1f))
        cam.lenses.forEachIndexed { i, l ->
            val on = i == cam.lensIdx
            Box(Modifier.padding(horizontal = 4.dp).size(44.dp).clip(CircleShape)
                .background(if (on) Color(0x33FFFFFF) else Color.Transparent).clickable { cam.selectLens(i) },
                contentAlignment = Alignment.Center) {
                Text(l.label, color = if (on) Gold else Dim, fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
            }
        }
        Spacer(Modifier.weight(1f))
        if (cam.lens?.flash == true) TextButton({ cam.toggleFlash() }) { Text("⚡", color = if (cam.flashOn) Gold else Dim, fontSize = 20.sp) }
        TextButton({ showSettings = !showSettings }) { Text("⚙", color = if (showSettings) Gold else Color.White, fontSize = 20.sp) }
    }
    }
}

/** fokus (AF / manual) dan kompensasi EV */
@Composable
private fun FocusEvRow(cam: CamCtl) {
    val l = cam.lens ?: return
    Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        if (l.af && l.minFocus > 0f) {
            Text("AF", color = if (cam.focusMode == 0) Color.Black else Color.White, fontSize = 12.sp, fontWeight = FontWeight.Bold,
                modifier = Modifier.clip(RoundedCornerShape(14.dp)).background(if (cam.focusMode == 0) Gold else Color(0x22FFFFFF))
                    .clickable { cam.autoFocus() }.padding(horizontal = 12.dp, vertical = 5.dp))
            Column(Modifier.weight(1f)) {
                Text(when (cam.focusMode) { 1 -> "Fokus manual: " + (if (cam.focusVal < 0.2f) "∞" else "%.0f cm".format(100f / cam.focusVal)); 2 -> "Fokus terkunci (ketuk gambar untuk pindah)"; else -> "Fokus otomatis (ketuk objek untuk fokus)" },
                    color = Dim, fontSize = 10.sp)
                Slider(cam.focusVal.coerceIn(0f, l.minFocus), { cam.setFocus(it) }, valueRange = 0f..l.minFocus, onValueChangeFinished = { cam.logFocus() })
            }
        } else Text("Lensa fokus tetap", color = Dim, fontSize = 11.sp, modifier = Modifier.weight(1f))
        if (l.aeMax > 0 && (cam.mode != 1 || cam.proCenter == 0)) Column(Modifier.weight(1f)) {
            Text("EV %+.1f".format(cam.evComp), color = Dim, fontSize = 10.sp)
            val lo = l.aeMin * l.aeStep; val hi = l.aeMax * l.aeStep
            Slider(cam.evComp.coerceIn(lo, hi), { cam.setEv((it * 3).roundToInt() / 3f) }, valueRange = lo..hi)
        }
    }
}

/** Pro: pusat bracket dari AE atau manual; ISO selalu tetap, hanya rana yang bergerak di antara frame */
@Composable
private fun ProPanel(cam: CamCtl) {
    val l = cam.lens ?: return
    Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp)) {
        fun lg(v: Float) = ln(v.toDouble()).toFloat()
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            listOf("Pusat: AE", "Pusat: rana manual").forEachIndexed { i, name ->
                val on = cam.proCenter == i
                Text(name, color = if (on) Color.Black else Color.White, fontSize = 12.sp,
                    modifier = Modifier.clip(RoundedCornerShape(14.dp)).background(if (on) Gold else Color(0x22FFFFFF))
                        .clickable { cam.selectCenter(i) }.padding(horizontal = 12.dp, vertical = 5.dp))
            }
            if (cam.proCenter == 1) TextButton({ cam.fromMeter() }) { Text("dari AE", color = Gold, fontSize = 12.sp) }
        }
        if (cam.proCenter == 1) {
            val isoLo = lg(l.isoMin.toFloat()); val isoHi = lg(l.isoMax.toFloat())
            Text("ISO ${cam.iso.roundToInt()} (tetap)", color = Color.White, fontSize = 12.sp)
            Slider(lg(cam.iso).coerceIn(isoLo, isoHi), { cam.setPro(isoV = exp(it.toDouble()).toFloat()) }, valueRange = isoLo..isoHi)
            val eLo = lg(maxOf(l.expMin, 125_000L).toFloat()); val eHi = lg(l.expMax.toFloat())                                         // sampai batas HAL (UW: 32 detik)
            Text("Rana tengah ${expStr(cam.expNs.toLong())}", color = Color.White, fontSize = 12.sp)
            Slider(lg(cam.expNs).coerceIn(eLo, eHi), { cam.setPro(exp = exp(it.toDouble()).toFloat()) }, valueRange = eLo..eHi)
        } else Text("Titik tengah = eksposur AE saat ini (${cam.meter}); ISO tetap, rana bergerak", color = Dim, fontSize = 11.sp)
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Frame ${cam.proFrames}", color = Color.White, fontSize = 12.sp, modifier = Modifier.weight(1f))
            Text("Jarak ${"%.1f".format(cam.proStep)} EV", color = Color.White, fontSize = 12.sp, modifier = Modifier.weight(1f))
        }
        Row {
            Slider(cam.proFrames.toFloat(), { cam.proFrames = it.roundToInt() }, valueRange = 2f..7f, steps = 4, modifier = Modifier.weight(1f))
            Slider(cam.proStep, { cam.proStep = (it * 2).roundToInt() / 2f }, valueRange = 0f..3f, steps = 5, modifier = Modifier.weight(1f))
        }
    }
}

@Composable
private fun CamSettings(vm: MainVm, modifier: Modifier, onLog: () -> Unit) {
    val cam = vm.cam
    Column(modifier.fillMaxWidth().padding(8.dp).heightIn(max = 460.dp).clip(RoundedCornerShape(12.dp)).background(Color(0xEE1A1A1A))
        .verticalScroll(rememberScrollState()).padding(12.dp)) {
        @Composable fun Opt(label: String, v: Boolean, set: (Boolean) -> Unit) =
            Row(verticalAlignment = Alignment.CenterVertically) { Checkbox(v, set); Text(label, color = Color.White, fontSize = 13.sp) }
        Opt("Noise reduction & edge dari kamera saat memotret (MATI = lebih tajam, NR dikerjakan saat merge)", cam.nrOn) { cam.setNr(it) }
        Opt("Koreksi lens shading dari kamera (sudut gelap / magenta-hijau)", cam.lscOn) { cam.toggleLsc(it) }
        Opt("Anti-kabut saat merge (batasi frame terang yang menyebarkan cahaya)", cam.antiVeil) { cam.toggleAntiVeil(it) }
        Text("Semantic tuning (juga dipakai Studio):", color = Dim, fontSize = 12.sp, modifier = Modifier.padding(top = 4.dp))
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            SEM_MODES.forEachIndexed { i, n -> FilterChip(vm.semMode == i, { vm.chooseSem(i) }, { Text(n, fontSize = 11.sp) }) }
        }
        Text("FOTO: frame lebih terang dari pusat (EV aktif) maks:", color = Dim, fontSize = 12.sp, modifier = Modifier.padding(top = 4.dp))
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            listOf(0f to "tidak", 1f to "+1 EV", 2f to "+2 EV", 4f to "+4 EV").forEach { (v, n) -> FilterChip(cam.brightEv == v, { cam.brightEv = v }, { Text(n, fontSize = 11.sp) }) }
        }
        Opt("Bracket otomatis: FOTO 3-9 frame menurut terang (cepat di adegan terang); MALAM = rana panjang menurut goyangan HP. Menggantikan Smart AE", cam.nine) { cam.nine = it }
        Opt("Fokus bayangan: 2x -2 EV, 2x 0 EV, sisanya +2 EV (mati = 3 kelompok -1,5/0/+1,5)", cam.shadowBurst) { cam.shadowBurst = it }
        Opt("Sensor penuh 16 MP (mode sesi 40971, OnePlus). Histogram viewfinder mati", cam.fullSensor) { cam.toggleFullSensor(it) }
        Opt("Pakai GPU (OpenCL) bila tersedia dan terbukti lebih cepat; paralel CPU selalu aktif. Berlaku setelah aplikasi dibuka ulang", vm.gpuOn) { vm.toggleGpu(it) }
        Opt("Merge cepat (bergaya gcam). Matikan = merge lama: lebih lambat, sedikit lebih tajam", vm.mergeFast) { vm.toggleMergeFast(it) }
        Opt("Smart AE (FOTO): tahan ISO rendah menurut scene", cam.smartAe) { cam.smartAe = it }
        Opt("HP disandarkan / tripod (rana sampai 1/2 s; MALAM sampai 1 s). Otomatis aktif bila giroskop mendeteksi HP diam", cam.tripod) { cam.tripod = it }
        Text("Rana terpanjang saat dipegang tangan (FOTO; MALAM minimal 1/10 s):", color = Dim, fontSize = 12.sp, modifier = Modifier.padding(top = 4.dp))
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            listOf(33f to "1/30", 66f to "1/15", 125f to "1/8").forEach { (v, n) -> FilterChip(cam.handCapMs == v, { cam.handCapMs = v }, { Text(n, fontSize = 11.sp) }) }
        }
        Text("Denoise saat merge (menekan noise sebelum ditajamkan):", color = Dim, fontSize = 12.sp, modifier = Modifier.padding(top = 4.dp))
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            listOf(0f to "Mati", 0.6f to "Lembut", 1f to "Normal", 1.5f to "Kuat").forEach { (v, n) -> FilterChip(vm.mergeDn == v, { vm.chooseMergeDn(v) }, { Text(n, fontSize = 11.sp) }) }
        }
        Opt("Bunyi tit tiap frame tertangkap (jangan gerak sampai nada panjang)", cam.sound) { cam.sound = it }
        Opt("Pratinjau preset di viewfinder (warna & kurva saja)", cam.lutOn) { cam.lutOn = it }
        Opt("Hasil cepat (setengah resolusi)", cam.half) { cam.half = it }
        Opt("Simpan juga DNG HDR (Download/HdrMerge)", cam.keepDng) { cam.keepDng = it }
        Opt("Langsung buka Studio setelah jadi", cam.toStudio) { cam.toStudio = it }
        val l = cam.lens
        if (l != null) {
            Text("Format RAW lensa ${l.label} (untuk uji RAW rusak)", color = Dim, fontSize = 12.sp, modifier = Modifier.padding(top = 8.dp))
            Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                l.rawOpts.forEachIndexed { i, o -> FilterChip(i == cam.optIdx, { cam.selectOpt(i) }, { Text(o.label, fontSize = 11.sp) }) }
            }
        }
        Row(Modifier.padding(top = 8.dp).horizontalScroll(rememberScrollState())) {
            TextButton({ cam.diag() }, enabled = !cam.capturing) { Text("Diagnostik RAW", color = Gold) }
            TextButton(onLog) { Text("Log", color = Color.White) }
            TextButton({ cam.exportLog() }) { Text("Simpan log", color = Color.White) }
        }
        val tmp = remember { cam.tempMb() }
        TextButton({ cam.cleanTemp() }, enabled = cam.queue == 0 && !cam.capturing) { Text("Bersihkan data sementara (~$tmp MB)", color = Color.White) }
        Text("Diagnostik: arahkan ke adegan biasa yang terang, HP diam. Hasil: 2 zip di Download/HdrMerge (kirim yang 'ringkas').",
            color = Dim, fontSize = 11.sp)
    }
}
