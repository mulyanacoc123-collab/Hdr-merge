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
import androidx.compose.foundation.Image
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
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Checkbox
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

    BackHandler { if (showSettings) showSettings = false else vm.cameraOn = false }
    LaunchedEffect(Unit) { cam.loadLenses(); cam.updateLut(); if (!granted) ask.launch(Manifest.permission.CAMERA) }
    LaunchedEffect(cam.lutOn) { cam.renderer.lutOn = cam.lutOn; cam.renderer.view?.requestRender() }
    DisposableEffect(Unit) {
        val act = ctx as? Activity
        val old = act?.requestedOrientation ?: ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
        act?.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
        val ol = object : OrientationEventListener(ctx) {
            override fun onOrientationChanged(o: Int) { if (o != ORIENTATION_UNKNOWN) cam.deviceDeg = ((o + 45) / 90 * 90) % 360 }
        }
        ol.enable()
        onDispose { ol.disable(); act?.requestedOrientation = old; cam.stop() }
    }

    Column(Modifier.fillMaxSize().background(Color.Black)) {
        // ---- bar atas: kembali, lensa, pengaturan
        Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            TextButton({ vm.cameraOn = false }) { Text("←", color = Color.White, fontSize = 20.sp) }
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
            TextButton({ showSettings = !showSettings }) { Text("⚙", color = if (showSettings) Gold else Color.White, fontSize = 20.sp) }
        }

        // ---- viewfinder 3:4
        Box(Modifier.fillMaxWidth().aspectRatio(3f / 4f)) {
            if (granted) AndroidView(factory = { c ->
                GLSurfaceView(c).apply {
                    setEGLContextClientVersion(3)
                    cam.renderer.view = this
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
            Text(cam.meter + if (cam.lutOn) "  ·  pratinjau preset (perkiraan)" else "", color = Color.White, fontSize = 12.sp, fontFamily = FontFamily.Monospace,
                modifier = Modifier.align(Alignment.TopStart).padding(8.dp).background(Color(0x66000000), RoundedCornerShape(6.dp)).padding(horizontal = 6.dp, vertical = 2.dp))
            if (cam.status.isNotEmpty()) Text(cam.status, color = Color.White, fontSize = 12.sp,
                modifier = Modifier.align(Alignment.BottomCenter).padding(8.dp).background(Color(0x99000000), RoundedCornerShape(8.dp)).padding(horizontal = 10.dp, vertical = 4.dp))
            if (showSettings) CamSettings(vm, Modifier.align(Alignment.TopCenter)) { showLog = !showLog; showSettings = false }
            if (showLog) Text(cam.lines.takeLast(22).joinToString("\n"), color = Color(0xFF9EFF9E), fontSize = 9.sp, fontFamily = FontFamily.Monospace,
                modifier = Modifier.align(Alignment.TopCenter).fillMaxWidth().padding(top = 28.dp).background(Color(0xAA000000)).padding(6.dp).clickable { showLog = false })
        }

        // ---- preset
        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 8.dp, vertical = 6.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            vm.allPresets.forEachIndexed { i, p ->
                val on = i == cam.presetIdx
                Text(if (p.user) "★ ${p.name}" else p.name, color = if (on) Color.Black else Color.White, fontSize = 12.sp,
                    modifier = Modifier.clip(RoundedCornerShape(14.dp)).background(if (on) Gold else Color(0x22FFFFFF))
                        .clickable { cam.selectPreset(i) }.padding(horizontal = 12.dp, vertical = 5.dp))
            }
        }

        if (cam.mode == 1) ProPanel(cam)
        Spacer(Modifier.weight(1f))

        // ---- mode
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.Center) {
            listOf("MALAM", "FOTO", "PRO").forEachIndexed { i, name ->
                val m = i - 1                                     // MALAM belum ada (tahap terakhir)
                val on = m == cam.mode
                Text(name, color = when { m < 0 -> Color(0x55FFFFFF); on -> Gold; else -> Color.White }, fontSize = 13.sp,
                    fontWeight = if (on) FontWeight.Bold else FontWeight.Normal,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp).clickable(enabled = m >= 0 && !cam.capturing) { cam.switchMode(m) })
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
                .background(if (cam.capturing) Color(0xFF888888) else if (cam.mode == 1) Gold else Color.White)
                .clickable(enabled = granted && !cam.capturing) { cam.shoot() })
            Box(Modifier.size(56.dp).clip(CircleShape).background(Color(0xFF222222)).clickable {
                if (cam.lenses.isNotEmpty()) cam.selectLens((cam.lensIdx + 1) % cam.lenses.size)
            }, contentAlignment = Alignment.Center) { Text("⟲", color = Color.White, fontSize = 22.sp) }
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
            val eLo = lg(maxOf(l.expMin, 125_000L).toFloat()); val eHi = lg(minOf(l.expMax, 1_000_000_000L).toFloat())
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
