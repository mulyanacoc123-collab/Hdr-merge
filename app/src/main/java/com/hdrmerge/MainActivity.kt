package com.hdrmerge

import android.app.Activity
import android.content.Intent
import android.os.Build
import androidx.activity.compose.BackHandler
import androidx.compose.ui.platform.LocalContext
import android.net.Uri
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.IntentCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import kotlinx.coroutines.delay
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform

class MainActivity : ComponentActivity() {
    private val vm: MainVm by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        SegRunner.app = applicationContext
        if (!Python.isStarted()) Python.start(AndroidPlatform(this))
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)   // long jobs: keep the screen (and the process) alive
        setContent { HdrApp(vm) }
        if (savedInstanceState == null) handlePresetIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handlePresetIntent(intent)
    }

    /** "Buka dengan" (VIEW) atau "Bagikan ke" (SEND) sebuah berkas .hdrpreset / .json -> impor preset */
    private fun handlePresetIntent(i: Intent?) {
        val uri: Uri? = when (i?.action) {
            Intent.ACTION_VIEW -> i.data
            Intent.ACTION_SEND -> IntentCompat.getParcelableExtra(i, Intent.EXTRA_STREAM, Uri::class.java)
            else -> null
        }
        if (uri != null) vm.importPreset(uri)
    }
}

@Composable
fun HdrApp(vm: MainVm = viewModel()) {
    val pickFrames = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { vm.onFramesPicked(it) }
    val pickOne = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { vm.onSinglePicked(it) }
    // Galeri: aplikasi galeri / pemilih foto sistem (DNG bertipe image/*)
    val pickFramesGallery = rememberLauncherForActivityResult(ActivityResultContracts.GetMultipleContents()) { vm.onFramesPicked(it) }
    val pickOneGallery = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { vm.onSinglePicked(it) }
    val pickPreset = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { u -> if (u != null) vm.importPreset(u) }
    val pickModel = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { us -> vm.aiPick(us) }
    val note = vm.notice
    val act = LocalContext.current as? Activity
    val askNotif = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { }
    LaunchedEffect(Unit) { if (Build.VERSION.SDK_INT >= 33) askNotif.launch("android.permission.POST_NOTIFICATIONS") }
    LaunchedEffect(note) { if (note != null) { delay(5000); if (vm.notice == note) vm.notice = null } }

    MaterialTheme(colorScheme = darkColorScheme()) {
        Surface(Modifier.fillMaxSize()) {
            // selama ada pekerjaan, tombol kembali hanya mengecilkan aplikasi (activity tidak dihancurkan)
            BackHandler(enabled = !vm.cameraOn && !vm.galleryOn && (vm.cam.queue > 0 || vm.running || vm.saving)) { act?.moveTaskToBack(true) }
            if (vm.galleryOn) GalleryScreen(vm)
            else if (vm.cameraOn) CameraScreen(vm)
            else Column(Modifier.fillMaxSize()) {
                // preview tetap di atas (tidak ikut tergulung) saat studio aktif
                if (vm.studioOn) StudioPreview(vm)
                Column(
                    Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    val vctx = LocalContext.current
                    val ver = remember { runCatching { vctx.packageManager.getPackageInfo(vctx.packageName, 0).versionName }.getOrNull() ?: "?" }
                    Text("HDR Merge", style = MaterialTheme.typography.headlineMedium)
                    Text("versi $ver", fontSize = 11.sp)
                    Button(vm::openCamera, enabled = !vm.running && !vm.saving, modifier = Modifier.fillMaxWidth()) {
                        Text(if (vm.cam.queue > 0) "📷  Kamera (${vm.cam.queue} foto diproses)" else "📷  Kamera")
                    }
                    OutlinedButton({ vm.galleryOn = true }, modifier = Modifier.fillMaxWidth()) { Text("Galeri HdrMerge") }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        FilterChip(vm.mode == 0, { vm.mode = 0 }, { Text("Merge frame") }, enabled = !vm.running)
                        FilterChip(vm.mode == 1, { vm.mode = 1 }, { Text("Studio DNG → JPEG") }, enabled = !vm.running)
                    }

                    if (vm.mode == 0) {
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedButton({ pickFrames.launch(arrayOf("*/*")) }, enabled = !vm.running) { Text("Tambah dari file") }
                            OutlinedButton({ pickFramesGallery.launch("image/*") }, enabled = !vm.running) { Text("Tambah dari Galeri") }
                        }
                        if (vm.frames.isNotEmpty()) TextButton({ vm.clearFrames() }, enabled = !vm.running) { Text("Kosongkan daftar frame") }
                        Text(
                            if (vm.frames.isEmpty()) "Belum ada frame dipilih"
                            else "${vm.frames.size} frame: " + vm.frames.joinToString { it.name.takeLast(26) },
                            fontSize = 12.sp
                        )
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Checkbox(vm.saveDng, { vm.saveDng = it }); Text("Hasil raw: simpan DNG HDR hasil merge")
                        }
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Checkbox(vm.saveJpg, { vm.saveJpg = it }); Text("Hasil proses: buka Studio JPEG setelah merge")
                        }
                    } else {
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedButton({ pickOne.launch(arrayOf("*/*")) }, enabled = !vm.running) { Text("Dari file") }
                            OutlinedButton({ pickOneGallery.launch("image/*") }, enabled = !vm.running) { Text("Dari Galeri") }
                        }
                        Text(vm.single?.name ?: "Belum ada DNG dipilih", fontSize = 12.sp)
                    }

                    Button(vm::start, enabled = vm.canStart, modifier = Modifier.fillMaxWidth()) {
                        Text(
                            when {
                                vm.running -> "Memproses… (jangan tutup aplikasi)"
                                vm.mode == 0 -> "Mulai merge"
                                else -> "Buka studio"
                            }
                        )
                    }
                    if (vm.running) LinearProgressIndicator(Modifier.fillMaxWidth())

                    if (vm.log.isNotEmpty()) {
                        Text(
                            vm.log, fontFamily = FontFamily.Monospace, fontSize = 11.sp,
                            modifier = Modifier.fillMaxWidth().heightIn(max = 160.dp).verticalScroll(rememberScrollState())
                        )
                    }
                    note?.let { Text("ℹ $it", color = MaterialTheme.colorScheme.primary) }
                    if (vm.studioOn) StudioControls(vm, { pickPreset.launch(arrayOf("*/*")) }, { pickModel.launch(arrayOf("*/*")) })
                    vm.saved.forEach { Text("✔ Tersimpan: $it") }
                }
            }
        }
    }
}

/** bagian yang tetap di atas layar: preview (atau jendela 100%) + tombol cepat */
@Composable
private fun StudioPreview(vm: MainVm) {
    val maxH = (LocalConfiguration.current.screenHeightDp * 0.40f).dp
    var box by remember { mutableStateOf(IntSize.Zero) }
    val crop = vm.crop
    val shown = crop ?: (if (vm.showDefault) vm.defaultPreview ?: vm.preview else vm.preview)
    Column(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp)) {
        Box(Modifier.fillMaxWidth().height(maxH).onSizeChanged { box = it }, contentAlignment = Alignment.Center) {
            shown?.let { bmp ->
                Image(
                    bmp, null,
                    Modifier.fillMaxSize().pointerInput(shown, box) {
                        detectTapGestures { o ->
                            if (crop == null && box.width > 0 && box.height > 0) {
                                // koordinat ketukan -> posisi di gambar (gambar di-Fit, jadi ada pinggiran kosong)
                                val ar = bmp.width.toFloat() / bmp.height
                                val bw = box.width.toFloat(); val bh = box.height.toFloat()
                                val dw = if (bw / bh > ar) bh * ar else bw
                                val dh = if (bw / bh > ar) bh else bw / ar
                                val fx = (o.x - (bw - dw) / 2) / dw
                                val fy = (o.y - (bh - dh) / 2) / dh
                                if (fx in 0f..1f && fy in 0f..1f) vm.showCrop(fx, fy)
                            }
                        }
                    },
                    contentScale = ContentScale.Fit
                )
            }
            if (vm.busy) LinearProgressIndicator(Modifier.fillMaxWidth().align(Alignment.TopCenter))
        }
        Row(
            Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically
        ) {
            FilterChip(vm.showDefault, { vm.showDefault = !vm.showDefault }, { Text("Bandingkan netral") })
            TextButton(vm::reset) { Text("Reset") }
            TextButton(vm::autoWb) { Text("WB otomatis") }
            if (crop != null) TextButton({ vm.closeCrop() }) { Text("Tutup 100%") }
            else Text("Ketuk gambar = 100% (ikut refresh saat slider digeser)", fontSize = 11.sp)
        }
    }
}

@Composable
private fun StudioControls(vm: MainVm, onImport: () -> Unit, onPickModel: () -> Unit) {
    Text("Studio JPEG", style = MaterialTheme.typography.titleLarge)

    Text("Preset (★ = buatan sendiri)", style = MaterialTheme.typography.titleSmall)
    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        vm.allPresets.forEachIndexed { i, p -> FilterChip(vm.preset == i, { vm.applyPreset(i) }, { Text(if (p.user) "★ ${p.name}" else p.name) }) }
    }
    var ask by remember { mutableStateOf(false) }
    val cur = vm.allPresets.getOrNull(vm.preset)
    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        OutlinedButton({ ask = true }) { Text("Simpan preset") }
        OutlinedButton(onImport) { Text("Impor") }
        OutlinedButton({ vm.sharePreset(vm.preset) }) { Text("Bagikan") }
        OutlinedButton({ vm.exportPreset(vm.preset) }) { Text("Ke Download") }
        if (cur?.user == true) TextButton({ vm.deleteUserPreset(vm.preset) }) { Text("Hapus") }
    }
    if (ask) {
        var name by remember { mutableStateOf(cur?.takeIf { it.user }?.name ?: "") }
        AlertDialog(
            onDismissRequest = { ask = false },
            confirmButton = { TextButton({ vm.saveUserPreset(name); ask = false }, enabled = name.isNotBlank()) { Text("Simpan") } },
            dismissButton = { TextButton({ ask = false }) { Text("Batal") } },
            title = { Text("Simpan preset") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Menyimpan semua nilai slider saat ini. Nama yang sama akan ditimpa.", fontSize = 12.sp)
                    OutlinedTextField(name, { name = it.take(40) }, singleLine = true, label = { Text("Nama preset") })
                }
            }
        )
    }

    GROUPS.forEachIndexed { i, (title, specs) ->
        var open by remember { mutableStateOf(i == 0) }
        TextButton({ open = !open }) { Text((if (open) "▼ " else "▶ ") + title) }
        if (open) specs.forEach { s -> Knob(s.label, vm.vals[s.key] ?: s.def, s.min..s.max) { v -> vm.setVal(s.key, v) } }
    }

    var semOpen by remember { mutableStateOf(true) }
    TextButton({ semOpen = !semOpen }) { Text((if (semOpen) "▼ " else "▶ ") + "Semantic tuning: " + SEM_MODES[vm.semMode]) }
    if (semOpen) SemPanel(vm)

    // color grading 3 arah
    var gradOpen by remember { mutableStateOf(false) }
    TextButton({ gradOpen = !gradOpen }) { Text((if (gradOpen) "▼ " else "▶ ") + "Color grading 3 arah (roda: bayangan / tengah / sorotan)") }
    if (gradOpen) GradingPanel(vm)

    // AI restorasi offline
    var aiOpen by remember { mutableStateOf(false) }
    TextButton({ aiOpen = !aiOpen }) { Text((if (aiOpen) "▼ " else "▶ ") + "AI restorasi offline (denoise / sharpen, tanpa internet)" + if ((vm.vals["ai"] ?: 0f) > 0f) "  ● AKTIF" else "") }
    if (aiOpen) AiPanel(vm, onPickModel)

    // color mixer
    var mixOpen by remember { mutableStateOf(false) }
    var band by remember { mutableIntStateOf(3) }
    TextButton({ mixOpen = !mixOpen }) { Text((if (mixOpen) "▼ " else "▶ ") + "Color mixer (hue / saturasi / luminance per warna)") }
    if (mixOpen) {
        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            BANDS.forEachIndexed { i, (k, name) ->
                val used = MIXER_CH.any { (c, _) -> (vm.vals["mx_${k}_$c"] ?: 0f) != 0f }
                FilterChip(band == i, { band = i }, { Text(if (used) "$name •" else name) })
            }
        }
        val bk = BANDS[band].first
        MIXER_CH.forEach { (c, n) ->
            val key = "mx_${bk}_$c"
            Knob("${BANDS[band].second}: $n", vm.vals[key] ?: 0f, -1f..1f) { v -> vm.setVal(key, v) }
        }
        TextButton({ vm.resetBand(bk) }) { Text("Reset ${BANDS[band].second}") }
    }

    Button(vm::saveJpeg, enabled = !vm.saving && !vm.running, modifier = Modifier.fillMaxWidth()) {
        Text(if (vm.saving) "Menyimpan JPEG…" else "Simpan JPEG")
    }
    if (vm.saving) LinearProgressIndicator(Modifier.fillMaxWidth())
}

/** mode semantic, overlay area + legenda, simpan berkas debug */
@Composable
private fun SemPanel(vm: MainVm) {
    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        SEM_MODES.forEachIndexed { i, n -> FilterChip(vm.semMode == i, { vm.chooseSem(i) }, { Text(n) }) }
    }
    if (vm.semInfo.isNotEmpty()) Text("Aktif: " + vm.semInfo, fontSize = 12.sp)
    Row(verticalAlignment = Alignment.CenterVertically) {
        Checkbox(vm.semOverlay, { vm.toggleSemOverlay(it) }); Text("Tampilkan overlay area (tidak ikut ke JPEG hasil)", fontSize = 13.sp)
    }
    if (vm.semOverlay) SEM_LEGEND.chunked(3).forEach { row ->
        Row(Modifier.fillMaxWidth()) {
            row.forEach { (name, argb) ->
                Row(Modifier.weight(1f), verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(12.dp).background(Color(argb)))
                    Text(" $name", fontSize = 10.sp)
                }
            }
        }
    }
    var area by remember { mutableIntStateOf(0) }
    Text("Atur per area (aktif bila mode bukan Off dan area terdeteksi):", fontSize = 12.sp)
    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        AREA_KEYS.forEachIndexed { i, k ->
            val used = AREA_CH.any { (c, _) -> (vm.vals["a_${k}_$c"] ?: 0f) != 0f }
            FilterChip(area == i, { area = i }, { Text(SEM_LEGEND[i].first + if (used) " •" else "") })
        }
    }
    val ak = AREA_KEYS[area]
    AREA_CH.forEach { (c, n) -> val key = "a_${ak}_$c"; Knob(n, vm.vals[key] ?: 0f, -1f..1f) { vm.setVal(key, it) } }
    if (ak == "langit") SKY_SPECS.forEach { s -> Knob(s.label, vm.vals[s.key] ?: s.def, s.min..s.max) { vm.setVal(s.key, it) } }
    TextButton({ vm.putVals(AREA_CH.associate { "a_${ak}_${it.first}" to 0f } + if (ak == "langit") mapOf("a_langit_gstr" to 0f) else emptyMap()) }) { Text("Reset area ini") }
    Text("Denoise saat merge:", fontSize = 12.sp)
    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        listOf(0f to "Mati", 0.6f to "Lembut", 1f to "Normal", 1.5f to "Kuat").forEach { (v, n) -> FilterChip(vm.mergeDn == v, { vm.chooseMergeDn(v) }, { Text(n) }) }
    }
    OutlinedButton({ vm.saveSemDebug() }, enabled = !vm.saving) { Text("Simpan overlay/debug (berkas terpisah)") }
}

/** model ONNX offline: pilih, muat & uji, ON/OFF dan kekuatan. Tanpa model / gagal -> pemrosesan deterministik */
@Composable
private fun AiPanel(vm: MainVm, onPickModel: () -> Unit) {
    val on = (vm.vals["ai"] ?: 0f) > 0f
    Text(vm.aiStatus, fontSize = 12.sp)
    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        OutlinedButton(onPickModel, enabled = !vm.aiBusy) { Text("Pilih model (.onnx + .data / .zip)") }
        OutlinedButton({ vm.aiUseTestModel() }) { Text("Model uji") }
        OutlinedButton({ vm.aiUseTestModel("restore_guided.onnx") }) { Text("Filter halus (ONNX)") }
        OutlinedButton({ vm.aiSelfTest() }, enabled = !vm.aiBusy && vm.aiModel.isNotEmpty()) { Text(if (vm.aiBusy) "Memuat…" else "Muat & uji") }
    }
    Row(verticalAlignment = Alignment.CenterVertically) {
        Checkbox(on, { vm.setVal("ai", if (it) (if ((vm.vals["ai"] ?: 0f) > 0f) vm.vals["ai"]!! else 1f) else 0f) }); Text("AI aktif (matikan = bandingkan dengan pemrosesan deterministik)", fontSize = 13.sp)
    }
    Knob("Kekuatan AI (campuran AI dan gambar asli)", vm.vals["ai"] ?: 0f, 0f..1f) { vm.setVal("ai", it) }
    Row(verticalAlignment = Alignment.CenterVertically) { Checkbox(vm.aiNnapi, { vm.aiSetFlags(nnapi = it) }); Text("Percepat dengan NNAPI bila ada (gagal = CPU)", fontSize = 12.sp) }
    Row(verticalAlignment = Alignment.CenterVertically) { Checkbox(vm.aiResidual, { vm.aiSetFlags(residual = it) }); Text("Model memprediksi residu derau (DnCNN-style)", fontSize = 12.sp) }
    Row(verticalAlignment = Alignment.CenterVertically) { Checkbox(vm.aiScale255, { vm.aiSetFlags(scale255 = it) }); Text("Model memakai skala 0–255 (bukan 0–1)", fontSize = 12.sp) }
    Text("AI hanya dijalankan pada Simpan JPEG, jendela 100%, dan hasil kamera (bukan di preview 900 px). Per tile 256 px; foto 7,7 MP bisa memakan beberapa menit di CPU.", fontSize = 11.sp)
}

/** tiga roda warna + kontrol di bawah roda terpilih (luminance, saturasi, reset) + blending dan balance */
@Composable
private fun GradingPanel(vm: MainVm) {
    var sel by remember { mutableIntStateOf(1) }
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceEvenly) {
        WHEELS.forEachIndexed { i, (k, name) ->
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Text(name, fontSize = 12.sp, color = if (sel == i) MaterialTheme.colorScheme.primary else Color.Unspecified)
                ColorWheel(vm.vals["cg${k}_h"] ?: 0f, vm.vals["cg${k}_s"] ?: 0f, sel == i,
                    onChange = { h, a -> vm.putVals(mapOf("cg${k}_h" to h, "cg${k}_s" to a)) },
                    onReset = { vm.resetWheel(k) }, onTouch = { sel = i })
            }
        }
    }
    val (k, name) = WHEELS[sel]
    Text("$name: geser titik di roda (pusat = netral, tepi = kuat). Ketuk dua kali = reset roda itu.", fontSize = 11.sp)
    Knob("$name: luminance", vm.vals["cg${k}_l"] ?: 0f, -1f..1f) { vm.setVal("cg${k}_l", it) }
    Knob("$name: saturasi", vm.vals["cg${k}_x"] ?: 0f, -1f..1f) { vm.setVal("cg${k}_x", it) }
    TextButton({ vm.resetWheel(k) }) { Text("Reset $name") }
    Knob("Blending (lebar peralihan antar bayangan / tengah / sorotan)", vm.vals["cg_blend"] ?: 0.5f, 0f..1f) { vm.setVal("cg_blend", it) }
    Knob("Balance (kiri = bayangan lebih sempit, kanan = bayangan lebih luas)", vm.vals["cg_bal"] ?: 0f, -1f..1f) { vm.setVal("cg_bal", it) }
}

@Composable
private fun Knob(label: String, value: Float, range: ClosedFloatingPointRange<Float>, onChange: (Float) -> Unit) {
    Column {
        Text("$label: ${"%.2f".format(value)}", fontSize = 12.sp)
        Slider(value, onChange, valueRange = range)
    }
}
