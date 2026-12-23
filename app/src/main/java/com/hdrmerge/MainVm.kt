package com.hdrmerge

import android.app.Application
import android.content.ClipData
import android.content.ContentValues
import android.content.Intent
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import android.provider.OpenableColumns
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.core.content.FileProvider
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.chaquo.python.Python
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

data class Picked(val uri: Uri, val name: String)
data class Spec(val key: String, val label: String, val min: Float, val max: Float, val def: Float)

/** every JPEG setting; the keys are the ones hdr_render.py understands */
val GROUPS: List<Pair<String, List<Spec>>> = listOf(
    "Cahaya" to listOf(
        Spec("key", "Kecerahan", 0.06f, 0.8f, 0.2f),
        Spec("rng", "Kompresi rentang (stop), kecil = bayangan terangkat", 2f, 14f, 6f),
        Spec("rng_area", "Area kompresi rentang (kiri = hanya bayangan, tengah = semua, kanan = hanya sorotan / bayangan terlindungi)", -1f, 1f, 1f),
        Spec("gmax", "Batas pencerahan otomatis (EV); kecil = malam tetap gelap, noise tidak diangkat", 0f, 8f, 3.5f),
        Spec("shadows", "Bayangan (angkat / turunkan)", -2f, 5f, 0f),
        Spec("highlights", "Highlight (tekan / angkat)", -2f, 5f, 0f),
        Spec("ev", "EV pusat (dari kamera: kecerahan mengikuti eksposur yang dipilih saat memotret)", -3f, 3f, 0f),
        Spec("shlim", "Batas angkat bayangan (stop; kanan = tanpa batas)", 0.5f, 8f, 2.0f),
        Spec("nvis", "Angkat bayangan alami: hanya sejauh noise belum terlihat (0 = mati)", 0f, 0.08f, 0.02f),
        Spec("midtone", "Midtone", -1f, 1.5f, 0f),
        Spec("contrast", "Kontras", -1.5f, 1.5f, 0f),
        Spec("blackpt", "Titik hitam (kiri = pudar)", -1f, 2f, 0f),
    ),
    "Warna" to listOf(
        Spec("temp", "Suhu warna (biru ← → kuning)", -1.5f, 1.5f, 0f),
        Spec("awb", "WB otomatis dari isi gambar (0 = pakai WB kamera)", 0f, 1f, 0.75f),
        Spec("hlp", "Jaga langit / sorotan (0 = mati)", 0f, 1f, 0.7f),
        Spec("tint", "Tint (hijau ← → magenta)", -1.5f, 1.5f, 0f),
        Spec("sat", "Saturasi", 0f, 3f, 0.94f),
        Spec("vibrance", "Vibrance (warna pucat saja)", 0f, 3f, 0.1f),
        Spec("pop", "Pop warna (semua)", 0f, 3.5f, 1f),
        Spec("pop_green", "Pop hijau", 0f, 3f, 1f),
        Spec("pop_sky", "Pop langit", 0f, 3f, 1f),
        Spec("pop_red", "Pop merah", 0f, 3f, 1f),
        Spec("hue_l", "Gradasi SEMUA warna (terang → kuning/hangat, gelap → sejuk)", -2f, 2f, 0f),
    ),
    "Titik putih (area paling terang)" to listOf(
        Spec("wp_lvl", "Titik putih (kiri = turunkan, kanan = naikkan)", -1f, 1f, 0f),
        Spec("wp_rng", "Jangkauan titik putih (kanan = sampai lebih jauh ke bawah dari putih)", 0f, 1f, 0.5f),
        Spec("wp_tint", "Tint titik putih (← kebiruan   kekuningan →)", -1f, 1f, 0f),
        Spec("wp_sat", "Saturasi khusus area titik putih", -1f, 1f, 0f),
        Spec("wp_gstr", "Gradasi buatan di area titik putih (langit terang): kekuatan", 0f, 1f, 0f),
        Spec("wp_gang", "Arah gradasi (derajat: 0 kanan, 90 bawah, 270 atas)", 0f, 360f, 270f),
        Spec("wp_ghue", "Warna gradasi (hue: 40 merah, 70 jingga, 265 biru, 320 ungu)", 0f, 360f, 265f),
        Spec("wp_gpos", "Posisi gradasi", 0f, 1f, 0.5f),
    ),
    "Area gelap (kepekatan, saturasi, tepi)" to listOf(
        Spec("dk_val", "Kepekatan nilai gelap (kanan = lebih pekat, kiri = lebih terang)", -1f, 1f, 0f),
        Spec("dk_th", "Batas area gelap yang diatur (kanan = jangkauan lebih terang)", 5f, 60f, 30f),
        Spec("dk_edge", "Tepi area (kiri = tegas / clipping, kanan = sangat halus)", 0f, 1f, 0.5f),
        Spec("dk_sat", "Saturasi area gelap", -1f, 1f, 0f),
    ),
    "Penajaman lanjutan & noise bayangan (lihat di 100%)" to listOf(
        Spec("s_micro", "Tajam detail mikro / tekstur halus", 0f, 3f, 0.5f),
        Spec("s_edge", "Tajam tepi", 0f, 3f, 0.3f),
        Spec("s_local", "Kontras lokal", 0f, 2f, 0f),
        Spec("s_psh", "Lindungi bayangan dari penajaman", 0f, 1f, 0.6f),
        Spec("s_phl", "Lindungi highlight dari penajaman", 0f, 1f, 0.5f),
        Spec("s_noise", "Ambang noise (kanan = noise tidak ikut ditajamkan)", 0f, 4f, 1.5f),
        Spec("nr_mg", "Redam magenta / noise warna bayangan", 0f, 2f, 0f),
        Spec("nr_mid", "Redam noise terang pada gelap menengah", 0f, 1f, 0f),
    ),
    "Lensa ultrawide (vignette)" to listOf(
        Spec("vig", "Koreksi vignette (terangkan sudut)", 0f, 4f, 0f),
        Spec("vig_shape", "Bentuk vignette (kiri = tengah, kanan = pinggir)", -1f, 1f, 0f),
        Spec("vig_g", "Warna sudut: hijau ← → magenta", -1f, 1f, 0f),
        Spec("vig_b", "Warna sudut: biru ← → kuning", -1f, 1f, 0f),
    ),
    "Kedalaman & detail (lihat di 100%)" to listOf(
        Spec("depth", "Kedalaman (area gelap lebih dalam dan pekat)", 0f, 2.5f, 0f),
        Spec("dehaze", "Dehaze (kurangi kabut)", 0f, 2.5f, 0.2f),
        Spec("clarity", "Clarity (ketegasan tepi)", 0f, 3f, 0.9f),
        Spec("nprot", "Lindungi dari noise: clarity/tekstur/ketajaman tidak menguatkan noise (0 = mati)", 0f, 6f, 3f),
        Spec("nmag", "Redam derau magenta (bintik warna) di area gelap", 0f, 2f, 1.5f),
        Spec("prot", "Lindungi area gelap dari dehaze/clarity/tekstur (0 = mati)", 0f, 1f, 0.85f),
        Spec("prot_th", "Batas area gelap yang dilindungi (kanan = lebih banyak)", 0.05f, 0.7f, 0.3f),
        Spec("texture", "Tekstur (detail halus)", -1.5f, 2.5f, 0.25f),
        Spec("sharp", "Ketajaman dasar", 0f, 5f, 1.6f),
        Spec("denoise", "Denoise terang (bisa memicu posterisasi)", 0f, 3f, 0f),
        Spec("cdenoise", "Denoise warna (bintik pada warna jenuh)", 0f, 3f, 1f),
        Spec("defringe", "Defringe (garis warna di tepi)", 0f, 1f, 1f),
    ),
)

/** color mixer ala Lightroom: 8 warna x (hue, saturasi, luminance, gradasi); kunci "mx_<warna>_<h|s|l|g>" */
val BANDS = listOf("red" to "Merah", "orange" to "Oranye", "yellow" to "Kuning", "green" to "Hijau",
    "aqua" to "Aqua", "blue" to "Biru", "purple" to "Ungu", "magenta" to "Magenta")
val MIXER_CH = listOf("h" to "Hue", "s" to "Saturasi", "l" to "Luminance", "g" to "Gradasi (terang ↔ gelap)")
val MIXER_SPECS: List<Spec> = BANDS.flatMap { (k, _) -> MIXER_CH.map { (c, n) -> Spec("mx_${k}_$c", n, -1f, 1f, 0f) } }

/** color grading 3 arah: per rentang (s = bayangan, m = tengah, h = sorotan) hue 0..360, kekuatan, luminance, saturasi; plus blending dan balance */
val WHEELS = listOf("s" to "Bayangan", "m" to "Tengah", "h" to "Sorotan")
val WHEEL_SPECS: List<Spec> = WHEELS.flatMap { (r, n) -> listOf(
    Spec("cg${r}_h", "$n: hue", 0f, 360f, 0f), Spec("cg${r}_s", "$n: kekuatan", 0f, 1f, 0f),
    Spec("cg${r}_l", "$n: luminance", -1f, 1f, 0f), Spec("cg${r}_x", "$n: saturasi", -1f, 1f, 0f)) } +
    listOf(Spec("cg_blend", "Blending", 0f, 1f, 0.5f), Spec("cg_bal", "Balance", -1f, 1f, 0f))

/** kontrol per area semantic; urutan = SEM_LEGEND, kunci = KEYS di areas.py */
val AREA_KEYS = listOf("langit", "daun", "batu", "tanah", "air", "tembok", "kulit", "kayu", "kendaraan", "cahaya", "bayangan",
    "jalan", "lantai", "pakaian", "bangunan", "bunga", "kaca", "subjek")
val AREA_CH = listOf("sat" to "Saturasi", "satd" to "Saturasi di area gelap", "satb" to "Saturasi di area terang", "con" to "Kontras",
    "rng" to "Rentang (kanan = dipadatkan)", "det" to "Detail", "lum" to "Luminance", "hue" to "Hue", "grad" to "Gradasi (terang hangat, gelap sejuk)")
val SKY_SPECS: List<Spec> = listOf(Spec("a_langit_gstr", "Gradasi langit buatan: kekuatan", 0f, 1f, 0f),
    Spec("a_langit_gang", "Arah gradasi (derajat: 0 kanan, 90 bawah, 270 atas)", 0f, 360f, 270f),
    Spec("a_langit_ghue", "Warna gradasi (hue: 40 merah, 70 jingga, 265 biru, 320 ungu)", 0f, 360f, 265f),
    Spec("a_langit_gpos", "Posisi gradasi", 0f, 1f, 0.5f))
val AREA_SPECS: List<Spec> = AREA_KEYS.flatMap { k -> AREA_CH.map { (c, n) -> Spec("a_${k}_$c", n, -1f, 1f, 0f) } } + SKY_SPECS

val AI_SPECS: List<Spec> = listOf(Spec("ai", "Kekuatan AI restorasi offline (0 = mati)", 0f, 1f, 0f))

val SPEC_BY_KEY: Map<String, Spec> = (GROUPS.flatMap { it.second } + MIXER_SPECS + WHEEL_SPECS + AI_SPECS + AREA_SPECS).associateBy { it.key }
val DEFAULT_VALS: Map<String, Float> = SPEC_BY_KEY.mapValues { it.value.def }

/** Studio mulai dari "Netral" (semua slider di nilai netral); "Default" = preset awal yang dulu otomatis terpasang. Nilai preset = tebakan terarah, belum dikalibrasi */
data class Preset(val name: String, val values: Map<String, Float>, val user: Boolean = false, val file: String? = null)
val PRESETS = listOf(
    Preset("Netral", emptyMap()),
    Preset("Default", mapOf("vig" to 0.6f, "hue_l" to 0.3f, "depth" to 0.3f, "texture" to 0.3f, "dehaze" to 0.15f, "sharp" to 1.2f)),
    Preset("Dalam (ala gcam)", mapOf("vig" to 0.6f, "key" to 0.19f, "contrast" to 0.2f, "blackpt" to 0.2f, "depth" to 0.7f, "hue_l" to 0.7f, "sat" to 0.9f,
        "pop" to 0.8f, "clarity" to 0.7f, "texture" to 0.4f, "dehaze" to 0.3f, "sharp" to 1.3f)),
    Preset("Jepang (siang, dalam)", mapOf("vig" to 0.6f, "key" to 0.19f, "shadows" to -0.2f, "contrast" to 0.35f, "blackpt" to 0.2f, "depth" to 0.9f,
        "hue_l" to 1.1f, "sat" to 0.8f, "pop" to 0.7f, "vibrance" to 0.4f, "clarity" to 0.7f, "texture" to 0.4f, "dehaze" to 0.2f, "sharp" to 1.3f)),
    Preset("OnePlus 8 (siang, arah)", mapOf("vig" to 0.6f, "key" to 0.22f, "shadows" to 0.4f, "highlights" to 0.2f, "contrast" to 0.25f, "blackpt" to 0.1f,
        "depth" to 0.15f, "hue_l" to 0.15f, "pop" to 0.9f, "vibrance" to 0.2f, "mx_green_h" to -0.3f, "clarity" to 0.9f, "texture" to 0.6f,
        "dehaze" to 0.2f, "sharp" to 1.5f)),
    Preset("Malam (arah)", mapOf("vig" to 0.6f, "shlim" to 8f, "rng" to 5f, "shadows" to 1.2f, "highlights" to 1.4f, "dehaze" to 0.5f, "blackpt" to 0.3f, "depth" to 0.4f,
        "hue_l" to 0.3f, "contrast" to 0.2f, "sat" to 0.9f, "clarity" to 0.7f, "texture" to 0.3f, "cdenoise" to 2f, "sharp" to 1.1f)),
    Preset("Hidup (ala iPhone)", mapOf("vig" to 0.6f, "contrast" to 0.25f, "depth" to 0.5f, "hue_l" to 0.6f, "sat" to 1.1f, "vibrance" to 0.5f, "pop" to 1.2f,
        "clarity" to 0.7f, "texture" to 0.35f, "dehaze" to 0.25f, "sharp" to 1.3f)),
)

/** berkas preset (.hdrpreset = JSON): {"format":"hdrpreset","schema":1,"name":..,"values":{kunci: nilai}}. Dipakai Studio (dan nanti kamera). */
const val PRESET_EXT = "hdrpreset"

fun presetToJson(p: Preset): String = JSONObject().apply {
    put("format", "hdrpreset"); put("schema", 1); put("app", "HdrMerge"); put("name", p.name)
    put("values", JSONObject().apply { p.values.toSortedMap().forEach { (k, v) -> put(k, v.toDouble()) } })
}.toString(2)

/** impor aman: kunci yang tidak dikenal diabaikan, nilai dibatasi ke rentang slider. Juga menerima .json datar {kunci: nilai}. null = bukan preset */
fun presetFromJson(text: String, fallbackName: String): Preset? = runCatching {
    val o = JSONObject(text)
    val v = o.optJSONObject("values") ?: o
    val vals = mutableMapOf<String, Float>()
    for (k in v.keys()) {
        val spec = SPEC_BY_KEY[k] ?: continue
        val d = v.optDouble(k)
        if (!d.isNaN() && !d.isInfinite()) vals[k] = d.toFloat().coerceIn(spec.min, spec.max)
    }
    if (vals.isEmpty()) null
    else Preset(o.optString("name", "").trim().ifEmpty { fallbackName }.take(40), vals, user = true)
}.getOrNull()

/** mode semantic tuning (urutan = angka di areas.py) dan warna overlay (harus sama dengan CATS di areas.py) */
val SEM_MODES = listOf("Off", "Aturan bawaan", "TFLite", "Otomatis")
val SEM_LEGEND: List<Pair<String, Long>> = listOf(
    "Langit" to 0xFF008CFF, "Daun" to 0xFF00C800, "Bebatuan" to 0xFF8C8C8C, "Tanah" to 0xFF965A1E, "Air" to 0xFF00FFFF, "Tembok" to 0xFFF0E1A0,
    "Kulit" to 0xFFFFAA8C, "Kayu" to 0xFFC88200, "Kendaraan" to 0xFFFF0000, "Cahaya kuat" to 0xFFFFFF00, "Bayangan (arsir)" to 0xFF5A00A0,
    "Jalan/aspal" to 0xFF3C3C6E, "Lantai indoor" to 0xFFB4B450, "Pakaian/kain" to 0xFFFF00C8, "Bangunan/atap" to 0xFFFF7800,
    "Bunga/semak" to 0xFF96FF00, "Kaca/mengkilap" to 0xFFAADCFF, "Subjek/objek" to 0xFFFFFFFF)

/** UI state + jobs: (0) merge frames -> HDR DNG, (1) pick an existing merged DNG; both can open the JPEG studio (live preview). */
class MainVm(private val app: Application) : AndroidViewModel(app) {
    internal val pyDispatcher = Executors.newSingleThreadExecutor().asCoroutineDispatcher()   // Python calls run one at a time

    var mode by mutableIntStateOf(0)
    var frames by mutableStateOf<List<Picked>>(emptyList())
    var single by mutableStateOf<Picked?>(null)
    var saveDng by mutableStateOf(true)
    var saveJpg by mutableStateOf(true)
    var running by mutableStateOf(false)
    var log by mutableStateOf("")
    var saved by mutableStateOf<List<String>>(emptyList())

    // studio
    var studioOn by mutableStateOf(false)
    var userPresets by mutableStateOf<List<Preset>>(emptyList())
    val allPresets: List<Preset> get() = PRESETS + userPresets
    var preset by mutableIntStateOf(0)
    var vals by mutableStateOf(DEFAULT_VALS)
    var notice by mutableStateOf<String?>(null)
    var preview by mutableStateOf<ImageBitmap?>(null)
    var defaultPreview by mutableStateOf<ImageBitmap?>(null)
    var showDefault by mutableStateOf(false)
    var crop by mutableStateOf<ImageBitmap?>(null)
    var cropAt by mutableStateOf<Pair<Float, Float>?>(null)   // selama tidak null, setiap perubahan slider me-render ulang jendela 100%
    var busy by mutableStateOf(false)
    var saving by mutableStateOf(false)
    private var previewJob: Job? = null
    private var stamp = ""
    private var saveCount = 0

    init { loadUserPresets() }

    fun presetVals(i: Int): Map<String, Float> = DEFAULT_VALS + (allPresets.getOrNull(i)?.values ?: emptyMap())

    // ---- AI restorasi offline (ONNX Runtime di perangkat; Python membagi gambar jadi tile). Model tidak disertakan: pilih berkas .onnx sendiri.
    var aiModel by mutableStateOf("")
    var aiNnapi by mutableStateOf(false)
    var aiResidual by mutableStateOf(false)
    var aiScale255 by mutableStateOf(false)
    var aiStatus by mutableStateOf("Model AI belum dipilih. Tanpa model, pemrosesan deterministik (NLM / guided) tetap dipakai.")
    var aiBusy by mutableStateOf(false)
    private fun aiDir() = File(app.filesDir, "ai").apply { mkdirs() }
    fun aiCfgPath(): String = File(aiDir(), "config.json").absolutePath

    private fun aiSave() {
        runCatching { File(aiCfgPath()).writeText(JSONObject().apply { put("model", aiModel); put("nnapi", aiNnapi); put("residual", aiResidual); put("scale255", aiScale255) }.toString()) }
    }

    private fun aiLoadCfg() {
        runCatching {
            val o = JSONObject(File(aiCfgPath()).readText()); aiModel = o.optString("model"); aiNnapi = o.optBoolean("nnapi"); aiResidual = o.optBoolean("residual"); aiScale255 = o.optBoolean("scale255")
            if (aiModel.isNotEmpty() && File(aiModel).exists()) aiStatus = "Model: ${File(aiModel).name} (tekan \"Muat & uji\")"
        }
    }

    fun aiSetFlags(nnapi: Boolean = aiNnapi, residual: Boolean = aiResidual, scale255: Boolean = aiScale255) {
        aiNnapi = nnapi; aiResidual = residual; aiScale255 = scale255; aiSave()
        aiStatus = "Pengaturan model berubah: tekan \"Muat & uji\" untuk memastikan"
    }

    /**
     * Salin model pilihan pengguna ke files/ai/models. Boleh: .zip (mis. unduhan Qualcomm AI Hub), atau .onnx + .data dipilih
     * sekaligus, atau .data menyusul sendirian. Nama berkas dipertahankan karena .onnx merujuk .data lewat namanya.
     */
    fun aiPick(uris: List<Uri>) {
        if (uris.isEmpty() || aiBusy) return
        aiBusy = true; aiStatus = "Menyalin model…"
        viewModelScope.launch {
            val r = withContext(Dispatchers.IO) {
                runCatching {
                    val dir = File(aiDir(), "models").apply { mkdirs() }
                    val picked = uris.map { it to nameOf(it).substringAfterLast('/') }
                    val isModel = picked.any { it.second.endsWith(".onnx", true) || it.second.endsWith(".zip", true) }
                    // model baru: buang sisa model lama (nama .data sering sama, bobot lama tidak boleh terpakai)
                    if (isModel) (dir.listFiles() ?: emptyArray()).forEach { it.delete() }
                    var total = 0L
                    fun put(name: String, input: java.io.InputStream) {
                        val dst = File(dir, name)
                        dst.outputStream().use { o ->
                            val buf = ByteArray(1 shl 16)
                            while (true) {
                                val k = input.read(buf); if (k < 0) break
                                total += k; check(total <= 600_000_000L) { "model terlalu besar (> 600 MB)" }
                                o.write(buf, 0, k)
                            }
                        }
                    }
                    for ((uri, name) in picked) {
                        app.contentResolver.openInputStream(uri)!!.use { input ->
                            if (name.endsWith(".zip", true)) {
                                val z = java.util.zip.ZipInputStream(input)
                                while (true) {
                                    val en = z.nextEntry ?: break
                                    val base = en.name.substringAfterLast('/')
                                    if (!en.isDirectory && base.isNotEmpty() && !base.startsWith(".") && !base.endsWith(".json")) put(base, z)
                                }
                            } else if (name.isNotEmpty() && !name.startsWith(".")) put(name, input)
                            Unit
                        }
                    }
                    val models = (dir.listFiles() ?: emptyArray()).filter { it.name.endsWith(".onnx", true) }
                    check(models.isNotEmpty()) { "tidak ada berkas .onnx (pilih .onnx, bersama .data bila ada, atau zip-nya)" }
                    check(models.size == 1) { "ada ${models.size} berkas .onnx: pilih satu model saja" }
                    models[0].absolutePath
                }
            }
            r.onSuccess { path ->
                aiModel = path; aiSave()
                val info = withContext(pyDispatcher) {
                    runCatching { JSONObject(Python.getInstance().getModule("pipeline").callAttr("ai_inspect", path).toString()) }.getOrNull()
                }
                val missing = info?.optJSONArray("missing")
                aiStatus = when {
                    info == null -> "Model disalin: ${File(path).name}. Tekan \"Muat & uji\"."
                    !info.optBoolean("ok") -> "Gagal: ${info.optString("error")}"
                    missing != null && missing.length() > 0 ->
                        "Berkas bobot BELUM ADA: " + (0 until missing.length()).joinToString { missing.getString(it) } +
                        ". Tekan \"Pilih model\" lalu pilih .onnx dan .data sekaligus (atau zip-nya, atau pilih .data itu saja)."
                    else -> "Model dipilih: ${File(path).name}" +
                        (if ((info.optJSONArray("external")?.length() ?: 0) > 0) " + berkas bobot" else "") + ". Tekan \"Muat & uji\"."
                }
            }.onFailure { aiStatus = "Gagal menyalin model: ${it.message}" }
            aiBusy = false
        }
    }

    /** model uji bawaan (hanya memburamkan sedikit): untuk memastikan rantai tile + ONNX Runtime bekerja di HP ini */
    fun aiUseTestModel(asset: String = "test_blur.onnx") {
        viewModelScope.launch {
            val r = withContext(Dispatchers.IO) {
                runCatching {
                    val dst = File(File(aiDir(), "models").apply { mkdirs() }, asset)
                    app.assets.open("models/$asset").use { i -> dst.outputStream().use { o -> i.copyTo(o) } }; dst.absolutePath
                }
            }
            r.onSuccess { aiModel = it; aiResidual = false; aiScale255 = false; aiSave(); aiStatus = "$asset dipilih (filter bawaan, bukan AI terlatih). Tekan \"Muat & uji\"." }.onFailure { aiStatus = "Gagal: ${it.message}" }
        }
    }

    fun aiSelfTest() {
        if (aiBusy || aiModel.isEmpty()) { if (aiModel.isEmpty()) aiStatus = "Pilih model dulu"; return }
        aiBusy = true; aiStatus = "Memuat model…"
        val lf = File(app.cacheDir, "ai_test.txt").apply { writeText("") }
        viewModelScope.launch {
            val r = withContext(pyDispatcher) {
                runCatching { Python.getInstance().getModule("pipeline").callAttr("ai_selftest", aiCfgPath(), lf.absolutePath).toString() }.getOrElse { "GAGAL: $it" }
            }
            aiStatus = r.replace("|", " · "); aiBusy = false
        }
    }

    init { aiLoadCfg() }                                       // setelah semua properti AI dideklarasikan

    // ---- semantic tuning: pilihan ditulis ke files/sem.json, dibaca areas.py setiap render
    var semMode by mutableIntStateOf(3)
    var semOverlay by mutableStateOf(false)
    var semInfo by mutableStateOf("")
    var mergeDn by mutableStateOf(1f)                          // denoise saat merge: 0 mati, 0,6 lembut, 1 normal, 1,5 kuat

    var gpuOn by mutableStateOf(true)                          // v40: pakai GPU (OpenCL) bila build OpenCV memilikinya dan terbukti lebih cepat
    var mergeFast by mutableStateOf(true)                      // v34: merge cepat (fastmerge.py); false = merge lama

    private fun semWrite() {
        runCatching { File(app.filesDir, "sem.json").writeText(JSONObject().apply { put("mode", semMode); put("overlay", semOverlay); put("mf", mergeDn.toDouble()); put("fast", mergeFast); put("gpu", gpuOn) }.toString()) }
    }

    init {
        runCatching { val o = JSONObject(File(app.filesDir, "sem.json").readText()); semMode = o.optInt("mode", 3).coerceIn(0, 3); mergeDn = o.optDouble("mf", 1.0).toFloat(); mergeFast = o.optBoolean("fast", true); gpuOn = o.optBoolean("gpu", true) }
        semWrite()                                              // overlay selalu mulai mati
    }

    private fun semRefresh() {
        semWrite()
        if (!studioOn) return
        refreshDefault(); requestPreview(0)
        viewModelScope.launch {                                 // antre sesudah render di dispatcher Python yang sama
            delay(300)
            semInfo = withContext(pyDispatcher) { runCatching { Python.getInstance().getModule("pipeline").callAttr("semantic_status").toString() }.getOrDefault("") }
        }
    }

    fun toggleGpu(on: Boolean) { gpuOn = on; semWrite() }
    fun toggleMergeFast(on: Boolean) { mergeFast = on; semWrite() }
    fun chooseMergeDn(v: Float) { mergeDn = v; semWrite() }
    fun chooseSem(m: Int) { semMode = m; semRefresh() }
    fun toggleSemOverlay(on: Boolean) { semOverlay = on; semRefresh() }

    fun saveSemDebug() {
        if (saving || !studioOn) return
        saving = true
        val lf = logFile()
        viewModelScope.launch {
            val result = withContext(pyDispatcher) {
                runCatching {
                    val jpg = File(app.cacheDir, "sem_debug.jpg"); val txt = File(app.cacheDir, "sem_debug.txt")
                    val r = Python.getInstance().getModule("pipeline").callAttr("studio_debug", json(vals), jpg.absolutePath, txt.absolutePath).toString()
                    check(r == "OK") { "simpan debug gagal, lihat log" }
                    val tag = "HDR_${stamp}_area_${SimpleDateFormat("HHmmss", Locale.US).format(Date())}"
                    val out = listOf(export(jpg, "$tag.jpg", "image/jpeg"), export(txt, "$tag.txt", "text/plain"))
                    jpg.delete(); txt.delete(); out
                }
            }
            log = runCatching { lf.readText() }.getOrDefault(log)
            result.onSuccess { saved = saved + it }.onFailure { log += "\nGALAT: ${it.message}" }
            saving = false
        }
    }

    // kamera (v15)
    var cameraOn by mutableStateOf(false)
    var galleryOn by mutableStateOf(false)
    val cam = CamCtl(this, app)

    fun openCamera() {
        if (running || saving) return
        studioOn = false; preview = null; defaultPreview = null; crop = null; cropAt = null
        cameraOn = true
    }

    /** foto dari kamera -> Studio (resolusi penuh); preset = preset yang dipakai saat memotret */
    fun openStudioFromFile(f: File, presetIdx: Int) {
        cameraOn = false; mode = 1; running = true; saved = emptyList(); studioOn = false; log = ""
        preview = null; defaultPreview = null; crop = null; cropAt = null; showDefault = false; saveCount = 0
        stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val lf = logFile().apply { writeText("") }
        viewModelScope.launch {
            val r = withContext(pyDispatcher) {
                runCatching { Python.getInstance().getModule("pipeline").callAttr("studio_open", f.absolutePath, lf.absolutePath, 1.0, aiCfgPath()).toString() }.getOrElse { "ERROR $it" }
            }
            log = runCatching { lf.readText() }.getOrDefault("")
            running = false
            if (r == "OK") {
                single = Picked(Uri.fromFile(f), "foto kamera terakhir")
                preset = presetIdx.coerceIn(0, allPresets.size - 1); vals = presetVals(preset)
                studioOn = true; refreshDefault(); requestPreview(0)
            } else log += "\nGALAT: Studio gagal membuka foto kamera"
        }
    }

    override fun onCleared() { cam.release(); super.onCleared() }

    val canStart: Boolean
        get() = !running && !saving && cam.queue == 0 && !cameraOn && if (mode == 0) frames.size >= 2 && (saveDng || saveJpg) else single != null

    private fun nameOf(uri: Uri): String =
        app.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        } ?: "file_${uri.hashCode()}.dng"

    /** menambah (bukan mengganti) frame; bisa dipanggil berulang dari file manager maupun Galeri */
    fun onFramesPicked(uris: List<Uri>) {
        val have = frames.map { it.uri }.toSet()
        frames = frames + uris.filter { it !in have }.map { Picked(it, nameOf(it)) }
    }
    fun clearFrames() { frames = emptyList() }
    fun onSinglePicked(uri: Uri?) { single = uri?.let { Picked(it, nameOf(it)) } }

    private fun json(m: Map<String, Float>): String =
        JSONObject().apply { m.forEach { (k, v) -> put(k, v.toDouble()) } }.toString()

    private fun logFile() = File(app.cacheDir, "progress.txt")

    // ---------------------------------------------------------------- merge / open
    fun start() {
        if (!canStart) return
        running = true; saved = emptyList(); studioOn = false; preview = null; defaultPreview = null; crop = null; cropAt = null
        showDefault = false; preset = 0; vals = presetVals(0); saveCount = 0; log = ""
        val lf = logFile().apply { writeText("") }
        Proc.show(app, "merge", "Merge / membuka DNG")
        viewModelScope.launch {
            val poller = launch { while (isActive) { log = runCatching { lf.readText() }.getOrDefault(log); delay(600) } }
            val result = withContext(pyDispatcher) { runCatching { work(lf) } }
            poller.cancel()
            log = runCatching { lf.readText() }.getOrDefault(log)
            result.onSuccess { saved = it.first; if (it.second) { studioOn = true; refreshDefault(); requestPreview(0) } }
                .onFailure { log += "\nGALAT: ${it.message}" }
            running = false
            Proc.done(app, "merge")
        }
    }

    private fun work(lf: File): Pair<List<String>, Boolean> {
        val m = Python.getInstance().getModule("pipeline")
        stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val dir = File(app.cacheDir, "work").apply { deleteRecursively(); mkdirs() }
        val out = mutableListOf<String>()
        val dng: File
        if (mode == 0) {
            val fd = File(dir, "frames").apply { mkdirs() }
            frames.forEach { copy(it, File(fd, it.name)) }          // original names kept: the ISO is read from them
            dng = File(dir, "HDR_$stamp.dng")
            val r = m.callAttr("merge", fd.absolutePath, dng.absolutePath, lf.absolutePath).toString()
            check(r == "OK") { "merge gagal, lihat log" }
            if (saveDng) out += export(dng, dng.name, "image/x-adobe-dng")
        } else {
            dng = File(dir, "input.dng"); copy(single!!, dng)
        }
        val wantStudio = mode == 1 || saveJpg
        if (wantStudio) {
            val r = m.callAttr("studio_open", dng.absolutePath, lf.absolutePath, 1.0, aiCfgPath()).toString()
            check(r == "OK") { "gagal membuka DNG untuk studio, lihat log" }
        }
        dir.deleteRecursively()                                      // the DNG now lives in Python's memory
        return Pair(out, wantStudio)
    }

    // ---------------------------------------------------------------- studio: live preview
    fun setVal(key: String, v: Float) { vals = vals + (key to v); requestPreview() }
    fun putVals(m: Map<String, Float>) { vals = vals + m; requestPreview() }
    fun resetWheel(r: String) { vals = vals + listOf("h", "s", "l", "x").associate { "cg${r}_$it" to 0f }; requestPreview(0) }
    fun reset() { vals = presetVals(preset); requestPreview(0) }
    fun applyPreset(i: Int) { preset = i; vals = presetVals(i); requestPreview(0) }
    fun resetBand(k: String) { vals = vals + MIXER_CH.map { "mx_${k}_${it.first}" to 0f }; requestPreview(0) }

    fun requestPreview(delayMs: Long = 120) {
        previewJob?.cancel()
        previewJob = viewModelScope.launch {
            delay(if (cropAt != null && delayMs > 0) 250 else delayMs)
            busy = true
            val at = cropAt
            if (at != null) {                      // jendela 100% sedang tampil: render ulang jendela itu (preview kecil tidak terlihat)
                val img = withContext(pyDispatcher) { runCatching { renderCrop(vals, at.first, at.second) }.getOrNull() }
                if (img != null && cropAt != null) crop = img
            } else {
                val img = withContext(pyDispatcher) { runCatching { renderPreview(vals) }.getOrNull() }
                if (img != null) preview = img
            }
            busy = false
        }
    }

    private fun refreshDefault() {
        viewModelScope.launch {
            defaultPreview = withContext(pyDispatcher) { runCatching { renderPreview(DEFAULT_VALS) }.getOrNull() }
        }
    }

    private fun renderPreview(m: Map<String, Float>): ImageBitmap? {
        val f = File(app.cacheDir, "studio_prev_${m.hashCode()}.jpg")
        val r = Python.getInstance().getModule("pipeline").callAttr("studio_preview", json(m), f.absolutePath).toString()
        if (r.startsWith("ERROR")) return null
        val bmp = BitmapFactory.decodeFile(f.absolutePath)?.asImageBitmap()
        f.delete()
        return bmp
    }

    private fun renderCrop(m: Map<String, Float>, fx: Float, fy: Float): ImageBitmap? {
        val f = File(app.cacheDir, "studio_crop.jpg")
        val r = Python.getInstance().getModule("pipeline").callAttr("studio_crop", json(m), fx.toDouble(), fy.toDouble(), f.absolutePath).toString()
        return if (r == "OK") BitmapFactory.decodeFile(f.absolutePath)?.asImageBitmap() else null
    }

    /** jendela 100% di sekitar titik yang diketuk (fx, fy 0..1); selanjutnya ikut refresh saat slider digeser */
    fun showCrop(fx: Float, fy: Float) { cropAt = fx to fy; requestPreview(0) }
    fun closeCrop() { cropAt = null; crop = null; requestPreview(0) }

    fun autoWb() {
        viewModelScope.launch {
            val js = withContext(pyDispatcher) {
                runCatching { Python.getInstance().getModule("pipeline").callAttr("studio_auto_wb").toString() }.getOrNull()
            }
            if (js != null && !js.startsWith("ERROR")) {
                val o = JSONObject(js)
                vals = vals + ("temp" to o.getDouble("temp").toFloat()) + ("tint" to o.getDouble("tint").toFloat())
                requestPreview(0)
            }
        }
    }

    // ---------------------------------------------------------------- preset sendiri (simpan / impor / bagikan)
    private fun presetDir() = File(app.filesDir, "presets").apply { mkdirs() }
    private fun fileName(name: String) =
        name.replace(Regex("[^A-Za-z0-9_-]+"), "_").trim('_').ifEmpty { "preset" } + ".$PRESET_EXT"

    private fun loadUserPresets() {
        userPresets = (presetDir().listFiles() ?: emptyArray())
            .filter { it.name.endsWith(".$PRESET_EXT") }
            .mapNotNull { f -> runCatching { presetFromJson(f.readText(), f.nameWithoutExtension) }.getOrNull()?.copy(file = f.name) }
            .sortedBy { it.name.lowercase(Locale.ROOT) }
    }

    private fun selectUser(name: String) {
        val i = allPresets.indexOfFirst { it.user && it.name == name }
        if (i >= 0) preset = i
    }

    /** menyimpan SEMUA nilai slider saat ini; nama sama = ditimpa */
    fun saveUserPreset(name: String) {
        val n = name.trim().take(40)
        if (n.isEmpty()) return
        runCatching { File(presetDir(), fileName(n)).writeText(presetToJson(Preset(n, vals))) }
            .onSuccess { loadUserPresets(); selectUser(n); notice = "Preset \"$n\" disimpan" }
            .onFailure { notice = "Gagal menyimpan preset: ${it.message}" }
    }

    fun deleteUserPreset(i: Int) {
        val p = allPresets.getOrNull(i) ?: return
        if (!p.user || p.file == null) return
        File(presetDir(), p.file).delete()
        loadUserPresets(); preset = 0; notice = "Preset \"${p.name}\" dihapus (nilai slider tetap)"
    }

    /** dari tombol Impor, "Buka dengan" di file manager, atau Bagikan ke HdrMerge */
    fun importPreset(uri: Uri) {
        viewModelScope.launch {
            val p = withContext(Dispatchers.IO) {
                runCatching {
                    val bytes = app.contentResolver.openInputStream(uri)!!.use { it.readBytes() }
                    check(bytes.size <= 256_000) { "berkas terlalu besar" }
                    presetFromJson(bytes.toString(Charsets.UTF_8), nameOf(uri).substringBeforeLast('.'))
                        ?.also { File(presetDir(), fileName(it.name)).writeText(presetToJson(it)) }
                }.getOrNull()
            }
            if (p == null) { notice = "Bukan berkas preset yang valid"; return@launch }
            loadUserPresets()
            notice = "Preset \"${p.name}\" diimpor (${p.values.size} nilai)"
            if (studioOn) { selectUser(p.name); vals = presetVals(preset); requestPreview(0) }
        }
    }

    private fun presetFile(i: Int): File? {
        val p = allPresets.getOrNull(i) ?: return null
        val f = File(File(app.cacheDir, "share").apply { mkdirs() }, fileName(p.name))
        f.writeText(presetToJson(Preset(p.name, DEFAULT_VALS + p.values)))     // nilai lengkap, juga untuk preset bawaan
        return f
    }

    fun sharePreset(i: Int) {
        val f = presetFile(i) ?: return
        runCatching {
            val uri = FileProvider.getUriForFile(app, "${app.packageName}.files", f)
            val send = Intent(Intent.ACTION_SEND).apply {
                type = "application/octet-stream"
                putExtra(Intent.EXTRA_STREAM, uri); putExtra(Intent.EXTRA_SUBJECT, f.name)
                clipData = ClipData.newRawUri(f.name, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            app.startActivity(Intent.createChooser(send, "Bagikan preset").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_GRANT_READ_URI_PERMISSION))
        }.onFailure { notice = "Gagal membagikan: ${it.message}" }
    }

    /** cadangan ke Download/HdrMerge (data aplikasi ikut terhapus saat uninstall, file di Download tidak) */
    fun exportPreset(i: Int) {
        viewModelScope.launch {
            val r = withContext(Dispatchers.IO) {
                runCatching { val f = presetFile(i)!!; export(f, f.name, "application/octet-stream") }
            }
            notice = r.fold({ "Preset disimpan: $it" }, { "Gagal menyimpan ke Download: ${it.message}" })
        }
    }

    // ---------------------------------------------------------------- studio: save
    fun saveJpeg() {
        if (saving) return
        saving = true
        Proc.show(app, "jpeg", "Menyimpan JPEG (tuning, denoise, tajam)")
        val lf = logFile()
        viewModelScope.launch {
            val poller = launch { while (isActive) { log = runCatching { lf.readText() }.getOrDefault(log); delay(600) } }
            val result = withContext(pyDispatcher) {
                runCatching {
                    val f = File(app.cacheDir, "final.jpg")
                    val r = Python.getInstance().getModule("pipeline").callAttr("studio_save", json(vals), f.absolutePath).toString()
                    check(r == "OK") { "proses JPEG gagal, lihat log" }
                    saveCount += 1
                    val name = if (saveCount == 1) "HDR_$stamp.jpg" else "HDR_${stamp}_$saveCount.jpg"
                    val path = export(f, name, "image/jpeg"); f.delete(); path
                }
            }
            poller.cancel()
            log = runCatching { lf.readText() }.getOrDefault(log)
            result.onSuccess { saved = saved + it }.onFailure { log += "\nGALAT: ${it.message}" }
            saving = false
            Proc.done(app, "jpeg")
        }
    }

    // ---------------------------------------------------------------- files
    private fun copy(p: Picked, dst: File) {
        app.contentResolver.openInputStream(p.uri)!!.use { i -> dst.outputStream().use { o -> i.copyTo(o) } }
    }

    /** JPEG -> Pictures/HdrMerge (muncul di Galeri); DNG -> Download/HdrMerge. MediaStore, tanpa izin penyimpanan */
    internal fun export(src: File, name: String, mime: String): String {
        val cr = app.contentResolver
        val img = mime.startsWith("image/jpeg")
        val rel = (if (img) Environment.DIRECTORY_PICTURES else Environment.DIRECTORY_DOWNLOADS) + "/HdrMerge"
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, mime)
            put(MediaStore.MediaColumns.RELATIVE_PATH, rel)
        }
        val uri = cr.insert(if (img) MediaStore.Images.Media.EXTERNAL_CONTENT_URI else MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
            ?: error("gagal membuat file $name")
        cr.openOutputStream(uri)!!.use { o -> src.inputStream().use { it.copyTo(o) } }
        return "$rel/$name"
    }
}
