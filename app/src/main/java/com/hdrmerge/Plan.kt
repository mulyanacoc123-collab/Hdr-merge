package com.hdrmerge

import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** v39: jumlah frame menurut terang adegan (seperti gcam: adegan terang = sedikit frame, jadi cepat) */
fun frameCountFor(ev100: Float): Int = when {
    ev100 >= 12f -> 3
    ev100 >= 9f -> 5
    ev100 >= 6f -> 7
    else -> 9
}

/** FOTO: 3 / 5 / 7 / 9 frame. shadow = lebih banyak frame terang (+2 EV) untuk bayangan, sorotan dilindungi frame -2 EV */
fun planAdaptive(base: Shot, info: SceneInfo, l: LensInfo, maxNs: Long, shadow: Boolean): Pair<List<Shot>, String> {
    val n = frameCountFor(info.ev100)
    val evs: List<Float> = if (shadow) {
        val low = max(1, (n * 0.22f).roundToInt())
        List(low) { -2f } + List(low) { 0f } + List(n - 2 * low) { 2f }
    } else {
        val k = max(1, n / 3)
        List(k) { -1.5f } + List(n - 2 * k) { 0f } + List(k) { 1.5f }
    }
    val shots = evs.map { shotFor(base, it, l, maxNs) }
    val txt = "bracket otomatis $n frame (EV100 %.1f) | pusat %s ISO %d: ".format(info.ev100, expStr(base.expNs), base.iso) +
        shots.distinct().joinToString { "%+.1f EV = ISO %d %s".format(it.ev, it.iso, expStr(it.expNs)) }
    return shots to txt
}

/** rana terpanjang per frame yang masih aman dari goyangan (giroskop): kabur <= ~4 px pada 16 MP. rms = rad/s */
fun nightLimitNs(rms: Float, tripod: Boolean, l: LensInfo): Long {
    val focalPx = 1455.0                                       // ultrawide: 4656 px lebar, medan pandang ~116 derajat
    val ms = if (tripod) 2000.0
    else (4.0 / (max(rms.toDouble(), 0.002) * focalPx) * 1000.0).coerceIn(33.0, if (rms < 0.012f) 1000.0 else 250.0)
    return min((ms * 1e6).toLong(), l.expMax)
}

/**
 * MALAM: rana PANJANG per frame (bukan menaikkan ISO / kecerahan RAW): cahaya yang ditangkap bertambah, ISO turun, noise turun.
 * Frame panjang berjumlah banyak (dirata-rata saat merge) + 2 frame pendek (-3 EV) untuk lampu / sorotan.
 * Batas rana = goyangan HP (giroskop). HP disandarkan / tripod -> rana jauh lebih panjang.
 */
fun planNight(base: Shot, info: SceneInfo, l: LensInfo, rms: Float, tripod: Boolean, maxTotal: Int): Pair<List<Shot>, String> {
    // rana tidak pernah lebih pendek dari pilihan AE (<= 125 ms): malam handheld tetap menangkap cahaya sebanyak AE per frame, goyangan ditangani penyelarasan + bobot ketajaman
    val t = max(max(nightLimitNs(rms, tripod, l), min(base.expNs, 125_000_000L)), l.expMin)
    val light = base.expNs.toDouble() * base.iso                         // cahaya satu frame AE (rana x ISO)
    val boost = if (t >= 2 * base.expNs) 4.0 else 2.0                    // target +2 EV bila rana boleh jauh lebih panjang dari AE, selain itu +1 EV
    val iso = (light * boost / t).roundToInt().coerceIn(l.isoMin, l.isoMax)
    val nLong = min((4_000_000_000L / t).toInt().coerceIn(6, 12), max(maxTotal - 2, 6))
    val shortT = max(t / 8, l.expMin)
    val shots = List(nLong) { Shot(t, iso, 0f) } + List(2) { Shot(shortT, iso, -3f) }
    val got = t.toDouble() * iso / light
    val txt = "MALAM: AE ${expStr(base.expNs)} ISO ${base.iso} -> $nLong frame ${expStr(t)} ISO $iso + 2 frame ${expStr(shortT)} | " +
        "cahaya per frame %.1fx AE, rms goyang %.3f rad/s%s".format(got, rms, if (t < 2 * base.expNs) " | HP goyang membatasi rana: sandarkan HP agar lebih terang" else "")
    return shots to txt
}
