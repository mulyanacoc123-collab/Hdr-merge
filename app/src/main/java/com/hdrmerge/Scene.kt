package com.hdrmerge

import kotlin.math.ln
import kotlin.math.roundToInt

/** perkiraan scene dari eksposur AE + histogram luma viewfinder (tanpa warna: tidak bisa mengenali langit/senja secara pasti) */
data class SceneInfo(val label: String, val ev100: Float, val noisy: Boolean, val hi: Float, val lo: Float)

fun analyzeScene(shot: Shot, hist: IntArray, aperture: Float): SceneInfo {
    val tot = hist.sum().coerceAtLeast(1).toFloat()
    val hi = (250..255).sumOf { hist[it] } / tot
    val lo = (0..24).sumOf { hist[it] } / tot
    val n = if (aperture > 0f) aperture.toDouble() else 2.2
    val t = shot.expNs.coerceAtLeast(1L) / 1e9
    val ev = (ln(n * n / t * 100.0 / shot.iso.coerceAtLeast(1)) / ln(2.0)).toFloat()
    val label = when {
        ev >= 9f && hi > 0.03f && lo > 0.12f -> "Terik + bayangan (kontras tinggi)"
        ev >= 12f -> "Luar ruang terang"
        ev >= 9f -> "Mendung / teduh"
        ev >= 6f -> "Senja / dalam ruang terang"
        ev >= 3f -> "Cahaya redup"
        else -> "Gelap"
    }
    return SceneInfo(label, ev, shot.iso >= 400 || ev < 6f || lo > 0.35f, hi, lo)
}

/**
 * Smart AE: total cahaya (rana x ISO) dari AE dipertahankan, tetapi digeser ke rana lebih panjang + ISO lebih rendah.
 * Scene berpotensi noise: beberapa frame IDENTIK (dirata-rata saat merge) + frame gelap untuk sorotan.
 */
fun planSmart(base: Shot, info: SceneInfo, l: LensInfo, still: Boolean, night: Int = 0, capNs: Long = 66_000_000L): Pair<List<Shot>, String> {
    val noisy = info.noisy || night > 0
    var total = base.expNs.toDouble() * base.iso
    if (noisy && info.hi < 0.01f) total *= 1.41                                  // +0,5 EV bila sorotan masih longgar
    val wanted = if (!noisy) 8_000_000L else if (still) (if (night > 0) 1_000_000_000L else 500_000_000L) else capNs
    val tMax = minOf(wanted, l.expMax).coerceAtLeast(l.expMin).toDouble()
    val t = (total / l.isoMin).coerceIn(l.expMin.toDouble(), tMax)
    val iso = (total / t).roundToInt().coerceIn(l.isoMin, l.isoMax)
    fun shot(ev: Float): Shot {
        val te = (t * Math.pow(2.0, ev.toDouble())).coerceIn(l.expMin.toDouble(), l.expMax.toDouble())
        return Shot(te.toLong(), iso, ev)
    }
    val same = if (night > 0) night else if (!noisy) 1 else if (info.ev100 < 3f) 8 else if (info.ev100 < 6f) 6 else 4
    val evs = MutableList(same) { 0f }
    evs.add(-2f)
    if (info.hi > 0.03f) evs.add(-4f)
    if (!noisy) evs.add(2f)
    val shots = evs.map { shot(it) }
    return shots to "Smart AE: ${info.label} (EV100 ${"%.1f".format(info.ev100)}, noise ${if (noisy) "TINGGI" else "rendah"}) | AE ISO ${base.iso} ${expStr(base.expNs)} -> ISO $iso ${expStr(t.toLong())} | ${shots.size} frame, $same di pusat"
}
