package com.hdrmerge

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.size
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.pow
import kotlin.math.sin

/** Lab (L, kroma, hue derajat) -> warna sRGB. Konvensi sama dengan Python: hue = atan2(b*, a*), jadi warna roda = arah geser sebenarnya */
fun labColor(l: Float, c: Float, hDeg: Float): Color {
    val th = Math.toRadians(hDeg.toDouble())
    val a = c * cos(th); val b = c * sin(th)
    val fy = (l + 16.0) / 116.0; val fx = fy + a / 500.0; val fz = fy - b / 200.0
    fun finv(t: Double) = if (t > 6.0 / 29.0) t * t * t else 3.0 * (6.0 / 29.0) * (6.0 / 29.0) * (t - 4.0 / 29.0)
    val x = 0.95047 * finv(fx); val y = finv(fy); val z = 1.08883 * finv(fz)
    val r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    val g = -0.969266 * x + 1.8760108 * y + 0.041556 * z
    val bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    fun enc(v: Double): Float { val k = v.coerceIn(0.0, 1.0); return (if (k <= 0.0031308) 12.92 * k else 1.055 * k.pow(1 / 2.4) - 0.055).toFloat() }
    return Color(enc(r), enc(g), enc(bl))
}

/**
 * Roda warna: titik = (hue, jumlah). Pusat = netral, tepi = geseran kuat. Geser / ketuk = atur; ketuk dua kali = reset.
 * hue 0..360 (derajat Lab, searah jarum jam dari kanan), amount 0..1.
 */
@Composable
fun ColorWheel(hue: Float, amount: Float, selected: Boolean, onChange: (Float, Float) -> Unit, onReset: () -> Unit, onTouch: () -> Unit, diameter: Dp = 104.dp) {
    val stops = remember { (0..36).map { labColor(68f, 50f, it * 10f) } }
    fun pick(p: Offset, w: Int) {
        val rad = w / 2f; val dx = p.x - rad; val dy = p.y - rad
        val amt = (hypot(dx, dy) / (rad * 0.92f)).coerceIn(0f, 1f)
        val h = ((Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat() + 360f) % 360f)
        onChange(h, if (amt < 0.04f) 0f else amt)
    }
    Canvas(
        Modifier.size(diameter)
            .pointerInput(Unit) { detectTapGestures(onDoubleTap = { onReset() }, onTap = { p -> onTouch(); pick(p, size.width) }) }
            .pointerInput(Unit) { detectDragGestures(onDragStart = { p -> onTouch(); pick(p, size.width) }, onDrag = { ch, _ -> ch.consume(); pick(ch.position, size.width) }) }
    ) {
        val center = Offset(size.width / 2f, size.height / 2f)
        val radius = size.minDimension / 2f * 0.92f
        drawCircle(Brush.sweepGradient(stops, center), radius, center)
        drawCircle(Brush.radialGradient(listOf(Color.White, Color.Transparent), center, radius), radius, center)
        drawCircle(Color.White.copy(alpha = if (selected) 0.95f else 0.45f), radius, center, style = Stroke(if (selected) 3.dp.toPx() else 1.dp.toPx()))
        val th = Math.toRadians(hue.toDouble())
        val pos = Offset(center.x + (cos(th) * amount * radius).toFloat(), center.y + (sin(th) * amount * radius).toFloat())
        drawCircle(Color.White, 7.dp.toPx(), pos)
        drawCircle(Color.Black, 7.dp.toPx(), pos, style = Stroke(2.dp.toPx()))
    }
}
