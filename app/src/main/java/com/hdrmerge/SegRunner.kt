package com.hdrmerge

import android.content.Context
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Segmentasi DeepLabV3+ (TFLite/LiteRT) dipanggil dari areas.py lewat Chaquopy.
 * Masuk: float32 1x520x520x3 (0..1). Keluar: berkas uint8 520x520 berisi kelas VOC 0..20.
 * Keluaran model boleh peta kelas (uint8/int32/int64) atau skor float per kelas.
 */
object SegRunner {
    @Volatile var app: Context? = null
    private var itp: Interpreter? = null

    private fun direct(n: Int) = ByteBuffer.allocateDirect(n).order(ByteOrder.nativeOrder())

    private fun load(): Interpreter {
        itp?.let { return it }
        val ctx = app ?: error("context aplikasi belum diisi")
        val bytes = ctx.assets.open("models/deeplabv3.tflite").use { it.readBytes() }
        val bb = direct(bytes.size); bb.put(bytes); bb.rewind()
        val o = Interpreter.Options(); o.setNumThreads(4)
        return Interpreter(bb, o).also { itp = it }
    }

    @JvmStatic @Synchronized
    fun run(inPath: String, outPath: String): String = try {
        val t = load()
        val it0 = t.getInputTensor(0)
        val shape = it0.shape()
        check(shape.contentEquals(intArrayOf(1, 520, 520, 3)) && it0.dataType() == DataType.FLOAT32) { "input model ${shape.joinToString("x")} ${it0.dataType()}" }
        val raw = File(inPath).readBytes()
        check(raw.size == 520 * 520 * 3 * 4) { "ukuran input ${raw.size}" }
        val inp = direct(raw.size); inp.put(raw); inp.rewind()     // Python menulis little-endian = urutan native arm64
        val ot = t.getOutputTensor(0)
        val out = direct(ot.numBytes())
        t.run(inp, out)
        out.rewind()
        val n = 520 * 520
        val type = ot.dataType()
        val res = ByteArray(n)
        when (type) {
            DataType.UINT8 -> { check(ot.numBytes() == n) { "keluaran uint8 ${ot.numBytes()}" }; out.get(res) }
            DataType.INT32 -> { check(ot.numBytes() == n * 4) { "keluaran int32 ${ot.numBytes()}" }; for (i in 0 until n) res[i] = out.getInt().toByte() }
            DataType.INT64 -> { check(ot.numBytes() == n * 8) { "keluaran int64 ${ot.numBytes()}" }; for (i in 0 until n) res[i] = out.getLong().toInt().toByte() }
            DataType.FLOAT32 -> {
                val c = ot.numBytes() / 4 / n
                check(c == 21 && ot.shape().last() == 21) { "keluaran float ${ot.shape().joinToString("x")}" }
                val f = out.asFloatBuffer()
                for (i in 0 until n) {
                    var best = 0; var bv = f.get(i * c)
                    for (k in 1 until c) { val v = f.get(i * c + k); if (v > bv) { bv = v; best = k } }
                    res[i] = best.toByte()
                }
            }
            else -> error("tipe keluaran $type")
        }
        File(outPath).writeBytes(res)
        "OK|deeplabv3 keluaran $type"
    } catch (e: Throwable) {
        runCatching { itp?.close() }; itp = null
        "GAGAL: ${e.javaClass.simpleName}: ${e.message}"
    }
}
