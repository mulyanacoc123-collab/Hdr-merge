package com.hdrmerge

import android.content.Context
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** DeepLabV3+ MobileNet (float): masuk 1x520x520x3 float 0..1 (berkas), keluar peta kelas uint8 520x520 (berkas). Dipanggil dari areas.py */
object TfliteRunner {
    @JvmStatic @Synchronized
    fun segment(ctx: Context, inPath: String, outPath: String): String = try {
        fun direct(b: ByteArray) = ByteBuffer.allocateDirect(b.size).order(ByteOrder.nativeOrder()).apply { put(b); rewind() }
        val model = direct(ctx.assets.open("models/deeplabv3.tflite").use { it.readBytes() })
        Interpreter(model, Interpreter.Options().apply { setNumThreads(4) }).use { net ->
            val raw = File(inPath).readBytes()
            val need = net.getInputTensor(0).numBytes()
            val outBytes = net.getOutputTensor(0).numBytes()
            val type = net.getOutputTensor(0).dataType().toString()
            if (raw.size != need) "input ${raw.size} != $need byte"
            else if (outBytes != 520 * 520 || type != "UINT8") "keluaran tak terduga: $type $outBytes byte"
            else {
                val out = ByteBuffer.allocateDirect(outBytes).order(ByteOrder.nativeOrder())
                net.run(direct(raw), out)
                out.rewind()
                val bytes = ByteArray(outBytes); out.get(bytes)
                File(outPath).writeBytes(bytes)
                "OK"
            }
        }
    } catch (t: Throwable) { "${t.javaClass.simpleName}: ${t.message}" }
}
