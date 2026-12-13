package com.hdrmerge

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * ONNX Runtime di perangkat (100% offline), dipanggil dari Python (ai_tiles.JavaRunner lewat Chaquopy).
 * Satu tile NHWC float32 (berkas .bin little-endian) masuk, satu tile keluar. Layout NCHW/NHWC model dikenali dari bentuk input.
 * Bila NNAPI gagal dimuat -> CPU. Bila apa pun gagal, Python memakai pemrosesan deterministik.
 */
object AiRunner {
    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var inName = ""
    private var nchw = false
    private var residual = false
    private var scale255 = false

    @JvmStatic @Synchronized
    fun load(path: String, nnapi: Boolean, residualFlag: Boolean, scale255Flag: Boolean, tileOverride: Int): String {
        close()
        return try {
            val e = OrtEnvironment.getEnvironment(); env = e
            val so = OrtSession.SessionOptions(); so.setIntraOpNumThreads(4)
            var prov = "cpu"
            if (nnapi) prov = try { so.addNnapi(); "nnapi" } catch (t: Throwable) { "cpu (NNAPI gagal: ${t.message})" }
            val s = e.createSession(path, so); session = s
            val ie = s.inputInfo.entries.first(); inName = ie.key
            val shape = (ie.value.info as TensorInfo).shape
            if (shape.size != 4) error("input harus 4 dimensi, bentuk: ${shape.joinToString("x")}")
            nchw = shape[1] == 3L
            val sp = if (nchw) listOf(shape[2], shape[3]) else listOf(shape[1], shape[2])
            val fixed = sp.all { it > 0 }
            val tile = if (fixed) sp[0].toInt() else if (tileOverride > 0) tileOverride else 256
            residual = residualFlag; scale255 = scale255Flag
            "OK|layout=${if (nchw) "nchw" else "nhwc"}|tile=$tile|fixed=${if (fixed) 1 else 0}|provider=$prov|in=${shape.joinToString("x")}"
        } catch (t: Throwable) { close(); "GAGAL: ${t.javaClass.simpleName}: ${t.message}" }
    }

    @JvmStatic @Synchronized
    fun runFile(inPath: String, outPath: String, h: Int, w: Int): String {
        val s = session ?: return "model belum dimuat"; val e = env ?: return "runtime belum siap"
        return try {
            val n = h * w * 3; val hw = h * w
            val raw = File(inPath).readBytes()
            if (raw.size != n * 4) return "ukuran input salah: ${raw.size} != ${n * 4}"
            val src = FloatArray(n); ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(src)
            val mul = if (scale255) 255f else 1f
            val feed: FloatArray = if (nchw) FloatArray(n).also { f -> for (i in 0 until hw) { f[i] = src[i * 3] * mul; f[hw + i] = src[i * 3 + 1] * mul; f[2 * hw + i] = src[i * 3 + 2] * mul } }
                                   else if (mul != 1f) FloatArray(n) { src[it] * mul } else src
            val shape = if (nchw) longArrayOf(1, 3, h.toLong(), w.toLong()) else longArrayOf(1, h.toLong(), w.toLong(), 3)
            OnnxTensor.createTensor(e, FloatBuffer.wrap(feed), shape).use { t ->
                s.run(mapOf(inName to t)).use { res ->
                    val ot = res.get(0) as OnnxTensor
                    val ob = ot.floatBuffer
                    if (ob.remaining() != n) return "keluaran ${ob.remaining()} != $n (model harus 1x tanpa pembesaran, 3 kanal)"
                    val o = FloatArray(n); ob.get(o)
                    val os = ot.info.shape; val outNchw = os.size == 4 && os[1] == 3L
                    val res2 = FloatArray(n)
                    for (i in 0 until hw) for (c in 0 until 3) {
                        val v = (if (outNchw) o[c * hw + i] else o[i * 3 + c]) / mul
                        res2[i * 3 + c] = if (residual) src[i * 3 + c] - v else v
                    }
                    val bb = ByteBuffer.allocate(n * 4).order(ByteOrder.LITTLE_ENDIAN); bb.asFloatBuffer().put(res2)
                    File(outPath).writeBytes(bb.array())
                }
            }
            "OK"
        } catch (t: Throwable) { "GAGAL: ${t.javaClass.simpleName}: ${t.message}" }
    }

    @JvmStatic @Synchronized
    fun close() { runCatching { session?.close() }; session = null }
}
