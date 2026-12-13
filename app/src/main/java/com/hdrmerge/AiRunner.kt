package com.hdrmerge

import ai.onnxruntime.OnnxJavaType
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
 * Satu tile NHWC float32 (1 atau 3 kanal, berkas .bin little-endian) masuk, satu tile keluar.
 * Layout NCHW/NHWC, jumlah kanal dan tipe (float32 / uint8 terkuantisasi) dibaca dari model.
 * Bila NNAPI gagal dimuat -> CPU. Bila apa pun gagal, Python memakai pemrosesan deterministik.
 */
object AiRunner {
    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var inName = ""
    private var nchw = false
    private var ch = 3
    private var u8 = false
    private var residual = false
    private var scale255 = false

    private fun describe(s: OrtSession): String = s.inputInfo.entries.joinToString("; ") { (name, node) ->
        val t = node.info as? TensorInfo
        if (t == null) "$name (bukan tensor)" else "$name ${t.type} [${t.shape.joinToString("x")}]"
    }

    @JvmStatic @Synchronized
    fun load(path: String, nnapi: Boolean, residualFlag: Boolean, scale255Flag: Boolean, tileOverride: Int): String {
        close()
        return try {
            val e = OrtEnvironment.getEnvironment(); env = e
            val so = OrtSession.SessionOptions(); so.setIntraOpNumThreads(4)
            var prov = "cpu"
            if (nnapi) prov = try { so.addNnapi(); "nnapi" } catch (t: Throwable) { "cpu (NNAPI gagal: ${t.message})" }
            val s = e.createSession(path, so); session = s
            val all = describe(s)
            fun reject(why: String): String { close(); return "model tidak kompatibel: $why. Input model: $all. Yang didukung: 1 input gambar 4D (NCHW/NHWC), 1 atau 3 kanal, float32 atau uint8, keluaran seukuran input." }
            if (s.inputInfo.size != 1) return reject("punya ${s.inputInfo.size} input")
            val ie = s.inputInfo.entries.first(); inName = ie.key
            val info = ie.value.info as? TensorInfo ?: return reject("input bukan tensor")
            val shape = info.shape
            if (shape.size != 4) return reject("input ${shape.size} dimensi, bukan gambar (model suara / teks?)")
            nchw = shape[1] == 1L || shape[1] == 3L
            val c = if (nchw) shape[1] else shape[3]
            if (c != 1L && c != 3L) return reject("jumlah kanal tidak dikenali")
            ch = c.toInt()
            if (info.type != OnnxJavaType.FLOAT && info.type != OnnxJavaType.UINT8) return reject("tipe ${info.type}")
            u8 = info.type == OnnxJavaType.UINT8
            val sp = if (nchw) listOf(shape[2], shape[3]) else listOf(shape[1], shape[2])
            val fixed = sp.all { it > 0 }
            if (fixed && sp[0] != sp[1]) return reject("tile tidak persegi")
            val tile = if (fixed) sp[0].toInt() else if (tileOverride > 0) tileOverride else 256
            residual = residualFlag; scale255 = scale255Flag
            "OK|layout=${if (nchw) "nchw" else "nhwc"}|ch=$ch|type=${if (u8) "uint8" else "float32"}|tile=$tile|fixed=${if (fixed) 1 else 0}|provider=$prov|in=${shape.joinToString("x")}"
        } catch (t: Throwable) { close(); "${t.javaClass.simpleName}: ${t.message}" }
    }

    @JvmStatic @Synchronized
    fun runFile(inPath: String, outPath: String, h: Int, w: Int): String {
        val s = session ?: return "model belum dimuat"; val e = env ?: return "runtime belum siap"
        return try {
            val hw = h * w; val n = hw * ch
            val raw = File(inPath).readBytes()
            if (raw.size != n * 4) return "ukuran input salah: ${raw.size} != ${n * 4}"
            val src = FloatArray(n); ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(src)
            val mul = if (scale255 || u8) 255f else 1f
            val shape = if (nchw) longArrayOf(1, ch.toLong(), h.toLong(), w.toLong()) else longArrayOf(1, h.toLong(), w.toLong(), ch.toLong())
            // indeks di tensor model untuk piksel i kanal c
            fun at(i: Int, c: Int) = if (nchw) c * hw + i else i * ch + c
            val tensor = if (u8) {
                val bb = ByteBuffer.allocateDirect(n)
                for (i in 0 until hw) for (c in 0 until ch) bb.put(at(i, c), (src[i * ch + c] * 255f + 0.5f).toInt().coerceIn(0, 255).toByte())
                OnnxTensor.createTensor(e, bb, shape, OnnxJavaType.UINT8)
            } else {
                val feed = FloatArray(n)
                for (i in 0 until hw) for (c in 0 until ch) feed[at(i, c)] = src[i * ch + c] * mul
                OnnxTensor.createTensor(e, FloatBuffer.wrap(feed), shape)
            }
            tensor.use { t ->
                s.run(mapOf(inName to t)).use { res ->
                    val ot = res.get(0) as OnnxTensor
                    val os = ot.info.shape
                    val outNchw = os.size == 4 && os[1] == ch.toLong()
                    val o = FloatArray(n)
                    if (ot.info.type == OnnxJavaType.UINT8) {
                        val ob = ot.byteBuffer
                        if (ob.remaining() != n) return "keluaran ${ob.remaining()} != $n (model harus 1x tanpa pembesaran)"
                        for (k in 0 until n) o[k] = (ob.get().toInt() and 255).toFloat()
                    } else {
                        val ob = ot.floatBuffer ?: return "tipe keluaran ${ot.info.type} tidak didukung"
                        if (ob.remaining() != n) return "keluaran ${ob.remaining()} != $n (model harus 1x tanpa pembesaran)"
                        ob.get(o)
                    }
                    val res2 = FloatArray(n)
                    for (i in 0 until hw) for (c in 0 until ch) {
                        val v = o[if (outNchw) c * hw + i else i * ch + c] / mul
                        res2[i * ch + c] = if (residual) src[i * ch + c] - v else v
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
