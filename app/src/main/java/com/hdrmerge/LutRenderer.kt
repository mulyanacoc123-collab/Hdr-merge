package com.hdrmerge

import android.graphics.SurfaceTexture
import android.opengl.GLES11Ext
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.EGL14
import android.opengl.EGLExt
import android.view.Surface
import javax.microedition.khronos.egl.EGL10
import javax.microedition.khronos.egl.EGLDisplay
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/**
 * Viewfinder: gambar kamera (SurfaceTexture OES) digambar lewat shader yang menerapkan LUT 3D (hasil preset dari Python).
 * Hanya bagian global preset (warna, kurva, kontras); efek lokal (clarity dkk.) hanya terlihat di hasil akhir.
 */
class LutRenderer(private val onTexture: (SurfaceTexture) -> Unit, private val onError: (String) -> Unit) : GLSurfaceView.Renderer {
    @Volatile var view: GLSurfaceView? = null
    @Volatile var st: SurfaceTexture? = null; private set
    @Volatile var lutOn = true

    private var lut: ByteArray? = null
    private var lutN = 33
    private var lutDirty = false
    private var hasLut = false
    private var oes = 0; private var lutTex = 0; private var prog = 0
    private var aPos = 0; private var aTex = 0; private var uMtx = 0; private var uCam = 0; private var uLut = 0; private var uMix = 0; private var uN = 0
    private val mtx = FloatArray(16)
    private val quad = ByteBuffer.allocateDirect(16 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
        put(floatArrayOf(-1f, -1f, 0f, 0f, 1f, -1f, 1f, 0f, -1f, 1f, 0f, 1f, 1f, 1f, 1f, 1f)); position(0)
    }

    // ---- v43: perekaman video: frame yang sama (sudah ber-LUT) digambar juga ke Surface encoder
    private val encLock = Any()
    private var encTarget: Surface? = null
    private var encFor: Surface? = null
    private var encEgl: android.opengl.EGLSurface? = null
    private var encW = 0; private var encH = 0
    private var viewW = 0; private var viewH = 0

    fun attachEncoder(s: Surface, w: Int, h: Int) {
        synchronized(encLock) { encTarget = s; encW = w; encH = h }
        view?.requestRender()
    }

    /** setelah fungsi ini kembali, tidak ada lagi penggambaran ke encoder (aman untuk menghentikan perekam) */
    fun detachEncoder() {
        synchronized(encLock) { encTarget = null }
        view?.requestRender()
    }

    private fun dropEncoderSurface() {
        encEgl?.let { EGL14.eglDestroySurface(EGL14.eglGetCurrentDisplay(), it) }
        encEgl = null; encFor = null
    }

    private fun drawToEncoder() {
        synchronized(encLock) {
            val target = encTarget
            if (target !== encFor) {
                dropEncoderSurface()
                if (target != null) {
                    val dpy = EGL14.eglGetCurrentDisplay()
                    val id = IntArray(1); EGL14.eglQueryContext(dpy, EGL14.eglGetCurrentContext(), EGL14.EGL_CONFIG_ID, id, 0)
                    val cfg = arrayOfNulls<android.opengl.EGLConfig>(1); val num = IntArray(1)
                    EGL14.eglChooseConfig(dpy, intArrayOf(EGL14.EGL_CONFIG_ID, id[0], EGL14.EGL_NONE), 0, cfg, 0, 1, num, 0)
                    val es = EGL14.eglCreateWindowSurface(dpy, cfg[0], target, intArrayOf(EGL14.EGL_NONE), 0)
                    if (es == null || es == EGL14.EGL_NO_SURFACE) onError("permukaan encoder gagal dibuat: ${EGL14.eglGetError()}") else encEgl = es
                    encFor = target
                }
            }
            val es = encEgl ?: return
            val dpy = EGL14.eglGetCurrentDisplay(); val ctx = EGL14.eglGetCurrentContext()
            val draw = EGL14.eglGetCurrentSurface(EGL14.EGL_DRAW); val read = EGL14.eglGetCurrentSurface(EGL14.EGL_READ)
            if (EGL14.eglMakeCurrent(dpy, es, es, ctx)) {
                GLES30.glViewport(0, 0, encW, encH)
                GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
                EGLExt.eglPresentationTimeANDROID(dpy, es, System.nanoTime())
                EGL14.eglSwapBuffers(dpy, es)
            }
            EGL14.eglMakeCurrent(dpy, draw, read, ctx)
            GLES30.glViewport(0, 0, viewW, viewH)
        }
    }

    /** LUT baru (n^3 x RGB, urutan B paling lambat, R paling cepat); dipakai pada frame berikutnya */
    fun setLut(bytes: ByteArray?, n: Int = 33) {
        synchronized(this) { lut = bytes; lutN = n; lutDirty = bytes != null; if (bytes == null) hasLut = false }
        view?.requestRender()
    }

    override fun onSurfaceCreated(gl: GL10?, c: EGLConfig?) {
        synchronized(encLock) { encEgl = null; encFor = null }               // konteks baru
        prog = program(VS, FS)
        if (prog == 0) return
        aPos = GLES30.glGetAttribLocation(prog, "aPos"); aTex = GLES30.glGetAttribLocation(prog, "aTex")
        uMtx = GLES30.glGetUniformLocation(prog, "uMtx"); uCam = GLES30.glGetUniformLocation(prog, "uCam")
        uLut = GLES30.glGetUniformLocation(prog, "uLut"); uMix = GLES30.glGetUniformLocation(prog, "uMix"); uN = GLES30.glGetUniformLocation(prog, "uN")
        val t = IntArray(2); GLES30.glGenTextures(2, t, 0); oes = t[0]; lutTex = t[1]
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oes)
        for ((k, v) in listOf(GLES30.GL_TEXTURE_MIN_FILTER to GLES30.GL_LINEAR, GLES30.GL_TEXTURE_MAG_FILTER to GLES30.GL_LINEAR,
            GLES30.GL_TEXTURE_WRAP_S to GLES30.GL_CLAMP_TO_EDGE, GLES30.GL_TEXTURE_WRAP_T to GLES30.GL_CLAMP_TO_EDGE))
            GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, k, v)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTex)
        for ((k, v) in listOf(GLES30.GL_TEXTURE_MIN_FILTER to GLES30.GL_LINEAR, GLES30.GL_TEXTURE_MAG_FILTER to GLES30.GL_LINEAR,
            GLES30.GL_TEXTURE_WRAP_S to GLES30.GL_CLAMP_TO_EDGE, GLES30.GL_TEXTURE_WRAP_T to GLES30.GL_CLAMP_TO_EDGE, GLES30.GL_TEXTURE_WRAP_R to GLES30.GL_CLAMP_TO_EDGE))
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, k, v)
        synchronized(this) { lutDirty = lut != null; hasLut = false }          // konteks baru: unggah ulang LUT
        val s = SurfaceTexture(oes)
        s.setOnFrameAvailableListener { view?.requestRender() }
        st = s
        onTexture(s)
    }

    override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) { viewW = w; viewH = h; GLES30.glViewport(0, 0, w, h) }

    override fun onDrawFrame(gl: GL10?) {
        val s = st ?: return
        if (prog == 0) return
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
        try { s.updateTexImage(); s.getTransformMatrix(mtx) } catch (e: Exception) { return }
        var data: ByteArray? = null; var n = 33
        synchronized(this) { if (lutDirty) { data = lut; n = lutN; lutDirty = false } }
        data?.let { d ->
            if (d.size == n * n * n * 3) {
                val bb = ByteBuffer.allocateDirect(d.size).put(d); bb.position(0)
                GLES30.glActiveTexture(GLES30.GL_TEXTURE1); GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTex)
                GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)
                GLES30.glTexImage3D(GLES30.GL_TEXTURE_3D, 0, GLES30.GL_RGB8, n, n, n, 0, GLES30.GL_RGB, GLES30.GL_UNSIGNED_BYTE, bb)
                synchronized(this) { lutN = n; hasLut = true }
            } else onError("LUT ukuran salah: ${d.size} byte")
        }
        GLES30.glUseProgram(prog)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0); GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oes); GLES30.glUniform1i(uCam, 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE1); GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTex); GLES30.glUniform1i(uLut, 1)
        GLES30.glUniform1f(uMix, if (lutOn && hasLut) 1f else 0f); GLES30.glUniform1f(uN, lutN.toFloat())
        GLES30.glUniformMatrix4fv(uMtx, 1, false, mtx, 0)
        quad.position(0); GLES30.glVertexAttribPointer(aPos, 2, GLES30.GL_FLOAT, false, 16, quad); GLES30.glEnableVertexAttribArray(aPos)
        quad.position(2); GLES30.glVertexAttribPointer(aTex, 2, GLES30.GL_FLOAT, false, 16, quad); GLES30.glEnableVertexAttribArray(aTex)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        drawToEncoder()
    }

    private fun program(vs: String, fs: String): Int {
        fun sh(type: Int, src: String): Int {
            val id = GLES30.glCreateShader(type); GLES30.glShaderSource(id, src); GLES30.glCompileShader(id)
            val ok = IntArray(1); GLES30.glGetShaderiv(id, GLES30.GL_COMPILE_STATUS, ok, 0)
            if (ok[0] == 0) { onError("shader gagal: " + GLES30.glGetShaderInfoLog(id)); return 0 }
            return id
        }
        val v = sh(GLES30.GL_VERTEX_SHADER, vs); val f = sh(GLES30.GL_FRAGMENT_SHADER, fs)
        if (v == 0 || f == 0) return 0
        val p = GLES30.glCreateProgram(); GLES30.glAttachShader(p, v); GLES30.glAttachShader(p, f); GLES30.glLinkProgram(p)
        val ok = IntArray(1); GLES30.glGetProgramiv(p, GLES30.GL_LINK_STATUS, ok, 0)
        if (ok[0] == 0) { onError("program gagal: " + GLES30.glGetProgramInfoLog(p)); return 0 }
        return p
    }

    private companion object {
        const val VS = """#version 300 es
in vec2 aPos; in vec2 aTex; uniform mat4 uMtx; out vec2 vTex;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); vTex = (uMtx * vec4(aTex, 0.0, 1.0)).xy; }"""
        const val FS = """#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
uniform samplerExternalOES uCam; uniform mediump sampler3D uLut; uniform float uMix; uniform float uN;
in vec2 vTex; out vec4 o;
void main() {
  vec3 c = texture(uCam, vTex).rgb;
  vec3 g = texture(uLut, c * ((uN - 1.0) / uN) + 0.5 / uN).rgb;
  o = vec4(mix(c, g, uMix), 1.0);
}"""
    }
}

/** konfigurasi EGL yang boleh dipakai encoder video (EGL_RECORDABLE_ANDROID); bila tidak ada, konfigurasi biasa */
object RecordableConfig : GLSurfaceView.EGLConfigChooser {
    override fun chooseConfig(egl: EGL10, display: EGLDisplay): EGLConfig {
        fun pick(recordable: Boolean): EGLConfig? {
            val a = mutableListOf(EGL10.EGL_RED_SIZE, 8, EGL10.EGL_GREEN_SIZE, 8, EGL10.EGL_BLUE_SIZE, 8, EGL10.EGL_RENDERABLE_TYPE, 0x40)
            if (recordable) { a.add(0x3142); a.add(1) }
            a.add(EGL10.EGL_NONE)
            val cfg = arrayOfNulls<EGLConfig>(1); val n = IntArray(1)
            return if (egl.eglChooseConfig(display, a.toIntArray(), cfg, 1, n) && n[0] > 0) cfg[0] else null
        }
        return pick(true) ?: pick(false) ?: error("tidak ada konfigurasi EGL")
    }
}
