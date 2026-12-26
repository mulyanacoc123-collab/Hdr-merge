package com.hdrmerge

import android.content.ContentValues
import android.content.Context
import android.media.MediaRecorder
import android.net.Uri
import android.os.Environment
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import android.view.Surface
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class VideoTarget(val surface: Surface, val w: Int, val h: Int)

/** v43: MediaRecorder dengan sumber Surface (digambar LutRenderer) -> Movies/HdrMerge. H.264 30 fps + AAC bila izin mikrofon ada. */
class VideoRecorder(private val ctx: Context, private val log: (String) -> Unit) {
    private var rec: MediaRecorder? = null
    private var pfd: ParcelFileDescriptor? = null
    private var uri: Uri? = null
    private var name = ""

    /** coba ukuran pratinjau penuh dulu, lalu 1080x1440 bila encoder menolak */
    fun start(w: Int, h: Int, rotation: Int, audio: Boolean): VideoTarget? {
        val sizes = listOf(w to h, 1080 to 1440).distinct()
        for ((vw, vh) in sizes) {
            try {
                return openRecorder(vw, vh, rotation, audio)
            } catch (e: Exception) {
                log("video ${vw}x$vh gagal: ${e.message}")
                discard()
            }
        }
        return null
    }

    @Suppress("DEPRECATION")
    private fun openRecorder(w: Int, h: Int, rotation: Int, audio: Boolean): VideoTarget {
        name = "VID_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".mp4"
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, "video/mp4")
            put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/HdrMerge")
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        val u = ctx.contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values) ?: error("gagal membuat berkas video")
        uri = u
        val fd = ctx.contentResolver.openFileDescriptor(u, "rw") ?: error("gagal membuka berkas video")
        pfd = fd
        val r = MediaRecorder()
        rec = r
        if (audio) r.setAudioSource(MediaRecorder.AudioSource.CAMCORDER)
        r.setVideoSource(MediaRecorder.VideoSource.SURFACE)
        r.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
        r.setOutputFile(fd.fileDescriptor)
        r.setVideoEncodingBitRate(if (w * h > 2_000_000) 18_000_000 else 12_000_000)
        r.setVideoFrameRate(30)
        r.setVideoSize(w, h)
        r.setVideoEncoder(MediaRecorder.VideoEncoder.H264)
        if (audio) {
            r.setAudioEncoder(MediaRecorder.AudioEncoder.AAC)
            r.setAudioEncodingBitRate(128_000)
            r.setAudioSamplingRate(48_000)
        }
        r.setOrientationHint(rotation)
        r.prepare()
        val surface = r.surface
        r.start()
        log("video mulai: $name ${w}x$h, putar $rotation, suara ${if (audio) "ya" else "tidak"}")
        return VideoTarget(surface, w, h)
    }

    /** kembalikan lokasi berkas, atau null bila rekaman tidak sah (mis. dihentikan sebelum ada frame) */
    fun stop(): String? {
        val r = rec ?: return null
        val ok = runCatching { r.stop() }.onFailure { log("video gagal ditutup: ${it.message}") }.isSuccess
        val u = uri
        runCatching { r.release() }
        runCatching { pfd?.close() }
        rec = null; pfd = null; uri = null
        if (u == null) return null
        if (!ok) { runCatching { ctx.contentResolver.delete(u, null, null) }; return null }
        runCatching { ctx.contentResolver.update(u, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null) }
        return "Movies/HdrMerge/$name"
    }

    private fun discard() {
        runCatching { rec?.release() }
        runCatching { pfd?.close() }
        uri?.let { u -> runCatching { ctx.contentResolver.delete(u, null, null) } }
        rec = null; pfd = null; uri = null
    }
}
