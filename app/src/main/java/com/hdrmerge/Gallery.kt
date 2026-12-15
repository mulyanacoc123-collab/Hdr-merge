package com.hdrmerge

import android.content.ContentUris
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.provider.MediaStore
import android.util.Size
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Image
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** foto di Pictures/HdrMerge. Tanpa izin penyimpanan: hanya berkas buatan instalasi aplikasi ini yang terlihat */
private fun listShots(c: Context): List<Uri> = runCatching {
    val base = MediaStore.Images.Media.EXTERNAL_CONTENT_URI
    val out = mutableListOf<Uri>()
    c.contentResolver.query(base, arrayOf(MediaStore.MediaColumns._ID), "${MediaStore.MediaColumns.RELATIVE_PATH} LIKE ?",
        arrayOf("Pictures/HdrMerge%"), "${MediaStore.MediaColumns.DATE_ADDED} DESC")?.use { q ->
        while (q.moveToNext()) out.add(ContentUris.withAppendedId(base, q.getLong(0)))
    }
    out.toList()
}.getOrDefault(emptyList())

/** hanya thumbnail / versi terbatas yang dimuat ke memori, bukan berkas penuh */
@Composable
private fun Thumb(uri: Uri, px: Int, modifier: Modifier, scale: ContentScale) {
    val c = LocalContext.current
    val bmp by produceState<Bitmap?>(null, uri, px) {
        value = withContext(Dispatchers.IO) { runCatching { c.contentResolver.loadThumbnail(uri, Size(px, px), null) }.getOrNull() }
    }
    bmp?.let { Image(it.asImageBitmap(), null, modifier, contentScale = scale) } ?: Box(modifier)
}

@Composable
fun GalleryScreen(vm: MainVm) {
    val c = LocalContext.current
    var open by remember { mutableStateOf<Uri?>(null) }
    val shots by produceState(emptyList<Uri>(), vm.cam.queue, vm.saved.size) { value = withContext(Dispatchers.IO) { listShots(c) } }
    BackHandler { if (open != null) open = null else vm.galleryOn = false }
    Column(Modifier.fillMaxSize().padding(8.dp)) {
        Row {
            TextButton({ if (open != null) open = null else vm.galleryOn = false }) { Text("← Kembali") }
            Text("${shots.size} foto" + if (vm.cam.queue > 0) " · ${vm.cam.queue} diproses" else "", Modifier.padding(12.dp))
            open?.let { u ->
                TextButton({
                    runCatching { c.startActivity(Intent(Intent.ACTION_VIEW).setDataAndType(u, "image/jpeg").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)) }
                }) { Text("Buka") }
            }
        }
        val o = open
        if (o != null) Thumb(o, 2048, Modifier.fillMaxSize(), ContentScale.Fit)
        else LazyVerticalGrid(GridCells.Fixed(3), horizontalArrangement = Arrangement.spacedBy(3.dp), verticalArrangement = Arrangement.spacedBy(3.dp)) {
            items(shots) { u -> Thumb(u, 320, Modifier.fillMaxWidth().aspectRatio(1f).clickable { open = u }, ContentScale.Crop) }
        }
    }
}
