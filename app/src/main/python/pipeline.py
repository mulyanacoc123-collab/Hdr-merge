"""entry points called from Kotlin (Chaquopy). Progress lines are appended to a log file that the UI polls."""
import traceback, os, glob, shutil, tempfile
import hdr_merge, hdr_render, hdr_merge_linear, camera_raw, ai_tiles, areas, detail, fixes, mergefix, gpu
import gc, camera_yuv

fixes.install(hdr_render)           # v32: denoise tanpa posterisasi
mergefix.install(hdr_merge, hdr_merge_linear)    # v32: denoise sebelum dipotong 16-bit
detail.install(hdr_render)          # harus sebelum areas (overlay area paling akhir)
areas.install(hdr_render)

_log_path = None


def _log(msg):
    with open(_log_path, 'a') as f:
        f.write(str(msg) + '\n')


def _setup(log_path):
    global _log_path
    _log_path = log_path
    hdr_merge.LOG = _log
    hdr_render.LOG = _log
    hdr_merge_linear.LOG = _log
    camera_raw.LOG = _log
    camera_yuv.LOG = _log
    ai_tiles.LOG = _log
    gpu.setup(_log)


def _safe(fn, *a):
    try:
        r = fn(*a)
        return 'OK' if r is None else r
    except Exception:
        _log(traceback.format_exc())
        return 'ERROR'


def _tmp_ready():
    """v29: folder sementara Chaquopy bisa hilang; buat ulang dan catat ruang kosong"""
    d = tempfile.gettempdir()
    try:
        os.makedirs(d, exist_ok=True)
        _log('ruang kosong: %.0f MB' % (shutil.disk_usage(d).free / 1e6))
    except Exception as e:
        _log('folder sementara bermasalah: %r' % (e,))


def _tmp_clean():
    for d in glob.glob(os.path.join(tempfile.gettempdir(), 'mm_*')):
        shutil.rmtree(d, ignore_errors=True)


def merge(frames_dir, out_dng, log_path):
    _setup(log_path)
    _tmp_ready()
    try:
        return _safe(hdr_merge.merge, frames_dir, out_dng)
    finally:
        _tmp_clean()


def studio_open(dng, log_path, scale=1.0, ai_cfg=''):
    _setup(log_path)
    ai_tiles.configure(ai_cfg)
    return _safe(hdr_render.open_dng, dng, float(scale))


def studio_preview(params_json, out_path):
    return _safe(hdr_render.preview, params_json, out_path)


def studio_crop(params_json, fx, fy, out_path):
    return _safe(hdr_render.crop, params_json, float(fx), float(fy), out_path)


def studio_save(params_json, out_jpg):
    return _safe(hdr_render.save, params_json, out_jpg)


def studio_debug(params_json, out_jpg, out_txt):
    """overlay area + perbandingan sebagai berkas terpisah"""
    return _safe(areas.debug, params_json, out_jpg, out_txt)


def semantic_status():
    return areas.STATUS


def studio_auto_wb():
    return _safe(hdr_render.auto_wb)


def cam_process(burst_dir, out_dng, out_jpg, params_json, scale, log_path, ai_cfg=''):
    """kamera: frame RAW mentah -> DNG -> merge -> JPEG dengan preset"""
    _setup(log_path)
    _tmp_ready()
    try:
        if camera_yuv.metas(burst_dir):                              # v42: kamera tanpa RAW (YUV)
            ai_tiles.configure(ai_cfg)
            return _safe(camera_yuv.process, burst_dir, out_dng, out_jpg, params_json, float(scale))
        return _safe(camera_raw.process, burst_dir, out_dng, out_jpg, params_json, float(scale), ai_cfg)
    finally:
        hdr_render.close(); _tmp_clean(); gc.collect()


def cam_diag(diag_dir, small_zip, full_zip, log_path):
    _setup(log_path)
    return _safe(camera_raw.diag, diag_dir, small_zip, full_zip)


def make_lut(params_json, out_path):
    """dipanggil dari thread lain (bukan antrean proses): fungsi murni, tidak menyentuh sesi Studio"""
    try:
        hdr_render.make_lut(params_json, out_path); return 'OK'
    except Exception:
        return 'ERROR ' + traceback.format_exc()[-300:]


def ai_inspect(path):
    return ai_tiles.inspect(path)


def ai_selftest(cfg_path, log_path):
    """muat model dari konfigurasi lalu jalankan satu tile uji; hasil 'OK|tile=..|ms=..|...' atau pesan galat"""
    import time, numpy as np
    _setup(log_path)
    ai_tiles.STATE.update(runner=None, err='', cfg_path='', cfg=None); ai_tiles.configure(cfg_path)
    r = ai_tiles.ensure()
    if r is None: return 'GAGAL: ' + ai_tiles.STATE['err']
    try:
        T = r.tile; t = np.tile(np.linspace(0.05, 0.9, T, dtype=np.float32)[None, :, None], (T, 1, 3)); t = np.clip(t + 0.03 * np.random.default_rng(0).standard_normal(t.shape).astype(np.float32), 0, 1)
        t0 = time.time(); y = r.run(t); ms = (time.time() - t0) * 1000
        t0 = time.time(); y = r.run(t); ms2 = (time.time() - t0) * 1000
        return 'OK|model=%s|tile=%d|overlap=%d|uji %.0f ms (kedua %.0f ms)|selisih rata-rata %.4f|%s' % (r.name, T, r.overlap, ms, ms2, float(np.abs(y - t).mean()), getattr(r, 'info', ''))
    except Exception as e:
        return 'GAGAL: ' + str(e)[:200]
