"""entry points called from Kotlin (Chaquopy). Progress lines are appended to a log file that the UI polls."""
import traceback, os, glob, shutil, tempfile
import hdr_merge, hdr_render, hdr_merge_linear, camera_raw, ai_tiles, areas

areas.install(hdr_render)   # v28: menggantikan semantic.install (v27)

_log_path = None


def _log(msg):
    with open(_log_path, 'a') as f:
        f.write(str(msg) + '\n')


def _setup(log_path):
    global _log_path
    _log_path = log_path
    os.makedirs(tempfile.gettempdir(), exist_ok=True)   # v29: 'Bersihkan data sementara' ikut menghapus cache/chaquopy/tmp
    hdr_merge.LOG = _log
    hdr_render.LOG = _log
    hdr_merge_linear.LOG = _log
    camera_raw.LOG = _log
    ai_tiles.LOG = _log
    areas.LOG = _log


def _clean_mm():
    """v29: sisa frame sementara merge yang gagal (ratusan MB) langsung dibuang"""
    for d in glob.glob(os.path.join(tempfile.gettempdir(), 'mm_*')):
        shutil.rmtree(d, ignore_errors=True)


def _space(frames):
    """v29: perkiraan kasar untuk 3200x2400: ~95 MB per frame + 150 MB"""
    free = shutil.disk_usage(tempfile.gettempdir()).free // 1000000; need = 95 * frames + 150
    _log('ruang kosong %d MB, perkiraan kebutuhan merge %d frame: %d MB%s' % (free, frames, need, '' if free >= need else '  <-- KURANG: kosongkan penyimpanan HP'))


def _safe(fn, *a):
    try:
        r = fn(*a)
        return 'OK' if r is None else r
    except Exception:
        _log(traceback.format_exc())
        return 'ERROR'


def merge(frames_dir, out_dng, log_path):
    _setup(log_path)
    _space(len(glob.glob(os.path.join(frames_dir, '**', '*.dng'), recursive=True)))
    try: return _safe(hdr_merge.merge, frames_dir, out_dng)
    finally: _clean_mm()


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


def studio_auto_wb():
    return _safe(hdr_render.auto_wb)


def cam_process(burst_dir, out_dng, out_jpg, params_json, scale, log_path, ai_cfg=''):
    """kamera: frame RAW mentah -> DNG -> merge -> JPEG dengan preset"""
    _setup(log_path)
    _space(len(glob.glob(os.path.join(burst_dir, '*.raw'))))
    try: return _safe(camera_raw.process, burst_dir, out_dng, out_jpg, params_json, float(scale), ai_cfg)
    finally: _clean_mm()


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
