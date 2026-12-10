"""entry points called from Kotlin (Chaquopy). Progress lines are appended to a log file that the UI polls."""
import traceback
import hdr_merge, hdr_render

_log_path = None


def _log(msg):
    with open(_log_path, 'a') as f:
        f.write(str(msg) + '\n')


def _setup(log_path):
    global _log_path
    _log_path = log_path
    hdr_merge.LOG = _log
    hdr_render.LOG = _log


def _safe(fn, *a):
    try:
        r = fn(*a)
        return 'OK' if r is None else r
    except Exception:
        _log(traceback.format_exc())
        return 'ERROR'


def merge(frames_dir, out_dng, log_path):
    _setup(log_path)
    return _safe(hdr_merge.merge, frames_dir, out_dng)


def studio_open(dng, log_path):
    _setup(log_path)
    return _safe(hdr_render.open_dng, dng)


def studio_preview(params_json, out_path):
    return _safe(hdr_render.preview, params_json, out_path)


def studio_crop(params_json, fx, fy, out_path):
    return _safe(hdr_render.crop, params_json, float(fx), float(fy), out_path)


def studio_save(params_json, out_jpg):
    return _safe(hdr_render.save, params_json, out_jpg)


def studio_auto_wb():
    return _safe(hdr_render.auto_wb)
