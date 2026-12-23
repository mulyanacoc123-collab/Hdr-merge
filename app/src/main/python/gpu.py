"""gpu.py v40: percepatan perangkat keras yang JUJUR.
1) paralel CPU: jumlah pekerja (thread) untuk render potongan dan penyelarasan frame (numpy / OpenCV melepas GIL).
2) GPU lewat OpenCL (cv2.UMat), HANYA bila build OpenCV memilikinya; tiap operasi diukur dulu (CPU vs GPU termasuk salin data) dan hanya dipakai bila
   minimal 1,3x lebih cepat. Bila OpenCL tidak ada, tidak ada yang berubah. Hasil ukur ditulis ke log agar kelihatan apa yang sebenarnya terjadi."""
import os, json, time, threading
import numpy as np, cv2

STATE = dict(checked=False, gpu=False, device='', ops={}, note='', workers=1)
_orig = {}
_lock = threading.Lock()
MIN_PIXELS = 1_000_000


def _cfg():
    try:
        with open(os.path.join(os.environ.get('HOME', '.'), 'sem.json')) as f: return json.load(f)
    except Exception:
        return {}


def _scaling():
    """kalibrasi: berapa kali lebih cepat 2 thread dibanding 1 pada kerja numpy elementwise (seperti render). ~0,5 detik"""
    from concurrent.futures import ThreadPoolExecutor
    def job():
        x = np.random.default_rng(1).random((1400, 1400), dtype=np.float32)
        for _ in range(4): x = np.sqrt(x * x + 0.3) * 0.9 + np.log1p(x) * 0.1
        return float(x[0, 0])
    job(); t = time.time(); job(); job(); ts = time.time() - t
    with ThreadPoolExecutor(max_workers=2) as ex:
        t = time.time(); list(ex.map(lambda _: job(), range(2))); tp = time.time() - t
    return ts / max(tp, 1e-6)


def _bench(op, cpu, gpu, n=2):
    cpu(); t = time.time()
    for _ in range(n): cpu()
    tc = (time.time() - t) / n
    try:
        gpu(); t = time.time()
        for _ in range(n): gpu()
        tg = (time.time() - t) / n
    except Exception:
        return tc, 1e9
    return tc, tg


def _wrap(name):
    f = _orig[name]

    def g(src, *a, **k):
        if (STATE['ops'].get(name) and isinstance(src, np.ndarray) and src.size >= MIN_PIXELS and src.dtype in (np.float32, np.uint8)
                and len(a) <= 3 and 'dst' not in k):
            try:
                with _lock:                                                  # GPU dipakai satu pekerja pada satu saat
                    return f(cv2.UMat(src), *a, **k).get()
            except Exception:
                STATE['ops'][name] = False                                   # gagal sekali -> kembali ke CPU untuk selanjutnya
        return f(src, *a, **k)
    return g


def setup(log=print, force=False):
    """dipanggil sekali per proses; aman dipanggil berulang"""
    if STATE['checked'] and not force: return STATE
    STATE['checked'] = True
    cfg = _cfg(); cores = os.cpu_count() or 1
    want = int(cfg.get('threads', 0))
    STATE['workers'] = max(1, min(want if want > 0 else (2 if cores >= 4 else 1), 4)); sc = None
    if want <= 0 and STATE['workers'] > 1:                                           # otomatis: pekerja ganda hanya bila terbukti lebih cepat di perangkat ini
        try: sc = _scaling()
        except Exception: sc = 1.0
        if sc < 1.25: STATE['workers'] = 1
    try:
        with open('/proc/meminfo') as f: ram = int(f.readline().split()[1]) / 1e6
    except Exception:
        ram = 8.0
    if want <= 0 and ram < 5.0: STATE['workers'] = 1                                 # v42: HP 4 GB (mis. XZ2): satu potongan pada satu waktu
    use_gpu = bool(cfg.get('gpu', True))
    try:
        have = bool(cv2.ocl.haveOpenCL())
    except Exception:
        have = False
    if not use_gpu: STATE['note'] = 'GPU dimatikan di pengaturan'
    elif not have and not force: STATE['note'] = 'OpenCL tidak tersedia di build OpenCV ini: semua operasi di CPU'
    else:
        try:
            cv2.ocl.setUseOpenCL(True)
            try:
                d = cv2.ocl.Device.getDefault(); STATE['device'] = '%s %s' % (d.vendorName(), d.name())
            except Exception: STATE['device'] = '(tidak diketahui)'
            a = np.random.default_rng(0).random((1536, 1536, 3), dtype=np.float32)
            tests = dict(
                GaussianBlur=(lambda: cv2.GaussianBlur(a, (0, 0), 3.0), lambda: cv2.GaussianBlur(cv2.UMat(a), (0, 0), 3.0).get()),
                boxFilter=(lambda: cv2.boxFilter(a, -1, (15, 15)), lambda: cv2.boxFilter(cv2.UMat(a), -1, (15, 15)).get()),
                resize=(lambda: cv2.resize(a, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), lambda: cv2.resize(cv2.UMat(a), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).get()))
            msg = []
            for name, (c, g) in tests.items():
                tc, tg = _bench(name, c, g)
                ok = tg * 1.3 < tc; STATE['ops'][name] = ok
                msg.append('%s CPU %.0f ms / GPU %.0f ms -> %s' % (name, 1000 * tc, 1000 * min(tg, 99), 'GPU' if ok else 'CPU'))
                if ok and name not in _orig: _orig[name] = getattr(cv2, name); setattr(cv2, name, _wrap(name))
            STATE['gpu'] = any(STATE['ops'].values()); STATE['note'] = '; '.join(msg)
        except Exception as e:
            STATE['note'] = 'OpenCL gagal diperiksa (%s): CPU' % str(e)[:100]
    log('percepatan: %d pekerja paralel (%d core%s) | GPU OpenCL: %s%s | %s' % (STATE['workers'], cores, '' if sc is None else ', skala 2 thread = %.2fx' % sc, 'AKTIF' if STATE['gpu'] else 'tidak dipakai',
        (' [%s]' % STATE['device']) if STATE['device'] else '', STATE['note']))
    return STATE


def workers():
    return STATE['workers']
