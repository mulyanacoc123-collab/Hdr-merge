"""AI restorasi (denoise / sharpen, NON-generatif) offline di perangkat, berbasis tile.

Kontrak model (ONNX, ukuran tile T x T, 3 kanal):
  masuk : tile sRGB-encoded 0..1 (atau 0..255 bila 'scale255'), keluar: ukuran sama (gambar hasil, atau residu derau bila 'residual').
Mesin ini: memotong gambar jadi tile dengan overlap, menjalankan model per tile, menggabungkan dengan jendela raised-cosine
(jumlah bobot dinormalisasi persis -> tanpa sambungan), memproses per pita baris sehingga memori hanya x + keluaran.
Bila model/runtime gagal: kembalikan gambar asli (pipeline deterministik OpenCV/NumPy tetap berjalan)."""
import numpy as np, os, json, time

LOG = print


def P(*a):
    LOG(' '.join(str(x) for x in a))


STATE = {'runner': None, 'err': '', 'cfg_path': '', 'cfg': None, 'last': ''}


def enc(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-8), 1 / 2.4) - 0.055).astype(np.float32)


def dec(e):
    e = np.clip(e, 0, None)
    return np.where(e <= 0.04045, e / 12.92, np.power((e + 0.055) / 1.055, 2.4)).astype(np.float32)


def window1d(n, ov, up=True, down=True):
    """raised-cosine naik di ov sampel pertama (bila up) dan turun di ov terakhir (bila down); pasangan naik/turun saling melengkapi (jumlah = 1).
    Tile di tepi gambar tidak diberi ramp ke arah tepi, sehingga bobot di piksel tepi tidak nyaris nol."""
    w = np.ones(n, np.float32); ov = min(ov, n // 2)
    if ov > 0:
        r = (0.5 - 0.5 * np.cos(np.pi * (np.arange(ov) + 0.5) / ov)).astype(np.float32)
        if up: w[:ov] = r
        if down: w[n - ov:] = r[::-1]
    return w


def starts(n, tile, stride):
    if n <= tile: return [0]
    s = list(range(0, n - tile + 1, stride))
    if s[-1] + tile < n: s.append(n - tile)
    return s


class Runner:
    """antarmuka: tile, overlap, run(tile_hwc_float32) -> sama bentuknya"""
    tile = 256; overlap = 32; name = 'dasar'

    def run(self, t): raise NotImplementedError


class FuncRunner(Runner):
    """untuk uji: model = fungsi python"""
    def __init__(self, fn, tile=128, overlap=16, name='fungsi'): self.fn, self.tile, self.overlap, self.name = fn, tile, overlap, name
    def run(self, t): return self.fn(t)


def _pb(b):
    """pembaca protobuf minimal (tanpa paket onnx): hasilkan (nomor field, nilai)"""
    i, n = 0, len(b)
    def var(i):
        v = s = 0
        while True:
            c = b[i]; i += 1; v |= (c & 127) << s; s += 7
            if c < 128: return v, i
    while i < n:
        k, i = var(i); f, w = k >> 3, k & 7
        if w == 0: v, i = var(i)
        elif w == 2: ln, i = var(i); v = b[i:i + ln]; i += ln
        elif w == 5: v = b[i:i + 4]; i += 4
        elif w == 1: v = b[i:i + 8]; i += 8
        else: raise ValueError('bukan berkas ONNX')
        yield f, v


def inspect(path):
    """periksa .onnx sebelum dimuat: versi IR, berkas bobot eksternal yang dibutuhkan dan yang hilang. JSON."""
    try:
        b = memoryview(open(path, 'rb').read()); ir = None; ext = set()
        for f, v in _pb(b):
            if f == 1 and isinstance(v, int): ir = v
            if f != 7: continue
            for g, t in _pb(v):
                if g != 5: continue                                     # initializer
                for h, e in _pb(t):
                    if h == 13:                                         # external_data {key, value}
                        d = {a: bytes(c) for a, c in _pb(e)}
                        if d.get(1) == b'location': ext.add(d.get(2, b'').decode())
        if ir is None: raise ValueError('bukan berkas ONNX')
        base = os.path.dirname(path)
        miss = sorted(x for x in ext if not os.path.exists(os.path.join(base, x)))
        return json.dumps(dict(ok=True, ir=ir, external=sorted(ext), missing=miss))
    except Exception as e:
        return json.dumps(dict(ok=False, error='berkas ONNX tidak terbaca (%s)' % str(e)[:120]))


def run_channels(t, channels, fn):
    """tile RGB (sRGB 0..1) untuk model 3 kanal atau 1 kanal (grayscale). Grayscale: hanya luma yang diganti, warna dipertahankan."""
    if channels == 3: return fn(t)
    y = (t[..., 0] * 0.299 + t[..., 1] * 0.587 + t[..., 2] * 0.114)[..., None].astype(np.float32)
    return t + (fn(np.ascontiguousarray(y)) - y)


class OrtRunner(Runner):
    """onnxruntime Python (hanya untuk uji di PC; di HP dipakai JavaRunner)"""
    def __init__(self, path, tile=128, overlap=16, residual=False, scale255=False):
        import onnxruntime as ort
        self.s = ort.InferenceSession(path, providers=['CPUExecutionProvider']); i = self.s.get_inputs()[0]
        sh = i.shape
        if len(sh) != 4: raise RuntimeError('bukan model gambar: input %s %s' % (i.name, sh))
        self.nchw = sh[1] in (1, 3); self.inn = i.name; self.ch = sh[1] if self.nchw else sh[3]; self.u8 = i.type == 'tensor(uint8)'
        sp = [d for d in (sh[2:4] if self.nchw else sh[1:3]) if isinstance(d, int)]
        self.tile = sp[0] if len(sp) == 2 else tile; self.overlap, self.residual, self.scale255, self.name = overlap, residual, scale255, os.path.basename(path)

    def _raw(self, t):
        m = 255.0 if (self.scale255 or self.u8) else 1.0
        a = np.clip(np.rint(t * m), 0, 255).astype(np.uint8) if self.u8 else (t * m).astype(np.float32)
        a = a.transpose(2, 0, 1)[None] if self.nchw else a[None]
        o = self.s.run(None, {self.inn: a})[0]
        o = (o[0].transpose(1, 2, 0) if self.nchw else o[0]).astype(np.float32) / m
        return (t - o) if self.residual else o

    def run(self, t): return run_channels(t, self.ch, self._raw)


class JavaRunner(Runner):
    """ONNX Runtime Android lewat Kotlin (com.hdrmerge.AiRunner). Tile dipertukarkan lewat berkas sementara (float32 little-endian):
    tanpa konversi array JNI yang lambat/berisiko."""
    def __init__(self, cfg, tmpdir):
        from java import jclass
        self.J = jclass('com.hdrmerge.AiRunner')
        self.fin = os.path.join(tmpdir, 'ai_in.bin'); self.fout = os.path.join(tmpdir, 'ai_out.bin')
        r = str(self.J.load(cfg['model'], bool(cfg.get('nnapi', False)), bool(cfg.get('residual', False)), bool(cfg.get('scale255', False)), int(cfg.get('tile', 0))))
        if not r.startswith('OK'): raise RuntimeError(r)
        self.info = r; kv = dict(x.split('=', 1) for x in r.split('|')[1:] if '=' in x)
        self.ch = int(kv.get('ch', 3)); self.tile = int(kv.get('tile', 256)); self.overlap = int(cfg.get('overlap', max(16, self.tile // 8))); self.name = os.path.basename(cfg['model'])

    def _raw(self, t):
        h, w, c = t.shape; np.ascontiguousarray(t, dtype='<f4').tofile(self.fin)
        r = str(self.J.runFile(self.fin, self.fout, h, w))
        if r != 'OK': raise RuntimeError(r)
        return np.fromfile(self.fout, dtype='<f4').reshape(h, w, c)

    def run(self, t): return run_channels(t, self.ch, self._raw)


def configure(cfg_path):
    """berkas JSON dari aplikasi: {"model": path, "nnapi": bool, "residual": bool, "scale255": bool, "tile": int, "overlap": int}. Berubah (path / waktu ubah) -> muat ulang."""
    if not cfg_path: return
    mt = os.path.getmtime(cfg_path) if os.path.exists(cfg_path) else 0
    if cfg_path != STATE['cfg_path'] or mt != STATE.get('mt'):
        STATE.update(cfg_path=cfg_path, mt=mt, runner=None, err='', cfg=None)


def ensure(tmpdir=None):
    """muat model bila belum; kembalikan runner atau None (alasan di STATE['err'])"""
    if STATE['runner'] is not None: return STATE['runner']
    if STATE['err']: return None
    try:
        if not STATE['cfg_path'] or not os.path.exists(STATE['cfg_path']): raise RuntimeError('model AI belum dipilih')
        cfg = json.load(open(STATE['cfg_path'])); STATE['cfg'] = cfg
        if not os.path.exists(cfg['model']): raise RuntimeError('berkas model tidak ada: ' + str(cfg['model']))
        r = JavaRunner(cfg, tmpdir or os.path.dirname(STATE['cfg_path'])); STATE['runner'] = r
        P('AI: model %s dimuat (%s)' % (r.name, getattr(r, 'info', '')))
    except Exception as e:
        STATE['err'] = str(e)[:200]; P('AI tidak aktif, memakai pemrosesan deterministik: %s' % STATE['err'])
    return STATE['runner']


def restore(x, runner, strength=1.0, to_model=enc, from_model=dec, progress=None):
    """x: (H,W,3) float32 (linear). Hasil: campuran lerp(x, AI(x), strength). Memori puncak ~ x + keluaran (float32)."""
    H, W = x.shape[:2]; T, ov = runner.tile, runner.overlap; S = max(T - ov, 1)
    pad_h, pad_w = max(T - H, 0), max(T - W, 0)
    if pad_h or pad_w: x = np.pad(x, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect'); Hp, Wp = x.shape[:2]
    else: Hp, Wp = H, W
    ys, xs = starts(Hp, T, S), starts(Wp, T, S)
    wyl = [window1d(T, ov, y0 > 0, y0 + T < Hp) for y0 in ys]; wxl = [window1d(T, ov, x0 > 0, x0 + T < Wp) for x0 in xs]
    Wy = np.zeros(Hp, np.float32); Wx = np.zeros(Wp, np.float32)
    for y0, w_ in zip(ys, wyl): Wy[y0:y0 + T] += w_
    for x0, w_ in zip(xs, wxl): Wx[x0:x0 + T] += w_
    out = np.zeros((Hp, Wp, 3), np.float32); done = 0; n = len(ys) * len(xs); fin = 0; st = float(np.clip(strength, 0, 1))
    stat = np.array([np.inf, -np.inf, 0, np.inf, -np.inf, 0.0]); t0 = time.time()
    for iy, y0 in enumerate(ys):
        for ix, x0 in enumerate(xs):
            w2 = (wyl[iy][:, None] * wxl[ix][None, :])[..., None]
            t = to_model(x[y0:y0 + T, x0:x0 + T]); r = runner.run(np.ascontiguousarray(t, dtype=np.float32))
            if r.shape[:2] != (T, T): raise RuntimeError('keluaran model %s != tile %dx%d (model harus 1x tanpa pembesaran)' % (r.shape, T, T))
            mi, mo = float(t.mean()), float(r.mean())
            why = 'NaN/Inf' if not np.isfinite(r).all() else 'hitam' if mi > 0.03 and mo < 0.25 * mi else 'rata-rata melenceng' if abs(mo - mi) > 0.2 else ''
            if why or done == 0:
                P('AI tensor masuk min %.3f max %.3f mean %.3f | keluar min %.3f max %.3f mean %.3f' % (t.min(), t.max(), mi, r.min(), r.max(), mo))
            if why: raise RuntimeError('keluaran tidak wajar (%s) pada tile %d' % (why, done + 1))
            stat = np.array([min(stat[0], t.min()), max(stat[1], t.max()), stat[2] + mi, min(stat[3], r.min()), max(stat[4], r.max()), stat[5] + mo])
            out[y0:y0 + T, x0:x0 + T] += r.astype(np.float32) * w2; done += 1
            if progress and done % 10 == 0: progress(done, n)
        lim = ys[iy + 1] if iy + 1 < len(ys) else Hp                          # baris di bawah lim masih akan ditulis tile baris berikut
        if lim > fin:
            band = out[fin:lim] / np.maximum(Wy[fin:lim, None, None] * Wx[None, :, None], 1e-12)
            out[fin:lim] = x[fin:lim] * (1 - st) + from_model(band) * st
            fin = lim
    P('AI semua tile: masuk %.3f..%.3f mean %.3f | keluar %.3f..%.3f mean %.3f | %.0f ms/tile | %s' % (stat[0], stat[1], stat[2] / n, stat[3], stat[4], stat[5] / n, 1000 * (time.time() - t0) / n, getattr(runner, 'info', '')))
    return out[:H, :W] if (pad_h or pad_w) else out
