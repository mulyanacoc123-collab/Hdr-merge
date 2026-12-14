"""v28: 9 area. Model TFLite (PASCAL VOC) hanya memberi kendaraan, orang, tanaman pot; area lain dari aturan warna/tekstur.
Peta dibuat SEKALI dari pratinjau netral, sehingga preview, 100% dan simpan konsisten."""
import numpy as np, cv2, os, time, tempfile

LOG = print
STRENGTH = 1.0                    # 0 = matikan perlakuan area, bloom, dan bahu
NAMES = ['langit', 'daun', 'batu', 'tanah', 'air', 'tembok', 'kulit', 'kayu', 'kendaraan']
#            saturasi, detail, tekan highlight
TREAT = [(1.06, -0.30, .25), (1.06, .35, .20), (1.00, .45, .15), (1.03, .35, .10), (1.04, .20, .30),
         (1.00, .10, .20), (0.97, -.15, .25), (1.04, .50, .15), (1.02, .25, .45)]
VEHICLE, PERSON, PLANT = (1, 2, 4, 6, 7, 14, 19), 15, 16


def P(*a): LOG(' '.join(str(x) for x in a))
def ss(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)
def box(v, lo, hi, s): return ss((v - lo) / s + 0.5) * ss((hi - v) / s + 0.5)        # 1 di dalam [lo, hi], tepi halus


def tflite(e):
    """kelas 520x520 atau None (alasan dicatat)"""
    try:
        from com.chaquo.python import Python
        from java import jclass
        x = np.nan_to_num(cv2.resize(e, (520, 520), interpolation=cv2.INTER_AREA))
        d = tempfile.gettempdir(); fi = os.path.join(d, 'seg_in.bin'); fo = os.path.join(d, 'seg_out.bin')
        np.ascontiguousarray(np.clip(x, 0, 1), dtype='<f4').tofile(fi)
        if os.path.exists(fo): os.remove(fo)
        t = time.time()
        r = str(jclass('com.hdrmerge.TfliteRunner').segment(Python.getPlatform().getApplication(), fi, fo))
        if r != 'OK': raise RuntimeError(r)
        c = np.fromfile(fo, np.uint8)
        if c.size != 520 * 520: raise RuntimeError('keluaran kosong/ukuran salah: %d' % c.size)
        P('segmentasi TFLite: kelas min %d max %d mean %.2f | %.0f ms' % (c.min(), c.max(), c.mean(), 1000 * (time.time() - t)))
        if c.max() > 20: raise RuntimeError('indeks kelas di luar 0..20')
        P('   kendaraan %.1f%% orang %.1f%% tanaman pot %.1f%%' % (100 * np.isin(c, VEHICLE).mean(), 100 * (c == PERSON).mean(), 100 * (c == PLANT).mean()))
        return c.reshape(520, 520)
    except Exception as ex:
        P('segmentasi TFLite FALLBACK ke aturan warna/tekstur: %s' % str(ex)[:160])
        return None


def build_maps(H, e, seg):
    """e: pratinjau netral sRGB 0..1. Hasil: peta (saturasi, detail, highlight, bobot daun)"""
    e = np.clip(np.nan_to_num(e), 0, 1).astype(np.float32)
    h, w = e.shape[:2]
    L, a, b = H.rgb2lab(e); C = np.hypot(a, b); hue = np.degrees(np.arctan2(b, a)) % 360
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    bl = lambda v: cv2.boxFilter(v, -1, (9, 9))
    tex = np.sqrt(np.maximum(bl(L * L) - bl(L) ** 2, 0))
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0); gy = cv2.Sobel(L, cv2.CV_32F, 0, 1)
    jx, jy, jxy = [cv2.boxFilter(v, -1, (21, 21)) for v in (gx * gx, gy * gy, gx * gy)]
    coh = np.sqrt((jx - jy) ** 2 + 4 * jxy ** 2) / (jx + jy + 1e-3)                    # serat = arah gradien seragam
    zero = np.zeros_like(L)
    cls = None if seg is None else cv2.resize(seg, (w, h), interpolation=cv2.INTER_NEAREST)
    mk = lambda ids: zero if cls is None else np.isin(cls, ids).astype(np.float32)
    person, plant, vehicle = mk([PERSON]), mk([PLANT]), mk(list(VEHICLE))
    skin_c = box(hue, 30, 70, 10) * box(C, 10, 40, 6) * box(L, 30, 85, 8)
    skin = skin_c * (person if cls is not None else 0.5 * box(tex, 0, 4, 2))
    green = box(hue, 95, 170, 14) * box(C, 9, 90, 5)
    raw = [
        box(yy, -1, .5, .15) * np.maximum(box(hue, 215, 300, 14) * box(C, 5, 60, 4) * box(L, 45, 101, 10), box(C, -1, 9, 4) * box(L, 75, 101, 8)) * box(tex, -1, 3, 2),
        green * np.maximum(ss((tex - 1) / 2), plant),
        box(C, -1, 10, 4) * box(L, 22, 75, 10) * box(tex, 4, 40, 2) * box(yy, .4, 2, .15),
        box(hue, 40, 90, 10) * box(C, 8, 32, 5) * box(L, 18, 65, 8) * box(tex, 2, 30, 1.5) * box(yy, .6, 2, .15) * (1 - ss((coh - .35) / .2)),
        box(hue, 180, 290, 15) * box(C, 5, 50, 4) * box(tex, 1.5, 12, 1) * box(yy, .5, 2, .12),
        box(C, -1, 18, 5) * box(L, 40, 92, 8) * box(tex, -1, 3, 1.5) * box(yy, .2, 2, .15),
        skin,
        box(hue, 35, 80, 8) * box(C, 14, 48, 5) * box(L, 22, 72, 8) * box(tex, 2, 25, 1.5) * ss((coh - .35) / .2),
        vehicle,
    ]
    free = 1 - person * (1 - np.clip(skin_c, 0, 1))                                    # baju/rambut orang tidak ikut kelas lain
    taken = zero.copy(); masks = [None] * 9
    for i in (8, 6, 1, 0, 7, 4, 3, 2, 5):                                               # urutan prioritas
        m = np.clip(H.guided(L / 100, raw[i].astype(np.float32), 8, 1e-3), 0, 1) * (1 - taken)
        if i not in (8, 6): m *= free
        masks[i] = m; taken = np.clip(taken + m, 0, 1)
    P('area (' + ', '.join('%s %.0f%%' % (n, 100 * m.mean()) for n, m in zip(NAMES, masks)) + ')')
    rest = 1 - taken
    maps = [rest * base + sum(m * t[k] for m, t in zip(masks, TREAT)) for k, base in enumerate((1.0, 0.0, 0.15))]
    return [np.float32(v) for v in maps + [masks[1]]]


def treat(H, e, maps, full, win):
    t0 = time.time()
    h, w = e.shape[:2]
    if win is not None and win[0] == (h, w):
        x0, y0, x1, y1 = win[1]; ph, pw = maps[0].shape
        maps = [m[int(y0 * ph):max(int(np.ceil(y1 * ph)), int(y0 * ph) + 1), int(x0 * pw):max(int(np.ceil(x1 * pw)), int(x0 * pw) + 1)] for m in maps]
    sat, det, hl, leaf = [cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) for m in maps]
    s = STRENGTH
    ycc = cv2.cvtColor(np.clip(e, 0, 1).astype(np.float32), cv2.COLOR_RGB2YCrCb); Y = ycc[..., 0].copy()
    d = Y - H.guided(Y, Y, max(2, int(.003 * max(h, w))), .02 ** 2)                    # detail / serat, ber-coring
    tau = max(1.5 * float(np.median(np.abs(d[::6, ::6]))), .004)
    Y2 = Y + s * det * H.core(d, tau) * ss(Y / .15)
    if full:                                                                             # ketajaman mikro dengan anti-halo
        fine = H.core(Y - cv2.GaussianBlur(Y, (0, 0), .8), tau)
        k = np.ones((3, 3), np.uint8); lo = cv2.erode(Y, k); hi = cv2.dilate(Y, k)
        Y2 = np.clip(Y2 + s * .35 * fine * ss(Y / .15), np.minimum(lo, Y2), np.maximum(hi, Y2))
    sc = max(1, max(h, w) // 300)                                                        # bloom: cahaya terang yang melebar
    sm = cv2.resize(Y, (max(w // sc, 1), max(h // sc, 1)), interpolation=cv2.INTER_AREA)
    glow = cv2.resize(cv2.GaussianBlur(np.maximum(sm - .82, 0), (0, 0), 8), (w, h))
    Y2 = Y2 - s * .6 * glow * (1 - ss((Y - .6) / .25)) * ss(Y2 / .25)
    Y2 = Y2 - s * hl * np.clip(Y2 - .8, 0, .2) ** 2 / .4                                  # gulung highlight (monoton)
    var = s * .08 * leaf * np.clip((cv2.GaussianBlur(Y, (0, 0), 2) - cv2.GaussianBlur(Y, (0, 0), 12)) * 8, -1, 1)
    k = 1 + s * (sat - 1)
    ycc[..., 0] = np.clip(Y2, 0, 1)
    ycc[..., 1] = .5 + (ycc[..., 1] - .5) * k + var * .06                                # daun: variasi hangat/sejuk halus
    ycc[..., 2] = .5 + (ycc[..., 2] - .5) * k - var * .06
    out = np.maximum(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0)
    mx = out.max(-1); knee = .90
    new = np.where(mx > knee, knee + .095 * (1 - np.exp(-(mx - knee) / .095)), mx)       # bahu: rasio RGB tetap
    out *= (1 + s * (new / np.maximum(mx, 1e-6) - 1))[..., None]
    out = np.clip(out, 0, 1).astype(np.float32)
    if full: P('perlakuan area: %.1f s | luma min %.3f max %.3f mean %.3f' % (time.time() - t0, Y2.min(), Y2.max(), Y2.mean()))
    return out


def install(H):
    if getattr(H, '_areas', False): return
    H._areas = True
    o_open, o_render, o_crop = H.open_dng, H.render_img, H.crop

    def open_dng(path, scale=1.0):
        o_open(path, scale)
        if STRENGTH <= 0: return
        try:
            p = H.params(''); G = H._globals(p)
            e = o_render(H.cam_to_lin(H._S['proxy'], p), p, G, full=False)
            if not np.isfinite(e).all(): raise RuntimeError('pratinjau berisi NaN')
            H._S['areas'] = build_maps(H, e, tflite(np.clip(e, 0, 1)))
        except Exception as ex:
            P('perlakuan area dimatikan untuk foto ini: %s' % str(ex)[:160])

    def render_img(x, p, G, full=False, r=None, H_=None, **kw):
        e = o_render(x, p, G, full=full, r=r, H=kw.get('H', H_))
        maps = H._S.get('areas')
        if maps is None or STRENGTH <= 0: return e
        try:
            out = treat(H, e, maps, full, H._S.get('win'))
            if not np.isfinite(out).all(): raise RuntimeError('hasil NaN')
            return out
        except Exception as ex:
            P('perlakuan area FALLBACK (gambar tanpa perlakuan): %s' % str(ex)[:160]); return e

    def crop(js, fx, fy, out, size=900, margin=96):
        Hh, Ww = H._S['cam'].shape[:2]                                                   # sama dengan jendela di hdr_render.crop
        x0 = int(np.clip(int(fx * Ww) - size // 2, 0, max(Ww - size, 0))); y0 = int(np.clip(int(fy * Hh) - size // 2, 0, max(Hh - size, 0)))
        X0, Y0, X1, Y1 = max(0, x0 - margin), max(0, y0 - margin), min(Ww, x0 + size + margin), min(Hh, y0 + size + margin)
        H._S['win'] = ((Y1 - Y0, X1 - X0), (X0 / Ww, Y0 / Hh, X1 / Ww, Y1 / Hh))
        try: return o_crop(js, fx, fy, out, size, margin)
        finally: H._S.pop('win', None)

    H.open_dng, H.render_img, H.crop = open_dng, render_img, crop
