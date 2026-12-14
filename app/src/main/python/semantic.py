"""v27: perlakuan per area (7 kelas, HEURISTIK warna/tekstur/posisi, bukan model AI) + anti-clipping.
Dipasang dari pipeline.py dengan membungkus fungsi hdr_render, sehingga berkas v26 tidak ditimpa. Gagal -> gambar asli."""
import numpy as np, cv2, time

NAMES = ('langit', 'daun', 'batu', 'tanah', 'air', 'tembok', 'kulit')
# saturasi, detail mikro, tekan highlight, variasi hangat/sejuk menurut terang
T = np.array([[.06, -.30, .09, 0], [-.02, .35, .02, 4], [-.03, .35, .02, 0], [.03, .30, .02, 1.5],
              [.05, .15, .06, 0], [-.02, .15, .03, 0], [0, .10, .05, 0]], np.float32)
STRENGTH = 1.0                      # 0 = matikan perlakuan area


def sstep(t):
    t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def band(v, lo, hi, soft):
    return sstep((v - lo) / soft + .5) * sstep((hi - v) / soft + .5)


def shoulder(e, knee=.82, top=.975):
    """bahu halus pada kanal terbesar SEBELUM finishing; rasio RGB dijaga (hue tidak bergeser)"""
    m = e.max(-1)
    n = np.where(m > knee, knee + (top - knee) * (1 - np.exp(-np.maximum(m - knee, 0) / (top - knee))), m)
    return (e * np.where(m > knee, n / np.maximum(m, knee), 1)[..., None]).astype(np.float32)


def build(R):
    t0 = time.time()
    x = R.cam_to_lin(R._S['proxy'], R.DEFAULTS)
    x = x * (.18 / max(float(np.median(R.lum(x))), 1e-5))
    L, a, b = R.rgb2lab(np.clip(R.enc_s(x / (1 + x)), 0, 1))
    h, w = L.shape
    C = np.hypot(a, b); hue = np.degrees(np.arctan2(b, a)) % 360
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    mu = cv2.blur(L, (9, 9)); tex = np.sqrt(np.maximum(cv2.blur(L * L, (9, 9)) - mu * mu, 0))
    flat = 1 - sstep((tex - 2) / 4); rough = sstep((tex - 2.5) / 4)
    grey = 1 - sstep((C - 8) / 8); low = sstep((y - .4) / .2)
    blue = band(hue, 210, 300, 20) * sstep((C - 5) / 8)
    M = [(1 - sstep((y - .3) / .25)) * flat * np.maximum(blue, grey * sstep((L - 72) / 12)) * sstep((L - 45) / 15),
         band(hue, 100, 170, 20) * sstep((C - 7) / 10),
         grey * rough * band(L, 25, 75, 10) * low * .7,
         band(hue, 45, 90, 12) * band(C, 8, 35, 6) * band(L, 15, 60, 10) * low,
         blue * flat * low * .7,
         (1 - sstep((C - 18) / 10)) * flat * band(L, 28, 85, 10) * (1 - .6 * low),
         band(hue, 35, 65, 8) * band(C, 14, 34, 6) * band(L, 40, 80, 8) * (1 - sstep((tex - 4) / 4))]
    r = max(4, max(h, w) // 100); g = (L / 100).astype(np.float32)
    M = np.stack([np.clip(R.guided(g, m.astype(np.float32), r, 1e-3), 0, 1) for m in M], -1)
    M /= np.maximum(M.sum(-1, keepdims=True), 1)
    K = (M @ T).astype(np.float32)
    if not np.isfinite(K).all() or M.sum(-1).mean() < .01:
        raise ValueError('mask kosong / NaN')
    R.P('area (%.2f s): ' % (time.time() - t0) + ', '.join('%s %.0f%%' % (n, 100 * M[..., i].mean()) for i, n in enumerate(NAMES)))
    return K


def apply(R, e, full):
    if STRENGTH <= 0 or R._S.get('sem_off'): return e
    try:
        t0 = time.time()
        if 'sem' not in R._S: R._S['sem'] = build(R)
        K = R._S['sem']; h, w = e.shape[:2]
        win = R._S.get('win')
        if full and win:
            X0, Y0, X1, Y1 = win; H0, W0 = R._S['cam'].shape[:2]; ky, kx = K.shape[0] / H0, K.shape[1] / W0
            K = K[int(Y0 * ky):int(np.ceil(Y1 * ky)), int(X0 * kx):int(np.ceil(X1 * kx))]
        # bloom: cahaya yang menyebar di sekitar area terang, diukur pada gambar kecil
        sw, sh = max(w // 8, 8), max(h // 8, 8)
        small = cv2.resize(R.lum(e).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        veil = cv2.resize(cv2.GaussianBlur(np.maximum(small - .75, 0), (0, 0), max(sw, sh) / 40), (w, h))
        Kf = cv2.resize(K, (w, h), interpolation=cv2.INTER_LINEAR) * STRENGTH
        out = np.empty_like(e)
        for r0 in range(0, h, 600):
            r1 = min(h, r0 + 600); s0 = max(0, r0 - 8); s1 = min(h, r1 + 8)
            L, a, b = R.rgb2lab(e[s0:s1]); k = Kf[s0:s1]
            if full:
                d = L - cv2.GaussianBlur(L, (0, 0), 1.2); ad = np.abs(d)
                sig = 1.48 * float(np.median(ad[::4, ::4])) + .2
                up = k[..., 1] * d * sstep((ad - sig) / (2 * sig)) * sstep((L - 12) / 20)
                L = L + np.where(k[..., 1] > 0, up, k[..., 1] * d * (ad < 3))
            L = L - 18 * STRENGTH * veil[s0:s1] * (1 - sstep((L - 70) / 20))
            L = L - 100 * k[..., 2] * sstep((L - 70) / 30)
            sat = 1 + k[..., 0]
            a = a * sat; b = b * sat + k[..., 3] * np.clip((L - 45) / 30, -1, 1)
            o = R.lab2rgb_gm(np.clip(L, 0, 100), a, b)
            out[r0:r1] = o[r0 - s0:r1 - s0]
        if not np.isfinite(out).all(): raise ValueError('hasil NaN')
        if full: R.P('perlakuan area: %.2f s (%dx%d)' % (time.time() - t0, w, h))
        return out
    except Exception as ex:
        R._S['sem_off'] = True
        R.P('perlakuan area dimatikan untuk foto ini: %s' % str(ex)[:160])
        return e


def install(R):
    if getattr(R, '_sem_installed', False): return
    tone, fin, render, crop = R.tonemap, R.finish, R.render_img, R.crop

    def finish(*a, **k): return shoulder(fin(*a, **k), .80, .955)

    def tonemap(*a, **k): return shoulder(tone(*a, **k))

    def render_img(x, p, G, full=False, r=None, H=None):
        return apply(R, render(x, p, G, full=full, r=r, H=H), full)

    def crop_win(js, fx, fy, out, size=900, margin=96):
        Hh, Ww = R._S['cam'].shape[:2]
        x0 = int(np.clip(int(fx * Ww) - size // 2, 0, max(Ww - size, 0))); y0 = int(np.clip(int(fy * Hh) - size // 2, 0, max(Hh - size, 0)))
        R._S['win'] = (max(0, x0 - margin), max(0, y0 - margin), min(Ww, x0 + size + margin), min(Hh, y0 + size + margin))
        try: return crop(js, fx, fy, out, size, margin)
        finally: R._S.pop('win', None)

    R.tonemap, R.finish, R.render_img, R.crop, R._sem_installed = tonemap, finish, render_img, crop_win, True
