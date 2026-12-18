"""Wave B (v25): alignment global kubik (menyerap rotasi, perspektif, distorsi ultrawide) + optical flow sisa yang hanya dipercaya
di area bertekstur; ketajaman terkoreksi noise; bobot penolakan gerakan / frame yang secara lokal lebih lembut."""
import numpy as np, cv2


def sstep(t):
    t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def _terms(x, y, deg):
    return np.stack([x ** (d - j) * y ** j for d in range(deg + 1) for j in range(d + 1)], -1)


def global_model(ref8, cur8):
    """pasangan ciri ORB -> pergeseran (dx, dy) sebagai polinomial posisi (derajat 3, turun bila pasangan sedikit).
    Kembalikan (fungsi(x, y) -> (dx, dy), keterangan). Koordinat piksel penuh."""
    H, W = ref8.shape; s = 0.5
    orb = cv2.ORB_create(nfeatures=3000, fastThreshold=8)
    a, b = [cv2.resize(i, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for i in (ref8, cur8)]
    ka, da = orb.detectAndCompute(a, None); kb, db = orb.detectAndCompute(b, None)
    zero = (lambda x, y: (np.zeros_like(x), np.zeros_like(x))), 'tanpa model global (ciri tidak cukup)'
    if da is None or db is None: return zero
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 12: return zero
    p = (np.array([ka[k.queryIdx].pt for k in m]) + 0.5) / s - 0.5; q = (np.array([kb[k.trainIdx].pt for k in m]) + 0.5) / s - 0.5
    Hm, inl = cv2.findHomography(p.astype(np.float32), q.astype(np.float32), cv2.RANSAC, 12.0)        # ambang longgar: distorsi ikut lolos
    if Hm is None or inl.sum() < 12: return zero
    keep = inl.ravel() > 0; p, q = p[keep], q[keep]; d = q - p
    c = np.array([W / 2, H / 2]); sc = max(W, H) / 2.0; n = (p - c) / sc
    gx, gy = np.meshgrid(np.linspace(-W / 2, W / 2, 9) / sc, np.linspace(-H / 2, H / 2, 9) / sc)
    spread = min(np.ptp(n[:, 0]) / (W / sc), np.ptp(n[:, 1]) / (H / sc))
    limit = float(np.percentile(np.hypot(*d.T), 95)) * 1.6 + 8
    for deg, need in ((3, 60), (2, 30), (1, 12)):
        if len(p) < need or (deg > 1 and spread < 0.6): continue
        A = _terms(n[:, 0], n[:, 1], deg); w = np.ones(len(p))
        for _ in range(6):
            sw = np.sqrt(w)[:, None]; co = np.linalg.lstsq(A * sw, d * sw, rcond=None)[0]
            r = np.hypot(*(A @ co - d).T); t = max(2.5 * float(np.median(r)), 1.0); w = np.clip(1 - (r / t) ** 2, 0, 1) ** 2 + 1e-6
        g = _terms(gx, gy, deg) @ co
        if np.hypot(g[..., 0], g[..., 1]).max() > limit: continue                              # polinomial meledak di luar area pasangan
        co = co.astype(np.float32)

        def fn(x, y, co=co, deg=deg):
            u = (x - np.float32(c[0])) / np.float32(sc); v = (y - np.float32(c[1])) / np.float32(sc)
            up = [np.ones_like(u), u]; vp = [np.ones_like(v), v]                       # v39: pangkat lewat perkalian (np.power float32 jauh lebih lambat)
            for _ in range(2, deg + 1): up.append(up[-1] * u); vp.append(vp[-1] * v)
            dx = np.zeros_like(u); dy = np.zeros_like(u); k = 0
            for dd in range(deg + 1):
                for j in range(dd + 1):
                    t = up[dd - j] * vp[j]; dx += co[k, 0] * t; dy += co[k, 1] * t; k += 1
            return dx, dy
        return fn, 'derajat %d, %d pasangan, sisa median %.2f px' % (deg, len(p), float(np.median(r)))
    return zero


def _confidence(img8):
    """1 = ada tekstur di atas noise (flow bisa dipercaya), 0 = datar"""
    f = img8.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0); gy = cv2.Sobel(f, cv2.CV_32F, 0, 1)
    # tensor struktur: noise acak tidak punya arah, tepi / tekstur punya
    jxx = cv2.boxFilter(gx * gx, -1, (17, 17)); jyy = cv2.boxFilter(gy * gy, -1, (17, 17)); jxy = cv2.boxFilter(gx * gy, -1, (17, 17))
    tr = jxx + jyy; diff = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    floor = float(np.percentile(tr[::8, ::8], 20)) + 1.0
    return (sstep((tr / floor - 1.5) / 3.0) * np.maximum(sstep((diff / (tr + 1e-6) - 0.08) / 0.25), sstep((tr / floor - 8) / 8))).astype(np.float32)


def align_maps(ref8, cur8, dis):
    """peta remap (mx, my) untuk mengambil frame `cur` ke koordinat acuan + keterangan"""
    H, W = ref8.shape
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    fn, info = global_model(ref8, cur8)
    gx, gy = fn(xx, yy)
    pre = cv2.remap(cur8, xx + gx, yy + gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    del gx, gy
    fl = dis.calc(ref8, pre, None)
    conf = _confidence(ref8)
    s = 8; sz = (max(W // s, 1), max(H // s, 1))
    cs = cv2.resize(conf, sz, interpolation=cv2.INTER_AREA)
    den = cv2.GaussianBlur(cs, (0, 0), 3.0) + 0.03
    for c in range(2):
        v = cv2.resize(fl[..., c] * conf, sz, interpolation=cv2.INTER_AREA)
        fill = cv2.resize(cv2.GaussianBlur(v, (0, 0), 3.0) / den, (W, H), interpolation=cv2.INTER_LINEAR)
        fl[..., c] = conf * fl[..., c] + (1 - conf) * fill
    # pergeseran lokal hanya dipakai bila benar-benar mengurangi selisih (tepi lurus / area datar tidak "digeser-geser" oleh noise)
    a = ref8.astype(np.float32)
    moved = cv2.remap(pre, xx + fl[..., 0], yy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    eg = cv2.boxFilter(cv2.absdiff(a, pre.astype(np.float32)), -1, (33, 33)); ef = cv2.boxFilter(cv2.absdiff(a, moved.astype(np.float32)), -1, (33, 33))
    use = sstep((eg - ef - 0.25) / (0.12 * eg + 0.5))
    fl *= use[..., None]; del a, pre, moved, eg, ef, use
    px = xx + fl[..., 0]; py = yy + fl[..., 1]
    gx, gy = fn(px, py)
    return px + gx, py + gy, info


def noise_gain(sigma=1.0):
    """berapa energi gradien yang dihasilkan noise putih varians 1 setelah blur 1 px + Sobel"""
    z = np.random.default_rng(0).standard_normal((256, 256)).astype(np.float32)
    s = cv2.GaussianBlur(z, (0, 0), sigma)
    return float(np.mean(cv2.Sobel(s, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(s, cv2.CV_32F, 0, 1) ** 2))


def demosaic_gain():
    """noise mosaik varians 1 -> (varians luma sesudah demosaic EA, energi gradien luma sesudah blur 1 px + Sobel)"""
    z = np.random.default_rng(1).standard_normal((256, 256)) * 100 + 2000
    x = cv2.cvtColor(z.astype(np.uint16), cv2.COLOR_BAYER_BG2RGB_EA).astype(np.float32)[8:-8, 8:-8]
    y = x[..., 0] * .3 + x[..., 1] * .55 + x[..., 2] * .15
    s = cv2.GaussianBlur(y, (0, 0), 1.0)
    e = cv2.Sobel(s, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(s, cv2.CV_32F, 0, 1) ** 2
    return float(y.var()) / 1e4, float(e[4:-4, 4:-4].mean()) / 1e4


def sharpness(G, expo, a, b, sat):
    """energi gradien dikurangi bagian noise, pada piksel yang sama untuk semua frame yang dibandingkan.
    G: daftar bidang hijau (satuan frame masing-masing). Kembalikan daftar nilai; None = terlalu noise / clip untuk dinilai."""
    k = noise_gain(0.6); n = len(G); out = [None] * n
    top = int(np.argmax(expo))
    use = [i for i in range(n) if expo[i] >= expo[top] / 8.0]
    if not use: return out
    ok = np.ones(G[0].shape, bool)
    for i in use: ok &= G[i] < 0.85 * sat
    if ok.sum() < 5000: return out
    for i in use:
        s = cv2.GaussianBlur(G[i], (0, 0), 0.6)
        e = (cv2.Sobel(s, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(s, cv2.CV_32F, 0, 1) ** 2)[ok]
        hi = np.percentile(e, 99.5); e = float(np.minimum(e, hi).mean())
        noise = k * float(np.mean(a[i] * np.clip(G[i][ok], 0, None) + b[i])) / 2       # G = rata-rata G1 dan G2: varians setengah
        sig = e - noise
        if sig > 0.15 * noise: out[i] = np.sqrt(sig) / expo[i]
    return out


def motion_weights(mm, expo, ref, a, b, sat):
    """bobot 0..1 per frame (ukuran penuh) terhadap acuan:
    (1) gerakan: selisih skala ~4-8 px melebihi noise + toleransi tepi, (2) frame yang secara lokal jauh lebih lembut daripada acuan."""
    H, W = mm[0].shape[:2]; f = 4; sz = (max(W // f, 1), max(H // f, 1)); kv, k = demosaic_gain()

    def maps(i):
        y = np.empty((H, W), np.float32)
        for r0 in range(0, H, 400):
            x = np.asarray(mm[i][r0:r0 + 400], np.float32); y[r0:r0 + 400] = x[..., 0] * .3 + x[..., 1] * .55 + x[..., 2] * .15
        s = cv2.GaussianBlur(y, (0, 0), 1.0)
        e = cv2.Sobel(s, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(s, cv2.CV_32F, 0, 1) ** 2
        small = cv2.resize(y, sz, interpolation=cv2.INTER_AREA)
        e = cv2.resize(e, sz, interpolation=cv2.INTER_AREA)
        nv = (a[i] * np.clip(small * expo[i], 0, None) + b[i]) / expo[i] ** 2
        return small, e, nv

    y0, e0, n0 = maps(ref)
    ref_ok = cv2.erode((y0 * expo[ref] < 0.88 * sat).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    g0 = cv2.GaussianBlur(y0, (0, 0), 1.0)
    grad = np.hypot(cv2.Sobel(g0, cv2.CV_32F, 1, 0), cv2.Sobel(g0, cv2.CV_32F, 0, 1)) / 8.0
    out = {}
    for i in range(len(mm)):
        if i == ref: continue
        y1, e1, n1 = maps(i)
        ok = ref_ok * (y1 * expo[i] < 0.88 * sat)
        d = cv2.GaussianBlur((y1 - y0) * ok, (0, 0), 1.0)
        sd = np.sqrt(cv2.GaussianBlur((n0 + n1).astype(np.float32), (0, 0), 1.0) * kv / (f * f))
        tol = 3.0 * sd + 0.04 * np.clip(y0, 0, None) + 0.25 * grad + 1e-3
        over = np.clip(np.abs(d) / tol - 1.0, 0, None)
        w = 1.0 / (1.0 + over ** 4)
        # kelembutan lokal: hanya dinilai bila detail acuan jelas di atas noise
        E0 = cv2.GaussianBlur(e0 - (k * n0).astype(np.float32), (0, 0), 3.0); E1 = cv2.GaussianBlur(e1 - (k * n1).astype(np.float32), (0, 0), 3.0)
        clear = sstep((E0 / (cv2.GaussianBlur((k * np.maximum(n0, n1)).astype(np.float32), (0, 0), 3.0) + 1e-6) - 0.5) / 1.0) * cv2.GaussianBlur(ok, (0, 0), 3.0)
        soft = 0.15 + 0.85 * sstep((np.clip(E1, 0, None) / np.maximum(E0, 1e-6) - 0.25) / 0.4)
        w = w * (1 - clear * (1 - soft))
        w = cv2.erode(w.astype(np.float32), np.ones((3, 3), np.uint8))
        out[i] = cv2.resize(cv2.GaussianBlur(w, (0, 0), 1.0), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float16)
    return out
