"""
hdr_render.py v3 (v13: dehaze/clarity/tekstur dilindungi di area gelap, slider prot/prot_th) -- HDR linear DNG -> JPEG, "studio" session (preview / 100% window / save share the same look "globals").

v3: (1) warna di luar gamut sRGB TIDAK lagi dipotong per kanal (itu penyebab bunga rata/kasar); chroma diturunkan pada hue dan terang yang sama
    (gamut mapping di Lab), (2) color mixer 8 warna (hue / saturasi / luminance), (3) gradasi hue-vs-terang, kedalaman, tekstur, dehaze,
    denoise chroma, (4) jangkauan slider lama diperbesar.
"""
import numpy as np, cv2, tifffile, json
from fast3 import cmax, cmin, cmean

LOG = print                       # replaced by pipeline.py: progress lines go to a file that the app shows live


def P(*a):
    LOG(' '.join(str(x) for x in a))


BANDS = ['red', 'orange', 'yellow', 'green', 'aqua', 'blue', 'purple', 'magenta']
BAND_HUE = np.array([38, 65, 98, 135, 190, 262, 300, 335], np.float32)        # hue Lab (derajat)
BAND_SIG = np.array([14, 13, 17, 24, 30, 24, 16, 24], np.float32)
BAND_DIR = np.sign(((95 - BAND_HUE + 180) % 360) - 180).astype(np.float32)   # arah gradasi: bagian terang bergeser ke arah kuning (hangat), bagian gelap sebaliknya

DEFAULTS = dict(key=0.2, rng=6.0, shadows=0.0, highlights=0.0, contrast=0.0, blackpt=0.0, midtone=0.0,
                temp=0.0, tint=0.0, sat=0.94, vibrance=0.1, awb=0.75, hlp=0.7, pop=1.0, pop_green=1.0, pop_sky=1.0, pop_red=1.0,
                depth=0.0, hue_l=0.0, vig=0.0, vig_shape=0.0, vig_g=0.0, vig_b=0.0, clarity=0.9, texture=0.25, dehaze=0.2, sharp=1.6, denoise=0.0, cdenoise=1.0, defringe=1.0,
                prot=0.85, prot_th=0.3, shlim=2.0, nprot=3.0, nmag=1.5, nvis=0.02, ev=0.0, ai=0.0,
                rng_area=1.0, gmax=3.5, wp_lvl=0.0, wp_rng=0.5, wp_tint=0.0, wp_sat=0.0, dk_val=0.0, dk_sat=0.0, dk_th=30.0, dk_edge=0.5, cg_blend=0.5, cg_bal=0.0)
for _r in 'smh':                              # color grading 3 arah: hue (derajat Lab), kekuatan, luminance, saturasi per rentang tonal
    for _c, _v in (('h', 0.0), ('s', 0.0), ('l', 0.0), ('x', 0.0)): DEFAULTS['cg%s_%s' % (_r, _c)] = _v
for _b in BANDS:
    for _c in 'hslg':
        DEFAULTS['mx_%s_%s' % (_b, _c)] = 0.0
PROXY = 900                       # long side of the preview image, in pixels
D65 = np.array([0.95047, 1, 1.08883], np.float32)
X2S = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.969266, 1.8760108, 0.041556], [0.0556434, -0.2040259, 1.0572252]], np.float32)
S2X = np.linalg.inv(X2S).astype(np.float32)
BRAD = np.array([[0.9555766, -0.0230393, 0.0631636], [-0.0282895, 1.0099416, 0.0210077], [0.0122982, -0.0204830, 1.3299098]], np.float32)   # XYZ D50 -> D65
_S = {}                           # the session
_D = 6 / 29


def lum(x): return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
def sstep(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def enc_s(x):
    """linear -> sRGB, simetris untuk nilai negatif, TANPA memotong ke 0..1"""
    s = np.sign(x); a = np.abs(x)
    return (s * np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(np.maximum(a, 1e-8), 1 / 2.4) - 0.055)).astype(np.float32)


def dec_s(e):
    s = np.sign(e); a = np.abs(e)
    return (s * np.where(a <= 0.04045, a / 12.92, np.power((a + 0.055) / 1.055, 2.4))).astype(np.float32)


def _f(t): return np.where(t > _D ** 3, np.cbrt(t), t / (3 * _D ** 2) + 4 / 29)
def _finv(t): return np.where(t > _D, t ** 3, 3 * _D ** 2 * (t - 4 / 29))


def rgb2lab(e):
    f = _f((dec_s(e) @ S2X.T) / D65)
    return ((116 * f[..., 1] - 16).astype(np.float32), (500 * (f[..., 0] - f[..., 1])).astype(np.float32), (200 * (f[..., 1] - f[..., 2])).astype(np.float32))


def lab2lin(L, a, b):
    fy = (L + 16) / 116
    return (np.stack([_finv(fy + a / 500), _finv(fy), _finv(fy - b / 200)], -1) * D65) @ X2S.T


def lab2rgb_gm(L, a, b):
    """Lab -> sRGB. Di luar gamut: kurangi chroma (hue dan terang tetap), bukan memotong kanal. Hasilnya tetap bergradasi."""
    rgb = lab2lin(L, a, b)
    bad = (cmin(rgb) < -1e-4) | (cmax(rgb) > 1.0001)
    if bad.any():
        Lb, ab, bb = L[bad], a[bad], b[bad]
        lo = np.zeros_like(Lb); hi = np.ones_like(Lb)
        for _ in range(7):
            mid = (lo + hi) / 2; r = lab2lin(Lb, ab * mid, bb * mid)
            ok = (cmin(r) >= -1e-4) & (cmax(r) <= 1.0001)
            lo = np.where(ok, mid, lo); hi = np.where(ok, hi, mid)
        rgb[bad] = lab2lin(Lb, ab * lo, bb * lo)
    return enc_s(np.clip(rgb, 0, 1))


def guided(I, p, r, eps):
    k = (2 * r + 1, 2 * r + 1); f = lambda a: cv2.boxFilter(a, -1, k, borderType=cv2.BORDER_REFLECT)
    mI, mp = f(I), f(p); a = (f(I * p) - mI * mp) / (f(I * I) - mI * mI + eps); b = mp - a * mI
    return f(a) * I + f(b)


def params(js):
    p = dict(DEFAULTS)
    if js: p.update({k: float(v) for k, v in (json.loads(js) if isinstance(js, str) else js).items() if k in DEFAULTS})
    return p


# ------------------------------------------------------------------ loading / colour
def repair_zero(d, thr=8.0 / 65535.):
    """v41: DNG lama (tanpa pedestal): noise negatif terpotong ke 0 di kanal R / B sementara G masih bersinyal -> warna kacau + bintik gelap.
    Kanal nol dipulihkan = G x rasio warna tetangga yang valid (skala lebar). Mengembalikan jumlah piksel yang diperbaiki."""
    G = d[..., 1]; n = 0
    for c in (0, 2):
        z = (d[..., c] <= 0) & (G > thr)
        if float(z.mean()) < 2e-5: continue
        vm = ((d[..., c] > 0) & (G > thr)).astype(np.float32)
        sm = lambda a: cv2.GaussianBlur(cv2.resize(a, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (0, 0), 3.0)
        num, den = sm(d[..., c] * vm), sm(G * vm)
        glob = float(np.median(d[::8, ::8, c][vm[::8, ::8] > 0] / np.maximum(G[::8, ::8][vm[::8, ::8] > 0], 1e-6))) if vm.any() else 0.5
        ratio = np.where(den > 1e-6, num / np.maximum(den, 1e-6), glob).astype(np.float32)
        ratio = cv2.resize(ratio, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_LINEAR)
        d[..., c] = np.where(z, G * ratio, d[..., c]); n += int(z.sum())
    return n


def read_dng(path):
    with tifffile.TiffFile(path) as t:
        pg = t.pages[0]; tg = pg.tags; d = pg.asarray().astype(np.float32)
        tv = lambda name, code: (tg[name] if name in tg else tg[code]).value
        be = tv('BaselineExposure', 50730); be = be[0] / be[1]
        desc = str(tg[270].value) if 270 in tg else ''
        ped = float(desc.split('hdr_ped=')[1].split()[0]) if 'hdr_ped=' in desc else 0.0         # v41: pedestal (noise negatif tersimpan)
        d = (d - ped) / (65535. - ped)
        if ped == 0:
            nz = repair_zero(d)
            if nz: P('DNG lama: %d piksel kanal 0 (noise terpotong) dipulihkan dari warna tetangga' % nz)
        if 'hdr_peak_over_sat=' in desc: be = float(np.log2(float(desc.split('hdr_peak_over_sat=')[1].split()[0])))
        an = tv('AsShotNeutral', 50728); neutral = np.array([an[0] / an[1], an[2] / an[3], an[4] / an[5]])
        c = tv('ColorMatrix1', 50721); cm = (np.array(c[0::2], float) / np.array(c[1::2], float)).reshape(3, 3)
        orient = int(tg[274].value) if 274 in tg else 1
    cam = (d * 2.0 ** be).astype(np.float32)             # linear camera RGB, 1.0 = clip point of the brightest frame
    if 'hdr_shoulder=' in desc:                           # sorotan ditekan saat disimpan (rentang adegan terlalu lebar untuk 16-bit linear): balikkan persis
        x0, T = [float(v) for v in desc.split('hdr_shoulder=')[1].split()[0].split(',')]
        M = cmax(cam); big = M > x0; fct = np.ones_like(M); fct[big] = (x0 + T * np.expm1((M[big] - x0) / T)) / M[big]
        cam *= fct[..., None]; del M, big, fct
    k = {6: -1, 3: 2, 8: 1}.get(orient, 0)
    if k: cam = np.ascontiguousarray(np.rot90(cam, k=k))   # upright
    return cam, neutral, cm


def read_extra(path):
    """v24: forward matrix (opsional) dan penanda lens shading sudah diterapkan"""
    with tifffile.TiffFile(path) as t:
        tg = t.pages[0].tags
        v = tg[50964].value if 50964 in tg else None
        fm = (np.array(v[0::2], float) / np.array(v[1::2], float)).reshape(3, 3).astype(np.float32) if v is not None else None
        return fm, 270 in tg and 'hdr_lsc=1' in str(tg[270].value)


def apply_vig(cam, p, off=(0, 0), full=None):
    """koreksi vignette (lensa ultrawide): gain radial 1 + vig*(r^2 / r^4), r = 1 di sudut gambar PENUH; plus koreksi warna sudut.
    `off` / `full` = posisi jendela dan ukuran gambar penuh (W, H), supaya jendela 100% dan gambar simpan sama."""
    if _S.get('lsc'): p = dict(p, vig=max(p['vig'] - 0.6, 0.0))        # peta kamera sudah mengoreksi: 0,6 pertama (nilai preset) tidak digandakan
    if p['vig'] == 0 and p['vig_g'] == 0 and p['vig_b'] == 0: return cam
    h, w = cam.shape[:2]; W, H = full or (w, h); d = 0.5 * float(np.hypot(W, H)); s = p['vig_shape']
    x2 = ((np.arange(w, dtype=np.float32) + off[0] - W / 2) / d) ** 2
    out = np.empty_like(cam)
    for r0 in range(0, h, 400):
        r1 = min(h, r0 + 400); y2 = ((np.arange(r0, r1, dtype=np.float32) + off[1] - H / 2) / d) ** 2
        r2 = y2[:, None] + x2[None, :]
        g = 1 + p['vig'] * (0.5 * (1 - s) * r2 + 0.5 * (1 + s) * r2 * r2)
        out[r0:r1, :, 0] = cam[r0:r1, :, 0] * g * (1 + 0.2 * p['vig_b'] * r2)
        out[r0:r1, :, 1] = cam[r0:r1, :, 1] * g * (1 - 0.3 * p['vig_g'] * r2)
        out[r0:r1, :, 2] = cam[r0:r1, :, 2] * g * (1 - 0.2 * p['vig_b'] * r2)
    return out


def estimate_neutral(cam, neutral):
    """v37: netral dari isi gambar. Kandidat = piksel terang (tidak clip) yang warnanya dekat netral kamera (jendela +-30%),
    dibobot terang^2 agar benda putih / langit mendung dominan. Hasil dibatasi +-22% dari netral kamera. None bila kandidat sedikit."""
    x = cv2.resize(cam, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).reshape(-1, 3)
    g = x[:, 1]; top = np.percentile(g, 99.0)
    ok = (g > np.percentile(g, 50)) & (g <= top) & (g > 0.004)
    rg = x[:, 0] / np.maximum(g, 1e-6) / (neutral[0] / neutral[1]); bg = x[:, 2] / np.maximum(g, 1e-6) / (neutral[2] / neutral[1])
    ok &= (rg > 0.72) & (rg < 1.3) & (bg > 0.75) & (bg < 1.3)
    if ok.sum() < 0.01 * len(g): return None
    w = (g[ok] / max(float(top), 1e-6)) ** 2
    r = float(np.clip(np.sum(w * rg[ok]) / w.sum(), 0.78, 1.22)); b = float(np.clip(np.sum(w * bg[ok]) / w.sum(), 0.78, 1.22))
    return np.array([neutral[0] * r, neutral[1], neutral[2] * b])


def cam_to_lin(cam, p, off=(0, 0), full=None):
    """camera RGB -> linear sRGB; suhu / tint bekerja pada white balance kamera (sebelum matriks warna).
    Warna jenuh di luar gamut sRGB (komponen negatif, mis. bunga magenta) TIDAK dipotong per kanal: chroma diturunkan menuju abu-abu dengan
    luminans yang sama, secukupnya agar kanal terkecil tepat 0. Hasilnya kontinu, gradasi luminansnya utuh dan hue tidak melenceng."""
    cam = apply_vig(cam, p, off, full)
    neutral, cm = _S['neutral'], _S['cm']
    est = _S.get('awb')
    if est is not None and p['awb'] > 0: neutral = neutral ** (1 - p['awb']) * est ** p['awb']
    gains = np.array([2 ** (0.45 * p['temp']), 2 ** (-0.3 * p['tint']), 2 ** (-0.45 * p['temp'])])
    if _S.get('fm') is not None:                                             # forward matrix -> XYZ D50 -> Bradford D65 -> sRGB
        lin = ((cam * gains / neutral) @ (X2S @ BRAD @ _S['fm']).T).astype(np.float32)
    else:
        d65n = cm @ D65; d65n = d65n / d65n[1]
        lin = ((((cam * gains / neutral) * d65n) @ np.linalg.inv(cm).T) @ X2S.T).astype(np.float32)
    Y = np.maximum(lum(lin), 0)[..., None]; mn = cmin(lin)[..., None]
    k = np.where(mn < 0, Y / np.maximum(Y - mn, 1e-9), 1.0).astype(np.float32)
    return np.maximum(Y + k * (lin - Y), 0).astype(np.float32)


def _ai_apply(x, p):
    """v23: restorasi AI offline (tile) bila model dimuat; gagal -> kembali (x, False) dan pipeline deterministik berjalan"""
    try:
        import ai_tiles as A, time
        r = A.ensure()
        if r is None: return x, False
        ys = np.clip(lum(x[::8, ::8]), 1e-6, None); sc = float(0.2 / max(float(np.median(ys)), 1e-5))        # eksposur dinormalkan seperti gambar tampil, agar sesuai domain latihan model
        t0 = time.time()
        y = A.restore(x, r, p['ai'], to_model=lambda t: A.enc(np.clip(t * sc, 0, 1)), from_model=lambda e: A.dec(e) / sc,
                      progress=lambda d, n: P('AI: tile %d/%d' % (d, n)))
        hi = sstep((cmax(x * sc) - 0.85) / 0.15)[..., None]                                            # sorotan > 1 tidak dilihat model: pertahankan aslinya
        y = y * (1 - hi) + x * hi
        P('AI restorasi: %.1f s, model %s, kekuatan %.2f, tile %d' % (time.time() - t0, r.name, p['ai'], r.tile))
        return y.astype(np.float32), True
    except Exception as e:
        try: A.STATE['err'] = str(e)[:200]; A.STATE['runner'] = None
        except Exception: pass
        P('AI gagal (%s): memakai pemrosesan deterministik' % (str(e)[:160],)); return x, False


def nlm_h(u8):
    """v25: kekuatan NLM mengikuti noise yang benar-benar ada (bidang datar), bukan tetapan: ISO tinggi butuh h lebih besar"""
    f = u8.astype(np.float32); hp = f - cv2.GaussianBlur(f, (0, 0), 1.0)
    v = cv2.boxFilter(hp * hp, -1, (9, 9))[::6, ::6]; m = f[::6, ::6]
    v = v[(m > 4) & (m < 250)]
    sig = float(np.sqrt(max(float(np.percentile(v, 30)), 0.0))) / 0.85 if v.size > 100 else 0.0
    return float(np.clip(0.7 * sig, 3.0, 12.0))


def denoise(x, p):
    """luma non-local-means in a variance-stabilised domain (dark areas only) + chroma smoothing. v23: AI (opsional) lebih dulu, NLM diperlemah"""
    if p.get('ai', 0) > 0.01:
        x, used = _ai_apply(x, p)
        if used: p = dict(p, denoise=p['denoise'] * (1 - 0.7 * min(p['ai'], 1.0)))
    Y = np.clip(lum(x), 0, None).astype(np.float32)
    if p['denoise'] > 0.01:
        z = 2.0 * np.sqrt(Y * 960. + 0.375)
        u8 = np.clip(z * 4.0, 0, 255).astype(np.uint8)
        d8 = cv2.fastNlMeansDenoising(u8, None, h=p['denoise'] * nlm_h(u8), templateWindowSize=5, searchWindowSize=15)
        Yd = np.clip(((d8.astype(np.float32) / 8.0) ** 2 - 0.375) / 960., 0, None)
        w = 1 - sstep((Y - 0.6) / 0.5); Yn = Yd * w + Y * (1 - w)
    else:
        Yn = Y
    ratio = x / np.maximum(Y, 1e-4)[..., None]
    sg = 3.0 + 2.0 * max(p['cdenoise'] - 1.0, 0.0)
    rs = cv2.GaussianBlur(x, (0, 0), sg) / np.maximum(cv2.GaussianBlur(Y, (0, 0), sg), 1e-4)[..., None]
    cd = max(p['cdenoise'], 0.05)                                                   # denoise warna: makin besar = jangkauan terang dan radius makin lebar (malam)
    wc = np.clip(Y / (0.02 * cd ** 2), 0, 1)[..., None]
    if cd > 1.0:                                                                     # area sangat gelap: warna diambil dari rata-rata wilayah lebar (bercak warna hilang)
        s2 = 10.0 + 4.0 * (cd - 1.0)
        rs2 = cv2.GaussianBlur(x, (0, 0), s2) / np.maximum(cv2.GaussianBlur(Y, (0, 0), s2), 1e-4)[..., None]
        wv = np.clip(Y / (0.006 * cd ** 2), 0, 1)[..., None]
        rs = rs * wv + rs2 * (1 - wv)
    return ((ratio * wc + rs * (1 - wc)) * Yn[..., None]).astype(np.float32)


# ------------------------------------------------------------------ tone / finishing / colour
def tonemap(x, p, G, r=None):
    """Durand-style base/detail tone mapping. Missing entries of G are measured on this image (the proxy) and stored."""
    # v35: di area nyaris hitam warna = noise -> ditarik ke abu-abu (ambang pada satuan clip frame paling terang)
    yl_ = np.maximum(cv2.GaussianBlur(lum(x).astype(np.float32), (0, 0), 3.0), 0)
    wc_ = (0.2 + 0.8 * sstep((yl_ - 0.002) / 0.012))[..., None].astype(np.float32)
    g_ = lum(x)[..., None]; x = (g_ + (x - g_) * wc_).astype(np.float32)
    Y = np.clip(lum(x), 1e-5, None).astype(np.float32)
    if 's' not in G: G['s'] = DEFAULTS['key'] / float(np.median(Y))          # tone decisions never depend on the brightness slider
    x = x * G['s']; Y = Y * G['s']
    L = np.log2(Y); r = r or max(8, int(0.02 * max(L.shape)))
    base = guided(L, L, r, 0.35 ** 2); det = L - base
    if 'piv' not in G:
        lo, hi = np.percentile(base[::4, ::4], [0.5, 99.5]); G['piv'] = float(np.median(base[::4, ::4]))
        G['c'] = float(np.clip(p['rng'] / max(hi - lo, 1e-3), 0.25, 1.4)); G['range'] = float(hi - lo)
    piv, c = G['piv'], G['c']
    ar = float(np.clip(p['rng_area'], -1, 1))                                 # v21: area kompresi. 0 = seluruh rentang; +1 = hanya sorotan (bayangan terlindungi); -1 = hanya bayangan
    if ar == 0: base2 = piv + (base - piv) * c
    else:
        c_hi = 1 - (1.0 if ar >= 0 else 1 + ar) * (1 - c); c_lo = 1 - (1.0 if ar <= 0 else 1 - ar) * (1 - c)
        sw = sstep((base - piv + 1.0) / 2.0); base2 = piv + (base - piv) * (c_lo + (c_hi - c_lo) * sw)
    dg = 1.0 + 0.25 * sstep((base - (piv - 6)) / 3)
    if 'norm' not in G:                                                       # exposure normalisation measured WITHOUT the shadows/highlights sliders
        G['norm'] = 0.75 / float(np.percentile(np.power(2.0, base2 + dg * det)[::4, ::4], 90))
    base2 = base2 + p['shadows'] * sstep((piv - base + 1.0) / 3.0) - p['highlights'] * sstep((base - piv + 1.0) / 3.0)
    norm = min(G['norm'], 2.0 ** p['gmax'] / G['s'])                          # v35: adegan gelap tidak dipaksa terang (batas EV)
    gk = norm * p['key'] / DEFAULTS['key'] * 2.0 ** p['ev']            # ev = kompensasi EV pusat dari kamera (kecerahan mengikuti eksposur yang dipilih)
    if p['hlp'] > 0:                                                          # v37: sorotan luas (langit) ditekan lembut agar awan tidak putih habis
        if 'h99' not in G: G['h99'] = float(np.percentile((base2 + dg * det)[::4, ::4], 99.3))
        knee = float(np.log2(0.7 / gk)); top = float(np.log2(2.5 / gk)); h99 = G['h99']
        if h99 > top:
            sl = 1 - p['hlp'] * (1 - (top - knee) / (h99 - knee))
            base2 = np.where(base2 > knee, knee + (base2 - knee) * sl, base2)
    Yo = np.power(2.0, base2 + dg * det) * gk
    gm = 2.0 ** p['shlim'] if p['shlim'] < 7.5 else None
    use_nz = p['nvis'] > 0 and 'nz' in _S
    if gm is not None or use_nz:                                           # v19/v23: angkat bayangan dibatasi (a) tetapan stop, (b) hanya sejauh noise belum terlihat (lift alami dari frame terang hasil merge)
        Yr = Y * gk; gr = Yo / np.maximum(Yr, 1e-9)
        gmp = np.full(Y.shape, gm if gm is not None else 1e6, np.float32)
        if use_nz:
            cen, sg, nmax = _S['nz']; s_ = max(nmax / float(max(Y.shape)), 1.0)           # noise putih turun seiring pengecilan gambar (INTER_AREA)
            Yu = np.power(2.0, base) / G['s']                                             # terang lokal pada domain tabel noise
            sig = np.interp(Yu, cen, sg) / s_ * G['s'] * gk                              # sd noise pada domain keluaran untuk gain 1
            gmp = np.minimum(gmp, np.maximum(p['nvis'] / np.maximum(sig, 1e-9), 1.0))
        Yo = Yr * gr / np.power(1 + np.power(gr / gmp, 4.0), 0.25)
    yl = Yo * (1 + Yo / 9.0) / (1 + Yo)
    ratio = x / Y[..., None]; ratio = 1 + (ratio - 1) * 1.12
    return np.clip(enc_s(ratio * yl[..., None]), -0.5, 1.5)                  # tidak dipotong ke 0..1: gamut mapping di akhir (pop)


def defringe(e, strength):
    ycc = cv2.cvtColor(e, cv2.COLOR_RGB2YCrCb); Y = ycc[..., 0]
    g = np.hypot(cv2.Sobel(cv2.GaussianBlur(Y, (0, 0), 1.0), cv2.CV_32F, 1, 0), cv2.Sobel(cv2.GaussianBlur(Y, (0, 0), 1.0), cv2.CV_32F, 0, 1))
    w = sstep(g / 0.25); w = cv2.dilate(w, np.ones((7, 7), np.uint8)); w = cv2.GaussianBlur(w, (0, 0), 2.0)[..., None] * 0.9 * min(strength, 1.0)
    c = ycc[..., 1:].copy()
    for _ in range(2): c = np.stack([cv2.medianBlur(np.ascontiguousarray(c[..., i]), 5) for i in range(2)], -1)
    c = cv2.GaussianBlur(c, (0, 0), 1.2)
    ycc[..., 1:] = ycc[..., 1:] * (1 - w) + c * w
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def noise_floor(Y):
    """v20: lantai noise piksel-ke-piksel sebagai fungsi tingkat terang lokal, diukur dari gambar itu sendiri (berlaku di preview, 100%, simpan).
    Residu high-pass -> varians lokal per tile -> per kelompok terang ambil persentil 20 (tile datar = lantai noise, tekstur tidak ikut)."""
    hp = Y - cv2.GaussianBlur(Y, (0, 0), 1.2)
    v = np.maximum(cv2.boxFilter(hp * hp, -1, (15, 15))[::12, ::12].ravel(), 0.0); m = cv2.boxFilter(Y, -1, (15, 15))[::12, ::12].ravel()      # v41: pembulatan bisa memberi nilai sedikit negatif -> sqrt = NaN -> piksel hitam
    qs = np.quantile(m, np.linspace(0, 1, 9)); idx = np.clip(np.searchsorted(qs, m, side='right') - 1, 0, 7)
    cen, sg = [], []
    for b in range(8):
        sel = idx == b
        if sel.sum() > 30: cen.append(float(m[sel].mean())); sg.append(float(np.sqrt(np.percentile(v[sel], 20)) / 0.9))
    if len(cen) < 2: return np.array([0.0, 1.0]), np.array([0.01, 0.01])
    return np.array(cen), np.maximum.accumulate(np.array(sg))


def core(d, tau):
    """detail yang sebesar noise tidak dikuatkan; detail nyata (> ~2x noise) tetap utuh. Menghilangkan bintik hitam/putih akibat clarity, tekstur, ketajaman"""
    return d * sstep((np.abs(d) - 0.5 * tau) / np.maximum(1.5 * tau, 1e-6))


def finish(e, p, G, H=None, sharpen=False):
    ycc = cv2.cvtColor(e, cv2.COLOR_RGB2YCrCb); Y = np.clip(ycc[..., 0], 0, 1)
    if 'bp' not in G: G['bp'] = float(np.percentile(Y[::4, ::4], 0.3)) * 0.9
    bp = G['bp'] + 0.10 * p['blackpt']; Y = np.clip((Y - bp) / (1 - bp), 0, 1)                             # de-fog: black point
    H = H or max(Y.shape)
    w = 1.0; tau = None
    if p['nprot'] > 0 and (p['clarity'] != 0 or p['texture'] != 0 or (sharpen and p['sharp'] > 0)):
        cen, sg = noise_floor(Y); s0 = max(1, int(max(Y.shape) / 300))
        ll = cv2.resize(cv2.GaussianBlur(cv2.resize(Y, None, fx=1.0 / s0, fy=1.0 / s0, interpolation=cv2.INTER_AREA), (0, 0), 2.0), (Y.shape[1], Y.shape[0]), interpolation=cv2.INTER_LINEAR)
        tau = (1.6 * p['nprot'] * np.interp(ll, cen, sg)).astype(np.float32)                # ambang detail per piksel, mengikuti tingkat terang lokal
    if p['prot'] > 0 and (p['dehaze'] > 0.001 or p['clarity'] != 0 or p['texture'] != 0):
        # v13: perlindungan area gelap. Terang lokal diukur pada gambar kecil (skala relatif ukuran gambar penuh -> preview, 100% dan simpan sama),
        # lalu efek dehaze / clarity / tekstur diredam di wilayah gelap (di sana efek itu hanya menghitamkan dan menguatkan noise)
        s = max(1, int(H / 300)); sm = cv2.resize(Y, None, fx=1.0 / s, fy=1.0 / s, interpolation=cv2.INTER_AREA)
        lloc = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 2.0), (Y.shape[1], Y.shape[0]), interpolation=cv2.INTER_LINEAR)
        th = max(p['prot_th'], 0.02)
        w = 1 - min(p['prot'], 1.0) * (1 - sstep((lloc - 0.2 * th) / th))
    if p['dehaze'] > 0.001:                                                                                 # dehaze: kurangi "kabut" lokal (nilai terendah per wilayah)
        s = max(1, int(H / 300)); sm = cv2.resize(Y, None, fx=1.0 / s, fy=1.0 / s, interpolation=cv2.INTER_AREA)
        mn = cv2.GaussianBlur(cv2.erode(sm, np.ones((9, 9), np.uint8)), (0, 0), 6.0)
        mn = cv2.resize(mn, (Y.shape[1], Y.shape[0]), interpolation=cv2.INTER_LINEAR); d = 0.45 * p['dehaze']
        Y = Y + w * (np.clip((Y - d * mn) / np.maximum(1 - d * mn, 0.2), 0, 1) - Y)
    for r, g in ((int(0.012 * H), 0.8 * p['clarity']), (int(0.05 * H), 1.0 * p['clarity']), (max(2, int(0.0035 * H)), 0.9 * p['texture'])):   # clarity (2 skala) + tekstur (halus)
        if g != 0:
            dd = Y - guided(Y, Y, max(r, 2), 0.03 ** 2 if r > 0.004 * H else 0.02 ** 2)
            if tau is not None: dd = core(dd, tau * (1.0 if r <= 0.004 * H else 0.5))
            Y = np.clip(Y + g * w * dd, 0, 1)
    cr, cb = ycc[..., 1] - 0.5, ycc[..., 2] - 0.5
    sat = 1.06 * p['sat'] * (1 + 0.15 * p['dehaze'])
    if p['vibrance'] > 0: sat = sat * (1 + p['vibrance'] * (1 - np.clip(np.hypot(cr, cb) / 0.15, 0, 1)))   # vibrance: mostly the dull colours
    ycc[..., 1], ycc[..., 2] = 0.5 + cr * sat, 0.5 + cb * sat
    Y = np.clip(Y + (0.12 + p['midtone']) * Y * (1 - Y), 0, 1)                                              # midtone lift
    if p['contrast'] != 0: Y = np.clip(Y + p['contrast'] * 1.0 * (sstep(Y) - Y), 0, 1)                    # S-curve
    if p['depth'] != 0: Y = np.clip(Y * np.maximum(1 - p['depth'] * 0.5 * (1 - sstep(Y / 0.6)), 0.15), 0, 1)             # kedalaman: bagian gelap-menengah lebih dalam
    Y = Y * (0.85 + 0.15 * sstep(Y / 0.2))                                                                   # smooth, slightly darker toe
    if sharpen and p['sharp'] > 0:
        gd = np.clip(Y / 0.15, 0, 1); b1 = cv2.GaussianBlur(Y, (0, 0), 1.1); b2 = cv2.GaussianBlur(Y, (0, 0), 3.0)
        d1 = Y - b1; d2 = b1 - b2
        if tau is not None: d1 = core(d1, 0.4 * tau); d2 = core(d2, 0.24 * tau)
        Ys = Y + gd * p['sharp'] * (0.9 * d1 + 0.35 * d2)                                                    # edge sharpening, guarded in the dark, noise-cored
        k3 = np.ones((3, 3), np.uint8); lo = cv2.erode(Y, k3); hi = cv2.dilate(Y, k3); m3 = 0.12 * (hi - lo)
        Y = np.clip(np.clip(Ys, lo - m3, hi + m3), 0, 1)                                                     # v25: anti-halo, tidak melampaui tetangga 3x3
    ycc[..., 0] = Y
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)                                                            # TIDAK dipotong: gamut mapping di pop()


def hue_w(h, c, s): d = np.abs((h - c + 180) % 360 - 180); return np.exp(-0.5 * (d / s) ** 2)


def band_weights(h):
    """bobot hue 8 warna (jumlah <= 1, halus), dipakai color mixer"""
    g = [np.exp(-0.5 * (np.abs((h - BAND_HUE[i] + 180) % 360 - 180) / BAND_SIG[i]) ** 2) for i in range(8)]
    tot = sum(g); cover = np.clip(tot, 0, 1); tot = np.maximum(tot, 1e-6)
    return [gi / tot * cover for gi in g]


def _pop_block(e, p, G, full, smooth=True):
    L, a, b = rgb2lab(e)
    gb = (lambda x, sg: cv2.GaussianBlur(x, (0, 0), sg)) if smooth else (lambda x, sg: x)          # smooth=False: per piksel murni (LUT)
    if full and p['cdenoise'] > 0.01:                                                    # denoise chroma, tepi mengikuti terang
        r = 3 if p['cdenoise'] <= 1 else 5; k = min(p['cdenoise'], 1.0) * 0.85; g = L / 100.
        a = a * (1 - k) + guided(g, a, r, 0.03 ** 2) * k; b = b * (1 - k) + guided(g, b, r, 0.03 ** 2) * k
    if p['nmag'] > 0 and smooth:                                                          # v20: derau warna (magenta/hijau) di area gelap: a*, b* dihaluskan lebar dengan panduan terang (tepi terjaga)
        wd = 1 - sstep((L - 10) / 40.0)
        if wd.max() > 0.02:
            nm_ = float(np.clip(p['nmag'], 0, 2)); r_ = int(6 + 4 * nm_) if full else int(3 + 2 * nm_); gL = L / 100.
            am = cv2.medianBlur(np.ascontiguousarray(a, dtype=np.float32), 5); bm = cv2.medianBlur(np.ascontiguousarray(b, dtype=np.float32), 5)      # bintik warna tunggal (impuls) dipotong ke median sekitar
            tc = 3.0 + 3.0 * (2.0 - nm_)
            a = a - wd * (a - (am + np.clip(a - am, -tc, tc))); b = b - wd * (b - (bm + np.clip(b - bm, -tc, tc)))
            a_l = guided(gL, a, r_, 0.02 ** 2); b_l = guided(gL, b, r_, 0.02 ** 2)
            k_ = np.clip(0.5 * nm_, 0, 0.95) * wd
            a = a * (1 - k_) + a_l * k_; b = b * (1 - k_) + b_l * k_
            a = np.where(a > 0, a * (1 - 0.25 * nm_ * wd * (1 - sstep((np.abs(a_l) - 8) / 10))), a)      # magenta yang tidak didukung wilayah sekitarnya diredam
    if 'k' not in G:
        C = np.hypot(a, b); mid = (L > 25) & (L < 85) & (C > 2); G['k'] = float(np.clip(np.median(C[mid]) / 9.0, 0.3, 1.0)) if mid.any() else 1.0
    k = G['k']
    a_s = gb(a, 2.0); b_s = gb(b, 2.0); Cs = np.hypot(a_s, b_s); Ls = gb(L, 2.0)
    hs = (np.degrees(np.arctan2(b_s, a_s)) + 360) % 360
    gate = sstep((Cs - 9 * k) / (9 * k)) * sstep((Ls - 22) / 14) * (1 - sstep((Cs - 48 * k) / (22 * k)))
    wg = hue_w(hs, 130, 26) * gate
    wr = np.clip(hue_w(hs, 28, 16) + hue_w(hs, 345, 16), 0, 1) * sstep((Cs - 16 * k) / (10 * k)) * sstep((Ls - 30) / 14) * (1 - sstep((Cs - 55 * k) / (20 * k)))
    ws = hue_w(hs, 205, 22) * sstep((Cs - 6 * k) / (6 * k)) * sstep((Ls - 60) / 20)
    boost = p['pop'] * (0.45 * wg * p['pop_green'] + 0.30 * wr * p['pop_red'] + 0.30 * ws * p['pop_sky'])
    scale = 1 + gb(boost, 1.0) * (0.5 + 0.5 * sstep((Ls - 10) / 22))      # hanya BOOST yang diredam di gelap (dulu seluruh chroma ikut turun)
    if p['depth'] != 0: scale = scale * (1 + p['depth'] * 0.7 * (1 - sstep(Ls / 60)) * sstep(Ls / 6))   # warna gelap-menengah lebih pekat
    dh = 0.0; ds = 0.0; dl = 0.0
    mixing = any(p['mx_%s_%s' % (bn, c)] != 0 for bn in BANDS for c in 'hslg')
    if mixing or p['hue_l'] != 0:
        wC = sstep(Cs / 6.0); W = band_weights(hs); t = np.clip((Ls - 45) / 40, -1, 1)           # t: -1 gelap ... +1 terang
        for i, bn in enumerate(BANDS):
            g_i = p['hue_l'] + p['mx_%s_g' % bn]                                                 # gradasi: slider global + per warna
            dh = dh + W[i] * (30.0 * p['mx_%s_h' % bn] + BAND_DIR[i] * 22.0 * g_i * t)
            ds = ds + W[i] * p['mx_%s_s' % bn]; dl = dl + W[i] * (22.0 * p['mx_%s_l' % bn])
        dh = dh * wC; ds = ds * wC; dl = dl * wC
        scale = scale * np.clip(1 + ds * 0.9, 0, None)
        th = np.radians(dh); ct, st = np.cos(th), np.sin(th)
        a, b = a * ct - b * st, a * st + b * ct
        L = L + dl
    a, b = a * scale, b * scale
    a, b, L = grade(L, a, b, p, gb)
    return lab2rgb_gm(np.clip(L, 0, 100), a, b)


def tone_weights(L, p):
    """bobot bayangan / tengah / sorotan (jumlah = 1) dari terang Lab. cg_bal menggeser titik tengah, cg_blend lebar peralihan."""
    Lb = 50.0 + 25.0 * p['cg_bal']; B = 8.0 + 40.0 * p['cg_blend']
    ws = 1 - sstep((L - (Lb - B)) / B); wh = sstep((L - Lb) / B)
    return ws, np.clip(1 - ws - wh, 0, 1), wh


def grade(L, a, b, p, gb):
    """v21: color grading 3 arah (roda), titik putih, area gelap. Semua di ruang Lab per piksel (kroma / terang), sebelum pemetaan gamut."""
    wheels = any(p['cg%s_%s' % (r, c)] != 0 for r in 'smh' for c in 'slx')
    dark = p['dk_val'] != 0 or p['dk_sat'] != 0
    white = p['wp_lvl'] != 0 or p['wp_tint'] != 0 or p['wp_sat'] != 0
    if not (wheels or dark or white): return a, b, L
    Lw = gb(L, 1.5)                                                               # bobot dari terang yang sedikit dihaluskan (tidak ikut noise)
    if wheels:
        ws, wm, wh = tone_weights(Lw, p)
        for r, w in (('s', ws), ('m', wm), ('h', wh)):
            sx = p['cg%s_x' % r]
            if sx != 0: k = 1 + w * sx; a = a * k; b = b * k                         # saturasi rentang itu
            st = p['cg%s_s' % r]
            if st != 0:                                                              # tint: geser kroma ke arah hue roda
                th = np.radians(p['cg%s_h' % r]); a = a + w * st * 35.0 * np.cos(th); b = b + w * st * 35.0 * np.sin(th)
            ll = p['cg%s_l' % r]
            if ll != 0: L = L + w * ll * 18.0                                        # luminance rentang itu
    if dark:
        th0 = p['dk_th']; f = 1.0 + 29.0 * p['dk_edge']                              # dk_th = terang Lab batas area gelap; dk_edge = kelembutan tepi (0 = tegas / clipping)
        f = max(f, 0.45 * abs(p['dk_val']) * th0 * sstep(p['dk_edge'] / 0.3))        # tepi minimal agar urutan terang-gelap tidak terbalik (kecuali tepi tegas yang disengaja)
        wd = 1 - sstep((Lw - (th0 - f)) / (2 * f))
        if p['dk_sat'] != 0: k = 1 + wd * p['dk_sat']; a = a * k; b = b * k           # saturasi area gelap
        if p['dk_val'] != 0: L = L * (1 - 0.5 * p['dk_val'] * wd)                    # kepekatan nilai: + lebih pekat, - lebih terang
    if white:
        lthr = 88.0 - 38.0 * p['wp_rng']; ww = sstep((Lw - lthr) / max(100.0 - lthr, 1.0))   # wp_rng = seberapa jauh ke bawah dari putih area ini
        if p['wp_tint'] != 0: b = b + ww * p['wp_tint'] * 28.0                        # kiri = kebiruan, kanan = kekuningan
        if p['wp_sat'] != 0: k = 1 + ww * p['wp_sat'] * 2.0; a = a * k; b = b * k     # saturasi khusus area titik putih (juga menguatkan tint-nya)
        if p['wp_lvl'] != 0: L = L + ww * p['wp_lvl'] * 15.0                          # titik putih: naikkan / turunkan area paling terang
    return a, b, L


def pop(e, p, G, full=False):
    """warna selektif + color mixer + gamut mapping. Gambar penuh diproses per strip (hemat memori)."""
    H = e.shape[0]; step = 800 if full else H; m = 16 if full else 0
    out = np.empty(e.shape, np.float32)
    for r0 in range(0, H, step):
        r1 = min(H, r0 + step); s0 = max(0, r0 - m); s1 = min(H, r1 + m)
        out[r0:r1] = _pop_block(e[s0:s1], p, G, full)[r0 - s0:r0 - s0 + (r1 - r0)]
    return out


def render_img(x, p, G, full=False, r=None, H=None):
    """x: linear sRGB, upright. full=False: proxy (no defringe/sharpening: they only make sense at pixel level)"""
    e = tonemap(x, p, G, r=r)
    if full and p['defringe'] > 0: e = defringe(e, p['defringe'])
    e = finish(e, p, G, H=H, sharpen=full)
    return pop(e, p, G, full)


def write_jpg(e, out, q=92, dither=False):
    e = np.nan_to_num(e, nan=0.0, posinf=1.0, neginf=0.0)                       # v41: jaring pengaman: NaN tidak boleh jadi piksel hitam acak
    if dither: e = np.clip(e + (np.random.default_rng(0).random(e.shape, dtype=np.float32) - 0.5) / 255., 0, 1)
    cv2.imwrite(out, cv2.cvtColor((np.clip(e, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])


# ------------------------------------------------------------------ session API
def open_dng(path, scale=1.0):
    cam, neutral, cm = read_dng(path)
    if scale < 0.999: cam = cv2.resize(cam, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)       # kamera: "hasil cepat" setengah resolusi
    sc = PROXY / max(cam.shape[:2])
    fm, lsc = read_extra(path)
    with tifffile.TiffFile(path) as t_: isp_ = 'hdr_srgb=1' in str(t_.pages[0].tags[270].value if 270 in t_.pages[0].tags else '')   # v42: hasil YUV sudah WB dari ISP
    est = None if isp_ else estimate_neutral(cv2.resize(cam, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), neutral)
    if est is not None: P('WB otomatis: netral kamera R %.3f B %.3f -> dari gambar R %.3f B %.3f' % (neutral[0], neutral[2], est[0], est[2]))
    _GC.clear(); _S.clear(); _S.update(awb=est, fm=fm, lsc=lsc, cam=cam, neutral=neutral, cm=cm, proxy=cv2.resize(cam, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA))
    try:                                                                                # v23: tabel noise pada resolusi asli (σ vs terang), dipakai batas angkat bayangan yang sadar noise
        h_, w_ = cam.shape[:2]; cy, cx = h_ // 2, w_ // 2; crop = cam[max(cy - 640, 0):cy + 640, max(cx - 640, 0):cx + 640]
        yl = np.clip(lum(cam_to_lin(crop, DEFAULTS)), 0, None).astype(np.float32); cen, sg = noise_floor(yl / max(float(np.percentile(yl, 99.5)), 1e-6))
        top = max(float(np.percentile(yl, 99.5)), 1e-6); _S['nz'] = (cen * top, sg * top, float(max(cam.shape[:2])))
    except Exception as e_: P('tabel noise gagal: %r' % (e_,))
    P('studio: %dx%d px loaded, preview %dx%d' % (cam.shape[1], cam.shape[0], _S['proxy'].shape[1], _S['proxy'].shape[0]))
    d = cam[::8, ::8]; mx = cmax(d)
    P('diag: opencv %s numpy %s | max-kanal p1 %.5f p50 %.4f p99 %.3f maks %.1f | piksel < 0.002: %.0f%%' % (cv2.__version__, np.__version__, np.percentile(mx, 1), np.percentile(mx, 50), np.percentile(mx, 99), mx.max(), 100 * float((mx < 0.002).mean())))


_GC = {}


def close():
    """lepaskan sesi (memori) setelah kamera selesai memproses satu foto"""
    _GC.clear(); _S.clear()


def _globals(p):
    """statistik tampilan, diukur sekali di proxy dengan semua slider netral (hanya kompresi rentang dan WB yang mengubahnya)"""
    key = (round(p['rng'], 3), round(p['temp'], 3), round(p['tint'], 3), round(p['rng_area'], 3))
    if key not in _GC:
        pn = dict(DEFAULTS); pn.update(rng=p['rng'], temp=p['temp'], tint=p['tint'], rng_area=p['rng_area'])
        G = {}; render_img(cam_to_lin(_S['proxy'], pn), pn, G, full=False); _GC[key] = G
    return _GC[key]


def _proxy(p):
    G = _globals(p)
    return render_img(cam_to_lin(_S['proxy'], p), p, G, full=False), G


def preview(js, out):
    p = params(js); e, G = _proxy(p); write_jpg(e, out, 90); return json.dumps(dict(G, w=e.shape[1], h=e.shape[0]))


def crop(js, fx, fy, out, size=900, margin=96):
    p = params(js); G = _globals(p)
    cam = _S['cam']; Hh, Ww = cam.shape[:2]
    x0 = int(np.clip(int(fx * Ww) - size // 2, 0, max(Ww - size, 0))); y0 = int(np.clip(int(fy * Hh) - size // 2, 0, max(Hh - size, 0)))
    X0, Y0, X1, Y1 = max(0, x0 - margin), max(0, y0 - margin), min(Ww, x0 + size + margin), min(Hh, y0 + size + margin)
    x = denoise(cam_to_lin(cam[Y0:Y1, X0:X1], p, off=(X0, Y0), full=(Ww, Hh)), p)
    e = render_img(x, p, G, full=True, r=max(8, int(0.02 * max(Hh, Ww))), H=max(Hh, Ww))
    e = e[y0 - Y0:y0 - Y0 + min(size, Hh), x0 - X0:x0 - X0 + min(size, Ww)]
    write_jpg(e, out, 95)


def save(js, out):
    p = params(js); G = _globals(p)
    x = denoise(cam_to_lin(_S['cam'], p), p)
    e = render_img(x, p, G, full=True)
    write_jpg(e, out, 95, dither=True)
    Yf = lum(e); P('done: p1 %.3f median %.3f p99 %.3f' % tuple(np.percentile(Yf[::4, ::4], [1, 50, 99])))


def auto_wb():
    """rough gray-world estimate on the mid-tones of the proxy -> suggested temperature / tint slider values"""
    p = dict(DEFAULTS); x = cam_to_lin(_S['proxy'], p); Y = lum(x); Ym = np.median(Y)
    m = (Y > 0.4 * Ym) & (Y < 3 * Ym)
    R, Gc, B = [float(x[..., i][m].mean()) for i in range(3)]
    sR, sB = Gc / R, Gc / B
    t = float(np.clip(np.log2(sR / sB) / 0.9, -1, 1)); ti = float(np.clip(0.5 * np.log2(sR * sB) / 0.3, -1, 1))
    return json.dumps(dict(temp=round(t, 2), tint=round(ti, 2)))


# ------------------------------------------------------------------ LUT viewfinder (v18)
def make_lut(js, out, n=33):
    """LUT 3D n^3 (uint8 RGB, urutan: B paling lambat, R paling cepat) untuk viewfinder: gambar pratinjau kamera (sRGB dari ISP) ->
    tampilan preset. Hanya bagian GLOBAL preset (kecerahan, bayangan/highlight, kompresi rentang, WB, kontras, kurva, saturasi,
    pop, color mixer, gradasi, kedalaman). Efek lokal (clarity, tekstur, dehaze, ketajaman, denoise, vignette) tidak bisa masuk LUT."""
    p = params(js)
    g = np.linspace(0, 1, n, dtype=np.float32); B, Gg, R = np.meshgrid(g, g, g, indexing='ij')
    e = np.ascontiguousarray(np.stack([R, Gg, B], -1).reshape(n * n, n, 3))
    lin = dec_s(e) * np.array([2 ** (0.45 * p['temp']), 2 ** (-0.3 * p['tint']), 2 ** (-0.45 * p['temp'])], np.float32)
    lin = lin * (p['key'] / DEFAULTS['key']) * 2.0 ** p['ev']
    Y = np.maximum(lum(lin), 1e-5); L = np.log2(Y); piv = np.log2(0.18)
    cf = (p['rng'] / DEFAULTS['rng']) ** 0.5; ar = float(np.clip(p['rng_area'], -1, 1))
    c_hi = 1 - (1.0 if ar >= 0 else 1 + ar) * (1 - cf); c_lo = 1 - (1.0 if ar <= 0 else 1 - ar) * (1 - cf)
    L2 = piv + (L - piv) * (c_lo + (c_hi - c_lo) * sstep((L - piv + 1.0) / 2.0))
    L2 = L2 + p['shadows'] * sstep((piv - L2 + 1.0) / 3.0) - p['highlights'] * sstep((L2 - piv + 1.0) / 3.0)
    ratio = 1 + (lin / Y[..., None] - 1) * 1.12                                  # tonemap() menaikkan kroma 12% sebelum dienkode
    lin = ratio * np.power(2.0, L2)[..., None]
    e2 = np.clip(enc_s(lin), -0.5, 1.5).astype(np.float32)
    q = dict(p); q.update(clarity=0.0, texture=0.0, dehaze=0.0, sharp=0.0)
    G = {'bp': 0.0, 'k': 0.7}
    e3 = finish(e2, q, G, H=n * n, sharpen=False)
    e4 = _pop_block(np.ascontiguousarray(e3, dtype=np.float32), q, G, False, smooth=False)
    np.clip(e4 * 255 + 0.5, 0, 255).astype(np.uint8).tofile(out)
