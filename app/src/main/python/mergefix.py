"""mergefix.py v32: denoise sadar-SNR pada hasil merge SEBELUM dipotong ke 16-bit (saat noise negatif masih utuh).
Dipasang dengan membungkus hdr_merge_linear.shoulder_pack, yang dipanggil hdr_merge tepat sebelum DNG ditulis.
Guided filter berpemandu luma + eps = (k * sigma noise terukur)^2: bidang rata dihaluskan kuat, tepi/tekstur di atas noise tetap."""
import numpy as np, cv2, os, json

STEP = 400
PAD = 12


def _gf(I, p, r, eps):
    k = (2 * r + 1, 2 * r + 1); f = lambda a: cv2.boxFilter(a, -1, k, borderType=cv2.BORDER_REFLECT)
    mI, mp = f(I), f(p); a = (f(I * p) - mI * mp) / (f(I * I) - mI * mI + eps); b = mp - a * mI
    return f(a) * I + f(b)


def noise_curves(m, nb=8):
    """sigma noise tiap kanal sebagai fungsi tingkat terang lokal: (pusat_bin, sigma[3, nb]), dari bidang datar (persentil 25 varians)"""
    H = m.shape[0]; cen = []; var = []
    for c in range(3):
        x = m[::2, ::2, c]; lv = cv2.GaussianBlur(x, (0, 0), 3.0); hp = x - cv2.GaussianBlur(x, (0, 0), 1.2)
        v = cv2.boxFilter(hp * hp, -1, (9, 9))[::4, ::4].ravel(); l = lv[::4, ::4].ravel()
        qs = np.quantile(l, np.linspace(0, 1, nb + 1)); idx = np.clip(np.searchsorted(qs, l, side='right') - 1, 0, nb - 1)
        cc, ss = [], []
        for b in range(nb):
            s = idx == b
            if s.sum() > 50: cc.append(float(l[s].mean())); ss.append(float(np.sqrt(np.percentile(v[s], 25)) / 0.8))
        cen.append(np.array(cc)); var.append(np.maximum.accumulate(np.array(ss)))
    return cen, var


def strength():
    """kekuatan dari files/sem.json (kunci 'mf'): 0 = mati, 0.6 lembut, 1.0 normal, 1.5 kuat"""
    try:
        with open(os.path.join(os.environ.get('HOME', '.'), 'sem.json')) as f: return float(json.load(f).get('mf', 1.0))
    except Exception:
        return 1.0


def denoise(m, strength=1.0):
    """m: (H,W,3) float32 kamera RGB (negatif masih ada), diubah di tempat. Kembalikan teks ringkasan."""
    H, W = m.shape[:2]
    cen, sg = noise_curves(m)
    before = [float(s[len(s) // 2]) for s in sg]
    for r0 in range(0, H, STEP):
        r1 = min(H, r0 + STEP); s0 = max(0, r0 - PAD); s1 = min(H, r1 + PAD)
        x = m[s0:s1].copy()
        Y = x[..., 0] * 0.25 + x[..., 1] * 0.55 + x[..., 2] * 0.20
        guide = cv2.GaussianBlur(Y, (0, 0), 1.0)
        Q = np.empty_like(x); sg_c = []; lv_c = []
        for c, (r, k) in enumerate(((5, 2.2), (3, 1.6), (5, 2.2))):                 # R dan B lebih noise: jendela lebih besar
            lv = cv2.GaussianBlur(x[..., c], (0, 0), 3.0)
            sig = np.interp(lv, cen[c], sg[c]).astype(np.float32)
            Q[..., c] = _gf(guide, x[..., c], r, (strength * k * sig) ** 2)
            sg_c.append(sig); lv_c.append(lv)
        # SNR luma lokal: tinggi -> hasil guided apa adanya; rendah -> luma dihaluskan lebih lebar dan WARNA diambil dari rasio skala lebar
        sY = np.sqrt(0.25 ** 2 * sg_c[0] ** 2 + 0.55 ** 2 * sg_c[1] ** 2 + 0.20 ** 2 * sg_c[2] ** 2)
        snr = np.clip(cv2.GaussianBlur(Y, (0, 0), 4.0) / np.maximum(sY, 1e-6) / 3.0, 0, 1)          # 0..1 (1 = SNR >= 3)
        lowS = (1 - snr) ** 1.5
        Yq = Q[..., 0] * 0.25 + Q[..., 1] * 0.55 + Q[..., 2] * 0.20
        Yf = Yq + lowS * (cv2.GaussianBlur(Yq, (0, 0), 3.0) - Yq)
        sw = 8.0 + 16.0 * float(lowS.mean() > 0.3)
        Yw = np.maximum(cv2.GaussianBlur(Y, (0, 0), sw), 1e-3)
        for c in range(3):
            ratio = cv2.GaussianBlur(x[..., c], (0, 0), sw) / Yw
            wide = Yf * np.clip(ratio, 0.05, 20.0)
            q = Q[..., c] * (1 - lowS) + wide * lowS
            m[r0:r1, :, c] = q[r0 - s0:r0 - s0 + (r1 - r0)]
    cen2, sg2 = noise_curves(m)
    after = [float(s[len(s) // 2]) for s in sg2]
    return 'denoise merge (sebelum dipotong 16-bit): sigma noise tengah R/G/B %.1f/%.1f/%.1f -> %.1f/%.1f/%.1f' % (*before, *after)


def install(hm, hl):
    """hm = modul hdr_merge, hl = modul hdr_merge_linear"""
    if getattr(hl, '_mergefix_on', False): return
    hl._mergefix_on = True
    orig = hl.shoulder_pack

    def shoulder_pack(*a, **k):
        try:
            merged = a[0] if a else k.get('merged'); unit = a[1] if len(a) > 1 else k.get('unit', 1.0)
            st = strength()
            if st > 0 and unit > 10 and merged.ndim == 3:            # hanya jalur Bayer (satuan DN); jalur linear 8-bit memakai unit 1.0
                hm.P(denoise(merged, st))
            elif st <= 0: hm.P('denoise merge: dimatikan')
        except Exception as e:
            hm.P('mergefix gagal (%s): dilewati' % str(e)[:160])
        return orig(*a, **k)

    hl.shoulder_pack = shoulder_pack
