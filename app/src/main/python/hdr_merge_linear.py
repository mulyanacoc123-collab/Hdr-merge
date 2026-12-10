"""Merge bracket dari DNG LINEAR hasil konversi YUV (mis. Sony): 8-bit yang di-linearkan, dengan kurva nada ISP yang tidak diketahui.
Debevec-Malik: kurva respons g(kode) dan rasio eksposur antar frame diestimasi dari bracket itu sendiri (tanpa metadata eksposur),
lalu frame digabung di domain log dengan bobot 1/(g')^2. Frame diasumsikan sudah sejajar (tripod / disandarkan); geseran kecil dikoreksi."""
import numpy as np, cv2, tifffile, os, time
from hdr_merge import tagval

LOG = print


def P(*a):
    LOG(' '.join(str(x) for x in a))


def _dec(z): return np.where(z <= 0.04045, z / 12.92, ((z + 0.055) / 1.055) ** 2.4)
LEV = _dec(np.arange(256) / 255.) * 65535.                     # nilai linear tiap kode 8-bit (level yang muncul di file)
_MID = (LEV[:-1] + LEV[1:]) / 2
ZMIN, ZMAX = 3, 250
ZTOE = 4                                                        # kode di bawah ini tidak membawa informasi (hancur ke hitam): dianggap sama dengan ZTOE
STEP = 256


def to_code(a): return np.searchsorted(_MID, a).astype(np.uint8)


def _hat(z):
    z = np.asarray(z, float); return np.clip(np.where(z <= 127, (z - ZMIN) / (127. - ZMIN), (ZMAX - z) / (ZMAX - 127.)), 0, 1)


def estimate(Zs, ref, lam=30.0):
    """Zs: (N, K) kode G sampel piksel di K frame. Hasil: g[256] (ln irradians, g[60]=ln(LEV[60]/65535)), dt[K] (ln rasio eksposur, dt[ref]=0)"""
    N, K = Zs.shape; rows = []; cols = []; vals = []; rhs = []; r = 0; nU = 256 + N + K
    def add(ci, vi, b):
        nonlocal r
        for c, v in zip(ci, vi): rows.append(r); cols.append(c); vals.append(v)
        rhs.append(b); r += 1
    for i in range(N):
        for j in range(K):
            z = int(Zs[i, j]); w = float(_hat(z))
            if w <= 0: continue
            ci = [z, 256 + i] + ([256 + N + j] if j != ref else []); vi = [w, -w] + ([-w] if j != ref else [])
            add(ci, vi, 0.0)
    for z in range(1, 255):
        w = lam * float(_hat(z)) ** 0.5 + 1e-3; add([z - 1, z, z + 1], [w, -2 * w, w], 0.0)
    z0 = 60; add([z0], [100.0], 100.0 * np.log(LEV[z0] / 65535.))                       # penentu satuan
    for z in range(30, 81, 5):                                                          # bagian bawah-menengah kurva ~ linear (ISP tidak menekannya): mengunci skala,
        if z != z0: add([z, z0], [8.0, -8.0], 8.0 * (np.log(LEV[z]) - np.log(LEV[z0])))  # tanpa ini solusi "g datar, eksposur sama" memenuhi semua persamaan
    for j in range(K):
        if j == ref: add([256 + N + j], [100.0], 0.0)
    A = np.zeros((r, nU), np.float64); A[rows, cols] = vals
    x = np.linalg.lstsq(A, np.array(rhs), rcond=None)[0]
    return x[:256], x[256 + N:256 + N + K]


def shoulder_pack(merged, unit=1.0, peak=None):
    """Bila rentang adegan terlalu lebar untuk DNG 16-bit linear (piksel median < 400 level -> bayangan berundak / berwarna), sorotan di atas lutut ditekan
    secara logaritmik dengan rasio kanal dijaga (in-place). `unit` = nilai clip frame paling terang. Studio membalik tekanan ini persis (tag hdr_shoulder).
    Hasil: (puncak baru, (x0, T) atau None)."""
    xp = float(np.percentile(merged.max(-1), 99.995)) if peak is None else float(peak)
    pk = xp / unit; mG = float(np.median(merged[::4, ::4, 1])) / unit
    if mG * (65535. / pk) >= 400.0 or pk <= 1.5: return xp, None
    ymax = max(65535. * mG / 400., 1.25); x0 = min(0.6, 0.5 * ymax); lo, hi = 1e-3, 50.0
    for _ in range(60):
        T = 0.5 * (lo + hi); y = x0 + T * np.log1p((pk - x0) / T); lo, hi = (T, hi) if y < ymax else (lo, T)
    T = 0.5 * (lo + hi); M = merged.max(-1) / unit; big = M > x0; fct = np.ones_like(M); fct[big] = (x0 + T * np.log1p((M[big] - x0) / T)) / M[big]
    merged *= fct[..., None]; del M, big, fct
    P('rentang adegan %.1f stop: sorotan ditekan (lutut %.2f, tinggi akhir %.2f) agar bayangan tetap punya presisi 16-bit' % (np.log2(pk / max(mG, 1e-9)), x0, ymax))
    return ymax * unit, (x0, T)


def merge(files, out_dng):
    t0 = time.time(); mm = [tifffile.memmap(f) for f in files]; K = len(files)
    H, W = mm[0].shape[:2]
    with tifffile.TiffFile(files[0]) as t:
        tg = t.pages[0].tags
        cm = tuple(tagval(tg, 'ColorMatrix1')); orient = int(tagval(tg, 'Orientation', 1))
        an = tagval(tg, 'AsShotNeutral'); neutral = np.array([an[0] / an[1], an[2] / an[3], an[4] / an[5]])
        make, model = str(tagval(tg, 'Make', 'Sony')), str(tagval(tg, 'Model', ''))
    P('%d frame linear (%dx%d), data 8-bit' % (K, W, H))
    # --- gambar kecil per frame: median, dan pemeriksaan "adegan sama"
    sm = [cv2.resize(np.asarray(m[::4, ::4, 1]).astype(np.float32), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) for m in mm]
    med = np.array([float(np.median(to_code(s))) for s in sm])
    lg = np.stack([np.log2(s + 40.).ravel() for s in sm]); C = np.corrcoef(lg)
    anchor = int(np.argmax((C > 0.6).sum(1)))                                             # adegan yang dimiliki paling banyak frame
    keep = [i for i in range(K) if C[anchor, i] > 0.6]
    for i in range(K):
        if i not in keep: P('frame DIKELUARKAN (adegan berbeda, korelasi %.2f): %s' % (C[anchor, i], os.path.basename(files[i])))
    ref = min(keep, key=lambda i: abs(med[i] - 128))
    files = [files[i] for i in keep]; mm = [mm[i] for i in keep]; sm = [sm[i] for i in keep]; med = med[keep]; ref = keep.index(ref); K = len(keep)
    if K < 2: raise ValueError('butuh minimal 2 frame dari adegan yang sama')
    # --- geseran global (tripod): koreksi bila > 0.3 px
    shifts = []
    base = cv2.GaussianBlur(np.clip(sm[ref] / np.percentile(sm[ref], 99.5), 0, 1) ** 0.5, (0, 0), 1.0); win = cv2.createHanningWindow(base.shape[::-1], cv2.CV_32F)
    for s in sm:
        cur = cv2.GaussianBlur(np.clip(s / np.percentile(s, 99.5), 0, 1) ** 0.5, (0, 0), 1.0)
        (dx, dy), _ = cv2.phaseCorrelate(base, cur, win); shifts.append((4.0 * dx, 4.0 * dy))
    mx = max(np.hypot(*s) for s in shifts); P('geseran maksimum antar frame: %.2f px%s' % (mx, '' if mx < 3 else '  (PERINGATAN: frame bergeser, mode ini mengasumsikan kamera diam)'))
    # --- sampel piksel untuk estimasi kurva respons
    rng = np.random.default_rng(0); ys = rng.integers(8, H - 8, 40000); xs = rng.integers(8, W - 8, 40000)
    Zall = np.stack([to_code(np.asarray(m[ys, xs, 1])) for m in mm], 1)
    order = np.argsort(Zall.astype(float).mean(1)); pick = order[np.linspace(0, len(order) - 1, 900).astype(int)]
    g, dt = estimate(Zall[pick], ref)
    P('rasio eksposur (stop, relatif frame acuan):', ', '.join('%+.2f' % (d / np.log(2)) for d in dt))
    gp = np.gradient(np.convolve(np.pad(g, 3, mode='edge'), np.ones(7) / 7, 'same')[3:-3]); gp = np.maximum(gp, 1e-3)
    wt = _hat(np.arange(256)) / (gp ** 2); wt = wt / wt.max()
    gs = np.maximum.accumulate(g)                                                           # kurva harus monoton
    sat_unit = np.exp(gs[ZMAX] - dt.max())                                                  # 1.0 = batas clip frame paling terang
    merged = np.zeros((H, W, 3), np.float32)
    for r0 in range(0, H, STEP):
        r1 = min(H, r0 + STEP)
        Z = np.stack([to_code(np.asarray(m[r0:r1])) for m in mm])                           # (K,h,W,3)
        zm = Z.astype(np.float32).mean(-1); zx = Z.max(-1)
        w = wt[np.clip(np.rint(zm).astype(int), 0, 255)] * np.clip((ZMAX - zx.astype(np.float32)) / 8., 0, 1)       # satu bobot per piksel untuk R, G, B
        Zc = np.maximum(Z, ZTOE)                                                            # kode 0..3 = bayangan hancur: lantai rata, bukan nilai ekstrapolasi (sumber warna neon)
        ws = w.sum(0); lnE = (w[..., None] * (gs[Zc] - dt[:, None, None, None])).sum(0) / np.maximum(ws, 1e-9)[..., None]
        d = ws < 1e-9; dk = int(np.argmin(dt))
        if d.any(): lnE[d] = gs[Zc[dk]][d] - dt[dk]
        zb = np.where(zx < ZMAX - 8, zm, 0).max(0)                                          # kode terbaik yang tersedia untuk piksel ini (frame terang yang belum clip)
        al = np.clip((zb - 3.0) / 9.0, 0, 1)[..., None]                                     # makin dekat ke lantai, warna makin tidak bisa dipercaya (kuantisasi 8-bit)
        lg_ = lnE.mean(-1, keepdims=True); lnE = lg_ + al * (lnE - lg_)
        merged[r0:r1] = np.exp(lnE) / sat_unit
    peak, shoulder = shoulder_pack(merged, 1.0)
    c = max(peak, 1.0); k = 65535. / peak
    P('headroom sorotan: %.2f stop di atas clip frame paling terang' % np.log2(c))
    gmed = float(np.median(merged[::4, ::4, 1])) / peak
    be_ev = float(np.clip(np.log2(0.22 / max(gmed, 1e-6)), 0.0, 3.5 if shoulder else np.log2(max(c, 1.0)) + 1.0)); P('kecerahan bawaan: BaselineExposure %+.2f EV' % be_ev)
    data = np.clip(merged * k + 0.5, 0, 65535).astype(np.uint16)
    rat = lambda vals, den=100000: [x for v in vals for x in (int(round(v * den)), den)]
    mdl = (make + ' ' + model).encode()
    tags = [(50706, 1, 4, (1, 4, 0, 0), True), (50707, 1, 4, (1, 1, 0, 0), True), (50708, 2, len(mdl) + 1, mdl.decode(), True),
            (271, 2, len(make) + 1, make, True), (272, 2, len(model) + 1, model, True), (50721, 10, 9, cm, True), (50778, 3, 1, 21, True),
            (50728, 5, 3, tuple(rat(neutral)), True), (50714, 4, 3, (0, 0, 0), True), (50717, 4, 3, (65535, 65535, 65535), True),
            (50730, 10, 1, (int(round(be_ev * 100000)), 100000), True), (274, 3, 1, orient, True)]
    tifffile.imwrite(out_dng, data, photometric=34892, compression=None, extratags=tags, subfiletype=0, planarconfig='contig',
                     description='hdr_peak_over_sat=%.5f' % c + (' hdr_shoulder=%.6f,%.6f' % shoulder if shoulder else ''), metadata=None)
    P('wrote', out_dng, '(%.1f MB)' % (os.path.getsize(out_dng) / 1e6)); P('selesai dalam %.0fs' % (time.time() - t0))
    return g, dt, gs
