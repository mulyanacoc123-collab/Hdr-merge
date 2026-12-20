"""Wave A (v24): garis vertikal, anti-kabut, lens shading, denoise warna berbasis noise, noise profile, matriks warna menurut suhu warna."""
import numpy as np, cv2
from fast3 import cmax, cmin, cmean

LUMA = (0.3, 0.55, 0.15)
D50 = np.array([0.9642, 1.0, 0.8251])
TEMPS = {1: 5500, 2: 4200, 3: 3200, 4: 5500, 9: 5500, 10: 6500, 11: 7500, 12: 6400, 13: 5000, 14: 4200, 15: 3450,
         17: 2856, 18: 4874, 19: 6774, 20: 5503, 21: 6504, 22: 7504, 23: 5003, 24: 3200}


def sstep(t):
    t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


_RING = np.ones((3, 3), np.uint8); _RING[1, 1] = 0


def dpc(a, iso, sat):
    """v41: koreksi piksel rusak (dingin / panas) pada mosaik RAW (a: float32, black sudah dikurangi, diubah di tempat). Piksel dianggap rusak bila
    lebih rendah dari SEMUA 8 tetangga sewarna (atau lebih tinggi dari semuanya) dengan selisih > ~5 sigma noise: garis tipis / tepi tidak ikut
    (tetangga sepanjang garis ikut tinggi). Diganti median tetangga. Mengembalikan jumlah piksel diperbaiki."""
    n = 0; ai = 1.504 * float(iso) / 1600.0
    for y in (0, 1):
        for x in (0, 1):
            q = np.ascontiguousarray(a[y::2, x::2])
            lo = cv2.erode(q, _RING); hi = cv2.dilate(q, _RING); med = cv2.medianBlur(q, 3)
            T = 5.0 * np.sqrt(ai * np.maximum(med, 0) + 3.0) + 4.0
            bad = (q < lo - T) | (q > hi + T)                                         # area jenuh asli: tetangga ikut tinggi -> tidak ditandai
            c = int(bad.sum())
            if c: q[bad] = med[bad]; a[y::2, x::2] = q; n += c
    return n


def destripe(a, sat, cache=None, key=None):
    """a: mosaik float (black sudah dikurangi), diubah di tempat. Offset per kolom tiap bidang CFA, diukur di piksel gelap datar.
    Hanya diterapkan bila polanya sama di paruh atas dan bawah (ciri sensor, bukan noise). Kembalikan amplitudo terbesar (DN)."""
    amp = 0.0
    for y in (0, 1):
        for x in (0, 1):
            q = a[y::2, x::2]; h, w = q.shape
            if h < 400 or w < 64: continue
            if cache is not None and (key, y, x) in cache:                         # v39: pembacaan kedua frame yang sama memakai offset tersimpan
                off_c, amp_c = cache[(key, y, x)]
                if off_c is not None: q -= off_c[None, :]; amp = max(amp, amp_c)
                continue
            if cache is not None: cache[(key, y, x)] = (None, 0.0)
            L = cv2.blur(q, (8, 1), anchor=(7, 0)); L = np.concatenate([L[:, :1], L[:, :-1]], 1)     # rata-rata 8 tetangga kiri
            R = cv2.blur(q, (8, 1), anchor=(0, 0)); R = np.concatenate([R[:, 1:], R[:, -1:]], 1)      # dan 8 tetangga kanan
            base = (L + R) / 2; hp = q - base; dark = base < 0.15 * sat
            if dark.sum() < 50000: continue
            sig = 1.4826 * float(np.median(np.abs(hp[dark][::7]))) + 1e-3
            m = dark & (np.abs(hp) < 3 * sig) & (np.abs(L - R) < 2 * sig)     # tepi adegan tidak ikut diukur
            m[:, :8] = False; m[:, -8:] = False
            offs, cnts = [], []
            for r in (slice(0, h // 2), slice(h // 2, h)):
                c = m[r].sum(0); offs.append((hp[r] * m[r]).sum(0) / np.maximum(c, 1)); cnts.append(c)
            ok = (cnts[0] >= 150) & (cnts[1] >= 150)
            if ok.sum() < 64: continue
            if np.std(offs[0][ok]) < 1e-6 or np.std(offs[1][ok]) < 1e-6: continue
            if np.corrcoef(offs[0][ok], offs[1][ok])[0, 1] < 0.5: continue
            c = cnts[0] + cnts[1]; off = (offs[0] * cnts[0] + offs[1] * cnts[1]) / np.maximum(c, 1)
            off[c < 300] = 0
            var_err = sig ** 2 / max(float(np.median(c[ok])), 1.0); var_off = float(np.var(off[ok]))
            if var_off < 2.25 * var_err: continue
            off = np.clip(off * max(0.0, 1 - var_err / var_off), -min(3 * sig, 8.0), min(3 * sig, 8.0))
            q -= off.astype(np.float32)[None, :]
            amp_i = float(np.percentile(np.abs(off), 98)); amp = max(amp, amp_i)
            if cache is not None: cache[(key, y, x)] = (off.astype(np.float32), amp_i)
    return amp


def veil_weights(mm, expo, ref, sat):
    """Bobot anti-kabut untuk frame yang LEBIH TERANG dari acuan: bila di skala lebar (>16 px) frame itu konsisten lebih terang
    daripada acuan (blur/bloom/cahaya menyebar), bobotnya diturunkan di wilayah itu. mm: daftar (H,W,3) dalam satuan frame tercerah."""
    H, W = mm[0].shape[:2]; size = (max(W // 8, 1), max(H // 8, 1))

    def small(i):
        y = np.empty((H, W), np.float32)
        for r0 in range(0, H, 400):
            x = np.asarray(mm[i][r0:r0 + 400], np.float32); y[r0:r0 + 400] = x[..., 0] * LUMA[0] + x[..., 1] * LUMA[1] + x[..., 2] * LUMA[2]
        return cv2.resize(y, size, interpolation=cv2.INTER_AREA)

    out = {}; bright = [i for i in range(len(mm)) if expo[i] > 1.3 * expo[ref]]
    if not bright: return out
    s_ref = small(ref); ref_ok = s_ref * expo[ref] < 0.85 * sat
    for i in bright:
        ex = cv2.GaussianBlur((small(i) - s_ref) * ref_ok, (0, 0), 2.0)
        tol = cv2.GaussianBlur(0.015 * np.clip(s_ref, 0, None) + 0.2 / expo[ref], (0, 0), 2.0)
        over = np.clip(ex - tol, 0, None) / tol
        w = 1.0 / (1.0 + over ** 4)
        w = cv2.GaussianBlur(cv2.erode(w.astype(np.float32), np.ones((3, 3), np.uint8)), (0, 0), 1.0)
        out[i] = cv2.resize(w, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float16)
    return out


def chroma_nr(rgb, var, strength=1.0, step=400, pad=8):
    """Filter Lee pada warna (kanal - luma) memakai varians noise per piksel. Luma tidak berubah. Di tempat."""
    H = rgb.shape[0]; k = (7, 7); prev = None
    for r0 in range(0, H, step):
        r1 = min(H, r0 + step); s0 = max(0, r0 - pad); s1 = min(H, r1 + pad)
        x = rgb[s0:s1].copy()
        if prev is not None: x[:r0 - s0] = prev[-(r0 - s0):]                  # konteks atas memakai data asli, bukan hasil filter
        prev = rgb[max(r0, r1 - pad):r1].copy()
        Y = x[..., 0] * LUMA[0] + x[..., 1] * LUMA[1] + x[..., 2] * LUMA[2]
        n = strength * cv2.boxFilter(var[s0:s1], -1, k)
        D = np.empty_like(x)
        for c in range(3):
            d = x[..., c] - Y; m = cv2.boxFilter(d, -1, k); v = np.clip(cv2.boxFilter(d * d, -1, k) - m * m, 0, None)
            D[..., c] = m + np.clip(v - n, 0, None) / np.maximum(np.maximum(v, n), 1e-9) * (d - m)
        D -= (D[..., 0] * LUMA[0] + D[..., 1] * LUMA[1] + D[..., 2] * LUMA[2])[..., None]
        rgb[r0:r1] = (Y[..., None] + D)[r0 - s0:r1 - s0]


def apply_shading(rgb, lsc, clip_level, step=400):
    """lsc: dict cols, rows, g (baris, kolom, [R, Ge, Go, B]). Titik peta pertama/terakhir = tepi gambar. Di tempat.
    Sorotan yang clip di semua frame memakai gain rata-rata agar tidak berubah warna."""
    g = np.array(lsc['g'], np.float32).reshape(int(lsc['rows']), int(lsc['cols']), 4)
    g3 = np.dstack([g[..., 0], (g[..., 1] + g[..., 2]) / 2, g[..., 3]])
    H, W = rgb.shape[:2]
    mx = np.tile((np.arange(W, dtype=np.float32) * (g3.shape[1] - 1) / max(W - 1, 1)), (step, 1))
    for r0 in range(0, H, step):
        r1 = min(H, r0 + step)
        my = np.tile((np.arange(r0, r1, dtype=np.float32) * (g3.shape[0] - 1) / max(H - 1, 1))[:, None], (1, W))
        gm = cv2.remap(g3, mx[:r1 - r0], my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        band = rgb[r0:r1]
        t = sstep((cmax(band) / clip_level - 0.85) / 0.12)[..., None]
        gm = gm + t * (gm.mean(-1, keepdims=True) - gm)
        band *= gm
    return float(g3.max())


def noise_ab(m, bl, binned):
    """SENSOR_NOISE_PROFILE (var = S*x + O, x 0..1) -> (a, b) dalam DN: var = a*x + b. None bila tidak ada / tidak masuk akal."""
    prof = m.get('noise')
    if not prof or len(prof) != 4: return None
    dy, dx = {0: (0, 0), 1: (0, 1), 2: (1, 0), 3: (1, 1)}.get(int(m.get('cfa', 0)), (0, 0))
    p = np.roll(np.array(prof, float).reshape(2, 2, 2), (-dy, -dx), (0, 1))          # urutan posisi CFA -> RGGB
    S, O = (p[0, 1] + p[1, 0]) / 2
    rng = float(m['white']) - float(np.mean(bl)); n = 4.0 if binned else 1.0
    a, b = S * rng / n, O * rng * rng / n
    model = 1.504 * float(m['iso']) / 1600. / n
    if not (np.isfinite(a) and np.isfinite(b) and 0.05 * model <= a <= 20 * model and -0.01 <= b < 500): return None
    return float(a), float(max(b, 0.05))


def color_matrices(m, neutral):
    """interpolasi ColorMatrix (dan ForwardMatrix) menurut suhu warna (cara DNG, bobot linear dalam 1/T).
    Kembalikan (cm 9 angka, fm 9 angka atau None, suhu atau None)."""
    arr = lambda k: np.array(m[k], float).reshape(3, 3) if m.get(k) else None
    c1, c2, f1, f2 = arr('cm1'), arr('cm2'), arr('fm1'), arr('fm2')
    if c1 is None: return list(m['cm']), None, None
    T1 = TEMPS.get(int(m.get('il1', 0))); T2 = TEMPS.get(int(m.get('il2', 0)))
    g, cct = 1.0, None
    if c2 is not None and T1 and T2 and T1 != T2:
        cct = 5000.0
        for _ in range(12):
            g = float(np.clip((1 / cct - 1 / T2) / (1 / T1 - 1 / T2), 0, 1))
            XYZ = np.linalg.solve(g * c1 + (1 - g) * c2, np.asarray(neutral, float))
            x, y = XYZ[:2] / XYZ.sum(); n = (x - 0.3320) / (0.1858 - y)
            cct = float(np.clip(449 * n ** 3 + 3525 * n ** 2 + 6823.3 * n + 5520.33, 2000, 12000))
        g = float(np.clip((1 / cct - 1 / T2) / (1 / T1 - 1 / T2), 0, 1))
        cm = g * c1 + (1 - g) * c2
    else:                                                        # suhu iluminan tidak diketahui: pakai matriks lama
        return list(m['cm']), None, None
    fm = None
    if f1 is not None:
        f = g * f1 + (1 - g) * f2 if f2 is not None else f1
        if np.abs(f.sum(1) - D50).max() < 0.06: fm = f.ravel().tolist()
    return cm.ravel().tolist(), fm, cct
