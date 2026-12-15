"""fixes.py v32: perbaikan di dalam hdr_render tanpa mengubah berkasnya (fungsi diganti saat install)."""
import numpy as np, cv2

R = None


def sstep(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def deq(zq, z, r=8, eps=0.02):
    """de-kuantisasi: hasil NLM 8-bit (anak tangga 0,25 di domain z) dipasangkan secara linear-lokal ke z yang dihaluskan (float),
    sehingga gradasi mulus kembali; batas koreksi +-1 langkah agar detail NLM tidak hilang"""
    zg = cv2.GaussianBlur(z, (0, 0), 1.2)
    f = R.guided(zg, zq, r, eps)
    return np.clip(f, zq - 0.25, zq + 0.25)


def denoise(x, p):
    """sama dengan hdr_render.denoise v25, tetapi luma NLM tidak lagi berkuantisasi kasar di bayangan (penyebab posterisasi)"""
    if p.get('ai', 0) > 0.01:
        x, used = R._ai_apply(x, p)
        if used: p = dict(p, denoise=p['denoise'] * (1 - 0.7 * min(p['ai'], 1.0)))
    Y = np.clip(R.lum(x), 0, None).astype(np.float32)
    if p['denoise'] > 0.01:
        z = 2.0 * np.sqrt(Y * 960. + 0.375)
        u8 = np.clip(z * 4.0 + np.float32(0.5), 0, 255).astype(np.uint8)
        d8 = cv2.fastNlMeansDenoising(u8, None, h=p['denoise'] * R.nlm_h(u8), templateWindowSize=5, searchWindowSize=15)
        zf = deq(d8.astype(np.float32) / 4.0, z)
        Yd = np.clip((zf * zf / 4.0 - 0.375) / 960., 0, None)
        w = 1 - sstep((Y - 0.6) / 0.5); Yn = Yd * w + Y * (1 - w)
    else:
        Yn = Y
    ratio = x / np.maximum(Y, 1e-4)[..., None]
    sg = 3.0 + 2.0 * max(p['cdenoise'] - 1.0, 0.0)
    rs = cv2.GaussianBlur(x, (0, 0), sg) / np.maximum(cv2.GaussianBlur(Y, (0, 0), sg), 1e-4)[..., None]
    cd = max(p['cdenoise'], 0.05)
    wc = np.clip(Y / (0.02 * cd ** 2), 0, 1)[..., None]
    if cd > 1.0:
        s2 = 10.0 + 4.0 * (cd - 1.0)
        rs2 = cv2.GaussianBlur(x, (0, 0), s2) / np.maximum(cv2.GaussianBlur(Y, (0, 0), s2), 1e-4)[..., None]
        wv = np.clip(Y / (0.006 * cd ** 2), 0, 1)[..., None]
        rs = rs * wv + rs2 * (1 - wv)
    return ((ratio * wc + rs * (1 - wc)) * Yn[..., None]).astype(np.float32)


def install(mod):
    global R
    R = mod
    if getattr(mod, '_fixes_on', False): return
    mod._fixes_on = True
    mod.denoise = denoise
