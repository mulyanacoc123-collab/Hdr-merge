"""fastmerge.py v34: merge bergaya HDR+ langsung di mosaik RAW. Tiap frame diselaraskan pada citra setengah resolusi, empat bidang CFA
digeser sendiri-sendiri, ditimbang per piksel (noise, gerakan, clip, ketajaman), lalu demosaic HANYA SEKALI. Tanpa berkas sementara."""
import numpy as np, cv2, os, gc
from concurrent.futures import ThreadPoolExecutor
import wave_b, gpu
from fast3 import cmax, cmin, cmean

POS = ((0, 0), (0, 1), (1, 0), (1, 1))


def sstep(t):
    t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def merge(load, files, expo, ref, ab, shp, SAT, demosaic, log):
    n = len(files); E = np.asarray(expo, np.float32)

    def planes(i):
        a = load(i); h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
        return np.stack([a[y:h:2, x:w:2] for y, x in POS], -1)

    def gray8(p, i):
        g = np.clip(cmean(p) / (E[i] * SAT), 0, 1) ** (1 / 2.2)
        return cv2.GaussianBlur((g * 255).astype(np.float32), (0, 0), 1.0).astype(np.uint8)

    P0 = planes(ref); h, w = P0.shape[:2]
    r_norm = P0 / E[ref]; r_gray = cmean(r_norm); r_img = gray8(P0, ref)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    k3 = np.ones((3, 3), np.uint8)
    clipw = lambda p: cv2.erode((1 - sstep((cmax(p) / SAT - 0.85) / 0.12)).astype(np.float32), k3)
    ref_ok = clipw(P0)
    mid = np.maximum(sstep((cv2.GaussianBlur(r_gray * E[ref] / SAT, (0, 0), 2.0) - 0.04) / 0.16), 1 - ref_ok).astype(np.float32)
    # tekstur acuan: frame yang goyang (lembut) hanya dikurangi bobotnya di sini, di area rata ia tetap membantu meredam noise
    g = cv2.GaussianBlur(r_img.astype(np.float32), (0, 0), 1.0)
    tex = cv2.GaussianBlur(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), (0, 0), 4.0)
    tex = sstep((tex / (float(np.percentile(tex[::8, ::8], 30)) + 4.0) - 1.5) / 2.0).astype(np.float32)
    var_of = lambda i, gray: (ab[i][0] * np.clip(gray * E[i], 0, None) + ab[i][1]) / E[i] ** 2
    r_var = var_of(ref, r_gray)

    num = np.zeros((h, w, 4), np.float32); den = np.zeros((h, w), np.float32); single = None
    dark = int(np.argmin(E))
    order = [ref] + [i for i in range(n) if i != ref]

    def work(i):
        """satu frame: selaraskan ke acuan, hitung bobot. Dapat berjalan paralel (OpenCV / numpy melepas GIL); mengembalikan (x, wt)"""
        if i == ref: return r_norm, ref_ok / r_var
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)           # satu objek per pekerja (tidak aman-thread bila dibagi)
        p = planes(i)
        mx, my, how = wave_b.align_maps(r_img, gray8(p, i), dis)
        remap = lambda a, border=cv2.BORDER_REFLECT, v=0: cv2.remap(a, mx, my, cv2.INTER_CUBIC if a.ndim == 3 else cv2.INTER_LINEAR, borderMode=border, borderValue=v)
        x = remap(p) / E[i]
        ok = remap(clipw(p), cv2.BORDER_CONSTANT, 0)
        gray = cmean(x)
        var = var_of(i, np.maximum(gray, 0))
        d = cv2.boxFilter(gray - r_gray, -1, (5, 5))
        tol = 9.0 * (var + r_var) / 20.0 + (0.03 * np.maximum(r_gray, 0)) ** 2 + 1e-6
        rob = 1.0 / (1.0 + (d * d / tol) ** 2)
        rob += (1 - ref_ok) * (1 - rob)                                     # acuan clip: tidak bisa menilai gerakan
        wt = ok * rob.astype(np.float32) / var
        if E[i] < 0.7 * E[ref]: wt *= mid
        sharp = 1.0
        if shp[i] is not None and shp[ref] is not None:
            sharp = float(np.clip((shp[i] / shp[ref]) ** 4, 0.1, 1.0))
            if sharp < 1: wt *= 1 - tex * (1 - sharp)
        mag = np.hypot(mx - xx, my - yy)
        log('  frame %d/%d: geser rata %.1f px, bobot gerak %.2f, ketajaman %.2f (%s)' % (i + 1, n, 2 * mag.mean(), float(rob.mean()), sharp, how))
        return x, wt

    nw = max(1, min(gpu.workers(), n - 1))
    with ThreadPoolExecutor(max_workers=nw) as ex:
        futs = {i: ex.submit(work, i) for i in order}
        for i in order:                                                     # akumulasi berurutan -> hasil sama persis dengan satu pekerja
            x, wt = futs.pop(i).result()
            if i == dark: single = x.copy()
            num += x * wt[..., None]; den += wt
            del x, wt
            gc.collect()
    dead = den < 1e-9
    out = num / np.maximum(den, 1e-9)[..., None]
    out[dead] = single[dead]
    del num, r_norm, P0, single; gc.collect()
    mosaic = np.empty((2 * h, 2 * w), np.float32)
    for c, (y, x) in enumerate(POS): mosaic[y::2, x::2] = out[..., c]
    del out
    s = max(1.0, float(mosaic.max()) / 60000.0)                                 # rentang sangat lebar: jaga agar tidak terpotong di 16-bit
    rgb = demosaic(mosaic / s) * np.float32(s)
    var_map = cv2.resize(np.where(dead, 1e5, 1.0 / np.maximum(den, 1e-9)).astype(np.float32), (2 * w, 2 * h), interpolation=cv2.INTER_LINEAR)
    return rgb, var_map
