"""camera_yuv.py v42: kamera TANPA RAW (mis. Sony XZ2). Frame YUV_420_888 -> sRGB -> linear -> diselaraskan -> digabung -> DNG linear -> Studio.
DNG-nya sudah white balance + warna sRGB dari ISP (matriks = sRGB, netral 1,1,1), jadi Studio tidak mengoreksi WB / vignette lagi.
Keterbatasan: data 8-bit yang sudah diproses ISP, rentang dan noise bayangan tidak sebaik RAW."""
import numpy as np, cv2, tifffile, json, glob, os, gc, time
import wave_b, wave_a, hdr_render, hdr_merge_linear
from fast3 import cmax, cmean

LOG = print


def P(*a):
    LOG(' '.join(str(x) for x in a))


_x = np.arange(256, dtype=np.float32) / 255.0
LUT = np.where(_x <= 0.04045, _x / 12.92, ((_x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def metas(d):
    out = []
    for jf in sorted(glob.glob(os.path.join(d, '*.json'))):
        rf = jf[:-5] + '.raw'
        if os.path.exists(rf):
            with open(jf) as f: m = json.load(f)
            if m.get('format') == 'YUV': out.append((rf, m))
    return out


def _plane(buf, off, size, rs, ps, w, h):
    """ambil bidang h x w dari buffer dengan rowStride / pixelStride; baris terakhir boleh tanpa padding"""
    a = buf[off:off + size]; need = rs * h
    if a.size < need: a = np.concatenate([a, np.zeros(need - a.size, np.uint8)])
    return np.ascontiguousarray(a[:need].reshape(h, rs)[:, :(w - 1) * ps + 1:ps])


def load_rgb(rf, m):
    """berkas = bidang Y, U, V berurutan. BT.601 rentang penuh (JFIF), seperti keluaran kamera Android -> RGB uint8 (tegak belum diputar)"""
    buf = np.fromfile(rf, np.uint8); w, h = int(m['w']), int(m['h']); (yr, yp, yn), (ur, up, un), (vr, vp, vn) = m['planes']
    y = _plane(buf, 0, yn, yr, yp, w, h)
    u = _plane(buf, yn, un, ur, up, w // 2, h // 2); v = _plane(buf, yn + un, vn, vr, vp, w // 2, h // 2)
    u = cv2.resize(u, (w, h), interpolation=cv2.INTER_LINEAR); v = cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(cv2.merge([y, v, u]), cv2.COLOR_YCrCb2RGB)


def merge(burst_dir, out_dng, scale=1.0):
    t0 = time.time(); fr = metas(burst_dir); n = len(fr); assert n >= 2, 'butuh minimal 2 frame'
    srgb = all(m.get('tonemap') == 'srgb' for _, m in fr)

    def u8(i):                                   # frame tetap 8-bit (36 MB per 12 MP); float hanya saat dipakai
        a = load_rgb(*fr[i])
        return cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 0.99 else a

    # ---------- eksposur relatif: metadata, dicocokkan dengan data (kurva nada ISP bisa berbeda dari sRGB) ----------
    q = []; clip = []
    for i in range(n):
        g = LUT[u8(i)[::4, ::4, 1]]; q.append(np.percentile(g, np.arange(30, 91, 5))); clip.append(float((g > 0.95).mean()))
    meta_e = np.array([float(m.get('exp_ns') or 0) * float(m.get('iso') or 0) for _, m in fr])
    if not (meta_e > 0).all(): meta_e = np.array([2.0 ** float(m.get('ev', 0)) for _, m in fr])
    cidx = int(np.argmin([abs(float(m.get('ev', 0))) + 2.0 * clip[i] for i, (_, m) in enumerate(fr)]))
    E = np.ones(n)
    for i in range(n):
        ok = (q[i] > 0.004) & (q[i] < 0.8) & (q[cidx] > 0.004) & (q[cidx] < 0.8)
        rm = meta_e[i] / meta_e[cidx]
        rd = float(np.median(q[i][ok] / q[cidx][ok])) if ok.sum() >= 3 else rm
        E[i] = rd if (not srgb or abs(np.log2(max(rd, 1e-6) / rm)) < 0.3) else rm
    E = (E / E.max()).astype(np.float32)
    P('YUV: %d frame %sx%s | kurva %s | eksposur relatif (stop):' % (n, fr[0][1]['w'], fr[0][1]['h'], 'sRGB' if srgb else 'ISP (diperkirakan)'),
      ', '.join('%+.2f' % np.log2(e) for e in E))

    ref8_ = u8(cidx); h, w = ref8_.shape[:2]; half = (w // 2, h // 2)

    def to_lin(a8, i):                           # sRGB 8-bit -> linear dalam satuan frame tercerah, satu salinan float saja
        x = LUT[a8]; x *= np.float32(1.0 / E[i]); return x

    def gray8(a8, i):
        g = cv2.resize(cv2.cvtColor(a8, cv2.COLOR_RGB2GRAY), half, interpolation=cv2.INTER_AREA)
        t = (np.clip(LUT / E[i], 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)        # samakan eksposur lewat tabel
        return cv2.GaussianBlur(cv2.LUT(g, t), (0, 0), 1.0)

    r8 = gray8(ref8_, cidx)
    k3 = np.ones((5, 5), np.uint8)
    T0, T1 = 237.0, 251.0                        # sRGB 8-bit: mulai / habis dipercaya (dekat clip)

    def clipw(a8):
        mx_ = np.maximum(np.maximum(a8[..., 0], a8[..., 1]), a8[..., 2]).astype(np.float32)
        return cv2.erode(1 - np.clip((mx_ - T0) / (T1 - T0), 0, 1), k3)

    def var_of(i, y):
        v = np.clip(y, 0, None) * np.float32(2e-4 / E[i]); v += np.float32(3e-6 / E[i] ** 2); return v

    ref_ok = clipw(ref8_); r_n = to_lin(ref8_, cidx); del ref8_
    r_y = cmean(r_n); r_var = var_of(cidx, r_y)
    den = ref_ok / r_var; num = r_n * den[..., None]
    dark = int(np.argmin(E)); single = r_n if dark == cidx else None
    del r_n; gc.collect()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    xs = np.arange(w, dtype=np.float32)[None, :]; ys = np.arange(h, dtype=np.float32)[:, None]
    for i in range(n):
        if i == cidx: continue
        a8 = u8(i)
        mx, my, how = wave_b.align_maps(r8, gray8(a8, i), dis)
        # peta setengah resolusi -> penuh
        mx -= np.arange(half[0], dtype=np.float32)[None, :]; my -= np.arange(half[1], dtype=np.float32)[:, None]
        fx = cv2.resize(mx, (w, h), interpolation=cv2.INTER_LINEAR); fx *= w / half[0]; fx += xs
        fy = cv2.resize(my, (w, h), interpolation=cv2.INTER_LINEAR); fy *= h / half[1]; fy += ys
        move = float(np.hypot(fx[::8, ::8] - xs[:, ::8], fy[::8, ::8] - ys[::8]).mean())
        okm = cv2.remap(clipw(a8), fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        a8 = cv2.remap(a8, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT); del fx, fy, mx, my
        x = to_lin(a8, i); del a8
        y = cmean(x); var = var_of(i, y)
        y -= r_y; d = cv2.boxFilter(y, -1, (9, 9)); del y
        tol = var + r_var; tol *= np.float32(9.0 / 20.0); tol += (np.float32(0.04) * r_y) ** 2 + np.float32(1e-7)
        d *= d; d /= tol; del tol
        rob = 1.0 / (1.0 + d * d); del d
        rob += (1 - ref_ok) * (1 - rob)
        mean_rob = float(rob.mean())
        rob *= okm; rob /= var; del okm, var
        P('  frame %d/%d: geser rata %.1f px, bobot gerak %.2f (%s)' % (i + 1, n, move, mean_rob, how))
        if i == dark: single = x.copy()
        den += rob; x *= rob[..., None]; num += x
        del x, rob; gc.collect()
    del r_y, r_var, ref_ok
    dead = den < 1e-9
    num /= np.maximum(den, 1e-9)[..., None]; out = num
    if dead.any(): out[dead] = single[dead]
    del num, single; gc.collect()
    wave_a.chroma_nr(out, np.where(dead, 1.0, 1.0 / np.maximum(den, 1e-9)).astype(np.float32))
    del den; gc.collect()
    _write(out_dng, out, fr[cidx][1])
    P('merge YUV selesai %.1fs' % (time.time() - t0))


def _write(path, merged, m):
    peak = float(np.percentile(cmax(merged), 99.995))
    peak, shoulder = hdr_merge_linear.shoulder_pack(merged, 1.0, peak)
    PED = float(int(np.clip(0.004 * 65535. / peak, 256, 4096)))
    k = (65535. - PED) / peak
    gmed = float(np.median(merged[::4, ::4, 1])) / peak
    be = float(np.clip(np.log2(0.18 / max(gmed, 1e-6)), 0.0, 2.0))
    data = np.clip(merged * k + (PED + 0.5), 0, 65535).astype(np.uint16)
    rat = lambda vals, den=10000: tuple(x for v in vals for x in (int(round(float(v) * den)), den))
    make, model = str(m.get('make', 'Android')), str(m.get('model', 'kamera')); um = make + ' ' + model
    p = int(PED)
    tags = [(50706, 1, 4, (1, 4, 0, 0), True), (50707, 1, 4, (1, 1, 0, 0), True), (50708, 2, len(um) + 1, um, True),
            (271, 2, len(make) + 1, make, True), (272, 2, len(model) + 1, model, True),
            (50721, 10, 9, rat(hdr_render.X2S.ravel()), True), (50778, 3, 1, 21, True), (50728, 5, 3, rat([1, 1, 1]), True),
            (50714, 4, 3, (p, p, p), True), (50717, 4, 3, (65535, 65535, 65535), True),
            (50730, 10, 1, (int(round(be * 100000)), 100000), True), (274, 3, 1, int(m.get('orient', 1)), True)]
    tifffile.imwrite(path, data, photometric=34892, compression=None, extratags=tags, subfiletype=0, planarconfig='contig',
                     description='hdr_peak_over_sat=%.5f hdr_ped=%d hdr_srgb=1 hdr_lsc=1' % (peak, p) + (' hdr_shoulder=%.6f,%.6f' % shoulder if shoulder else ''), metadata=None)
    P('wrote', path, '(%.1f MB)' % (os.path.getsize(path) / 1e6))


def process(burst_dir, out_dng, out_jpg, js, scale=1.0):
    t0 = time.time(); merge(burst_dir, out_dng, scale)
    for rf, _ in metas(burst_dir): os.remove(rf)                     # hemat ruang
    t1 = time.time(); hdr_render.open_dng(out_dng, 1.0); hdr_render.save(js, out_jpg); hdr_render.close()
    P('render JPEG selesai %.1fs | total %.1fs' % (time.time() - t1, time.time() - t0))
