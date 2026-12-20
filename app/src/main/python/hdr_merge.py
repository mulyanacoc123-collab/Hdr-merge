import numpy as np, cv2, tifffile, glob, re, os, sys, json, gc, time, tempfile, shutil
import wave_a, wave_b, fastmerge
from fast3 import cmax, cmin, cmean

LOG = print                       # replaced by pipeline.py: progress lines go to a file that the app shows live


def P(*a):
    LOG(' '.join(str(x) for x in a))


STEP = 200          # strip height for the merge pass
PED = 256.0         # v24: pedestal demosaic, agar noise negatif tidak dipotong (lantai hitam tidak terangkat)


_CODES = {'BlackLevel': 50714, 'WhiteLevel': 50717, 'AsShotNeutral': 50728, 'ColorMatrix1': 50721, 'Orientation': 274, 'Make': 271, 'Model': 272}


def tagval(tags, name, default=None):
    for key in (name, _CODES.get(name)):                       # by name, else by numeric tag code (older tifffile versions)
        try:
            if key is not None and key in tags: return tags[key].value
        except Exception: pass
    return default


def read_meta(f):
    with tifffile.TiffFile(f) as t:
        p = t.pages[0]; tg = p.tags
        bl = tagval(tg, 'BlackLevel', 63)
        bl = np.array(bl if np.ndim(bl) else [bl] * 4, np.float32)
        if bl.size < 4: bl = np.resize(bl, 4)
        an = tagval(tg, 'AsShotNeutral'); an = np.array([an[0] / an[1], an[2] / an[3], an[4] / an[5]])
        m = re.search(r'iso(\d+)', os.path.basename(f))
        fm = tagval(tg, 'ForwardMatrix1'); fm = fm if fm is not None else (tg[50964].value if 50964 in tg else None)
        return dict(bl=bl[:4], white=float(tagval(tg, 'WhiteLevel', 1023)), neutral=an,
                    fm=tuple(fm) if fm is not None else None, cm=tuple(tagval(tg, 'ColorMatrix1')), orient=int(tagval(tg, 'Orientation', 1)),
                    iso=float(m.group(1)) if m else 800.0,
                    make=str(tagval(tg, 'Make', 'OnePlus')), model=str(tagval(tg, 'Model', 'IN2019')))


def load_bayer(f, bl, raw=None):
    a = (tifffile.imread(f) if raw is None else raw).astype(np.float32)
    a[0::2, 0::2] -= bl[0]; a[0::2, 1::2] -= bl[1]; a[1::2, 0::2] -= bl[2]; a[1::2, 1::2] -= bl[3]
    return a


def demosaic(a):
    u = np.clip(a + (PED + 0.5), 0, 65535).astype(np.uint16)
    return cv2.cvtColor(u, cv2.COLOR_BAYER_BG2RGB_EA).astype(np.float32) - np.float32(PED)


def luma(x): return x[..., 0] * 0.3 + x[..., 1] * 0.55 + x[..., 2] * 0.15
def sstep_(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


ROLLOFF = 0.85


def clamp_highlight(m, neutral, clip, step=400):
    """anti-ungu: di dekat clip frame TERGELAP warna tidak bisa dipercaya -> ditarik ke netral kamera. Di tempat."""
    ratio = (neutral / neutral[1]).astype(np.float32)
    for r0 in range(0, m.shape[0], step):
        b = m[r0:r0 + step]
        t = sstep_((cmax(b) / clip - ROLLOFF) / 0.12)[..., None]
        if t.max() <= 0: continue
        g = b[..., 1:2].copy()                                             # v37: hijau dipertahankan (dulu dinaikkan s/d 2x -> rentang palsu)
        b += t * (g * ratio - b)


def neutralize_floor(m, neutral):
    """v33: lantai gelap yang R=G=B di ruang kamera (sisa black level / bias noise) menjadi ungu sesudah white balance.
    Ukur lantai tiap kanal dari daerah tergelap (skala lebar), lalu buang hanya KELEBIHAN R dan B terhadap netral. Di tempat.
    Satuan = DN frame paling terang; batas koreksi 4 DN agar warna bayangan yang nyata tidak hilang."""
    sm = cv2.resize(m, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (0, 0), 2.0)
    y = sm[..., 1]
    dark = y <= float(np.percentile(y, 5))
    if float(np.median(y[dark])) > 12: return                     # tidak ada daerah yang benar-benar gelap
    fl = np.median(sm[dark], 0)
    ex = np.clip(fl - fl[1] * neutral / neutral[1], 0, 4.0).astype(np.float32)
    ex[1] = 0
    if ex.max() < 0.05: return
    ylin = cv2.GaussianBlur(m[..., 1], (0, 0), 3.0)
    w = 1 - sstep_((ylin - 30) / 90)                              # hanya bayangan
    for c in (0, 2): m[..., c] -= ex[c] * w
    P('netralisasi lantai gelap: R -%.2f DN, B -%.2f DN (lantai R/G/B %.2f/%.2f/%.2f)' % (ex[0], ex[2], *fl))


def fast_enabled():
    """files/sem.json kunci "fast": false = pakai merge lama (teliti, lambat)"""
    try:
        with open(os.path.join(os.environ.get('HOME', '.'), 'sem.json')) as f: return bool(json.load(f).get('fast', True))
    except Exception:
        return True


def merge(folder, out_dng, out_tiff=None, out_prev=None):
    """merge every .dng in `folder` into one linear HDR DNG (see the pass 1-3 comments)"""
    files = sorted(glob.glob(os.path.join(folder, '**', '*.dng'), recursive=True))
    n = len(files); assert n >= 2, 'need at least 2 frames'
    with tifffile.TiffFile(files[0]) as _t: _linear = len(_t.pages[0].shape) == 3       # DNG linear (3 kanal, mis. hasil konversi YUV) -> jalur khusus
    if _linear:
        import hdr_merge_linear as HL
        HL.LOG = LOG; HL.merge(files, out_dng); return
    metas = [read_meta(f) for f in files]
    SAT = metas[0]['white'] - float(np.max(metas[0]['bl']))
    t0 = time.time(); P('%d frames' % n)
    side = {}
    try:
        with open(os.path.join(folder, 'wave_a.json')) as fj: side = json.load(fj)
    except Exception: pass
    stripes = {}

    dpc_on = True; dpc_n = {}
    rawc = {}; sc = {}                                                                 # v39: mosaik mentah dibaca sekali (bila muat) + offset garis tersimpan
    keep_raw = n * os.path.getsize(files[0]) < 450e6

    def load(i):
        raw = rawc.get(i)
        if raw is None:
            raw = tifffile.imread(files[i])
            if keep_raw: rawc[i] = raw
        a = load_bayer(files[i], metas[i]['bl'], raw); stripes[i] = wave_a.destripe(a, SAT, sc, i)
        if dpc_on:
            if i not in dpc_n: dpc_n[i] = wave_a.dpc(a, metas[i]['iso'], SAT)
            else: wave_a.dpc(a, metas[i]['iso'], SAT)
        return a

    # ---------- pass 1: exposures ----------
    G, clipfrac = [], []
    for i in range(n):
        a = load(i); g = (a[0::2, 1::2] + a[1::2, 0::2]) / 2
        G.append(g); clipfrac.append(float((g > 0.97 * SAT).mean())); del a
    med = [float(np.median(g)) for g in G]
    order = list(np.argsort(med))                       # dark -> bright
    expo = np.ones(n)                                   # exposure relative to the brightest-sorted frame
    top = order[-1]
    for k in range(n - 2, -1, -1):                      # chain adjacent ratios (robust for wide brackets)
        a, b = order[k], order[k + 1]
        ok = (G[b] > 25) & (G[b] < 0.8 * SAT) & (G[a] > 12) & (G[a] < 0.9 * SAT)
        ex = [re.search(r'iso(\d+)_(\d+)us', os.path.basename(files[j])) for j in (a, b)]
        if all(ex) and all(os.path.basename(files[j]).startswith('cam_') for j in (a, b)):
            # v34: foto kamera: pakai metadata rana x ISO (ukuran per piksel meleset bila HP goyang); distribusi terang hanya koreksi kecil
            meta_r = float(np.prod([float(v) for v in ex[0].groups()]) / np.prod([float(v) for v in ex[1].groups()]))
            qs = np.arange(40, 91, 5); qa = np.percentile(G[a][::4, ::4], qs); qb = np.percentile(G[b][::4, ::4], qs)
            good = (qb > 25) & (qb < 0.8 * SAT) & (qa > 12) & (qa < 0.9 * SAT)
            r_q = float(np.median(qa[good] / qb[good])) if good.sum() >= 3 else meta_r
            ratio = r_q if abs(np.log2(max(r_q, 1e-6) / meta_r)) < 0.15 else meta_r
        elif ok.sum() >= 500: ratio = float(np.median(G[a][ok] / G[b][ok]))
        elif all(ex):
            ratio = float(np.prod([float(v) for v in ex[0].groups()]) / np.prod([float(v) for v in ex[1].groups()]))
            P('frame terlalu gelap untuk diukur: rasio eksposur diambil dari metadata')
        else: ratio = max(med[a], 0.5) / max(med[b], 0.5)
        expo[a] = expo[b] * ratio
    expo /= expo[top]                                   # brightest frame = 1.0
    longest = int(np.argmax(expo))
    ab = [(side.get('noise') or {}).get(os.path.basename(f_)) or (1.504 * m['iso'] / 1600., 0.4) for f_, m in zip(files, metas)]
    shp = wave_b.sharpness(G, expo, [v[0] for v in ab], [v[1] for v in ab], SAT)
    del G; gc.collect()
    if dpc_n: P('piksel rusak (dingin/panas) dikoreksi per frame:', ', '.join(str(dpc_n[i]) for i in sorted(dpc_n)))
    P('exposure vs brightest frame (stops):', ', '.join('%s %+.2f' % (os.path.basename(f)[-24:-4], np.log2(e)) for f, e in zip(files, expo)))
    dup = [(i, j) for i in range(n) for j in range(i + 1, n) if abs(np.log2(expo[i] / expo[j])) < 0.15]
    if dup: P('note: %d frame pairs have (almost) identical exposure -> they average noise, they do not add range' % len(dup))

    # reference = brightest frame that is not (nearly) clipped; otherwise the darkest
    cand = [i for i in range(n) if clipfrac[i] < 0.005]
    ref = max(cand, key=lambda i: expo[i]) if cand else int(np.argmin(expo))
    centers = [i for i, fn in enumerate(files) if '_ref' in os.path.basename(fn)]                  # v23: frame pusat (EV / rana / ISO yang dipilih pengguna) = acuan penyelarasan bila tidak clip
    if centers and clipfrac[centers[0]] < 0.02: ref = centers[0]; P('acuan = frame PUSAT eksposur aktif')
    elif centers: P('frame pusat terlalu clip (%.1f%%): acuan = frame terang terdekat yang tidak clip' % (100 * clipfrac[centers[0]]))
    near = [i for i in range(n) if shp[i] is not None and clipfrac[i] < 0.02 and 0.45 <= expo[i] / expo[ref] <= 2.2]
    if shp[ref] is not None and near:
        best = max(near, key=lambda i: shp[i])
        if best != ref and shp[best] > 1.15 * shp[ref]:
            P('acuan dipindah ke frame yang %.0f%% lebih tajam' % (100 * (shp[best] / shp[ref] - 1))); ref = best
    P('reference frame:', os.path.basename(files[ref]))

    fast = fast_enabled()
    if fast:
        H, W = None, None
        merged, var_map = fastmerge.merge(load, files, expo, ref, ab, shp, SAT, demosaic, P)
        veil, motion, share, sd_gain = {}, {}, None, []
    else:
        # ---------- pass 2: demosaic + align, spill to disk ----------
        tmp = tempfile.mkdtemp(prefix='mm_')
        P('garis vertikal dikoreksi (DN, 0 = tidak terdeteksi):', ', '.join('%.1f' % stripes.get(i, 0) for i in range(n)))
        fr = demosaic(load(ref)); H, W = fr.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        prep = lambda x: (np.clip((np.clip(luma(x) / SAT, 0, 1) ** (1 / 2.2)), 0, 1) * 255).astype(np.uint8)
        pr = cv2.GaussianBlur(prep(fr / expo[ref]).astype(np.float32), (0, 0), 1.5).astype(np.uint8)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setVariationalRefinementIterations(10); dis.setPatchSize(12); dis.setPatchStride(4)
        paths = []
        for i in range(n):
            if i == ref: x = fr
            else:
                x0 = demosaic(load(i))
                cur = cv2.GaussianBlur(prep(x0 / expo[i]).astype(np.float32), (0, 0), 1.5).astype(np.uint8)
                mx_, my_, how = wave_b.align_maps(pr, cur, dis)
                mag = np.hypot(mx_ - xx, my_ - yy); P('  frame %d/%d aligned: motion mean %.1f px, p99 %.1f px (%s)' % (i + 1, n, mag.mean(), np.percentile(mag, 99), how))
                x = np.stack([cv2.remap(x0[..., c], mx_, my_, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT) for c in range(3)], -1)
                x = np.minimum(x, x0.max()); del x0, mag, mx_, my_
            p = os.path.join(tmp, 'f%d.npy' % i); np.save(p, (x / expo[i]).astype(np.float16 if SAT / expo.min() < 30000 else np.float32)); paths.append(p)
            if i != ref: del x
            gc.collect()
        del fr, yy, xx
        mm = [np.load(p, mmap_mode='r') for p in paths]

        # ---------- frame sharpness (motion blur), terkoreksi noise: which frames may supply fine detail ----------
        D = np.ones(n, bool)
        vals = [v for v in shp if v is not None]
        if len(vals) >= 2:
            gmax = max(vals)
            for i in range(n):
                if shp[i] is not None: D[i] = (shp[i] / gmax) ** 2 >= 0.75          # perbandingan energi detail
            P('frame sharpness (1.0 = sharpest, - = terlalu noise untuk dinilai):', ', '.join('%s %s' % (os.path.basename(files[i])[-24:-4], '-' if shp[i] is None else '%.2f' % (shp[i] / gmax)) for i in range(n)))
        D[ref] = True
        transfer = (not D.all()) and D.sum() >= 1
        if transfer: P('motion blur detected -> fine detail taken from %d sharper frames; blurred frames only fill dark areas' % int(D.sum()))

        # ---------- pass 3: strip-wise noise-weighted merge ----------
        a_i = np.array([v[0] for v in ab], np.float32)[:, None, None, None]; b_i = np.array([v[1] for v in ab], np.float32)[:, None, None]
        P('model noise:', 'SENSOR_NOISE_PROFILE' if side.get('noise') else 'perkiraan dari ISO', '(a, b):', ', '.join('(%.3f, %.2f)' % tuple(v) for v in ab))
        veil = wave_a.veil_weights(mm, expo, centers[0] if centers else ref, SAT) if side.get('antiveil', True) else {}
        for i, w_ in veil.items(): P('anti-kabut %s: bobot rata-rata %.2f, dipotong > 50%% pada %.1f%% piksel' % (os.path.basename(files[i])[-24:-4], float(w_.astype(np.float32).mean()), 100 * float((w_ < 0.5).mean())))
        motion = wave_b.motion_weights(mm, expo, ref, [v[0] for v in ab], [v[1] for v in ab], SAT) if side.get('motion', True) else {}
        for i, w_ in motion.items(): P('gerakan/lembut %s: bobot rata-rata %.2f, ditolak (< 0,5) %.1f%% piksel' % (os.path.basename(files[i])[-24:-4], float(w_.astype(np.float32).mean()), 100 * float((w_ < 0.5).mean())))
        var_map = np.zeros((H, W), np.float32)
        dg_k = np.full((n, 1, 1), 9.0, np.float32)                               # deghost: frame yang lebih terang dari pusat diperiksa lebih ketat
        if side.get('antiveil', True): dg_k[expo > 1.3 * expo[centers[0] if centers else ref]] = 1.0
        E = expo.astype(np.float32)[:, None, None, None]
        merged = np.zeros((H, W, 3), np.float32); share = np.zeros(n); sd_gain = []; eff_all = []
        if transfer: merged2 = np.zeros((H, W, 3), np.float32); sd2 = np.full((H, W), 1e6, np.float32)
        for r0 in range(0, H, STEP):
            r1 = min(H, r0 + STEP)
            Sn = np.stack([np.asarray(m_[r0:r1], np.float32) for m_ in mm])       # normalised to brightest-frame units
            X = Sn * E                                                             # each frame's own raw units
            Xl = X[..., 0] * 0.3 + X[..., 1] * 0.55 + X[..., 2] * 0.15; El = E[..., 0]; Sl = Xl / El
            var = (a_i[..., 0] * np.clip(Xl, 0, None) + b_i) / El ** 2                      # ONE weight per pixel, shared by R, G and B (no colour blotches)
            wsat = 1 - sstep_((cmax(X) / SAT - ROLLOFF) / (0.97 - ROLLOFF))              # v33: gulung sorotan halus, mulai 0,85
            for i in range(n): wsat[i] = cv2.erode(wsat[i], np.ones((5, 5), np.uint8))       # tetangga area clip (bloom/demosaic) tidak dipakai
            ref_ok = wsat[ref].copy()
            for i, w_ in veil.items(): wsat[i] *= w_[r0:r1]
            for i, w_ in motion.items(): wsat[i] *= w_[r0:r1]
            # v33: frame yang lebih gelap dari acuan hanya mengisi midtone -> sorotan (di bayangan isinya noise / sisa black level)
            yr = cv2.GaussianBlur((Sl[ref] * E[ref, 0, 0] / SAT).astype(np.float32), (0, 0), 3.0)
            mid = np.maximum(sstep_((yr - 0.04) / 0.16), 1 - ref_ok)
            for i in range(n):
                if expo[i] < 0.7 * expo[ref]: wsat[i] *= mid
            rs = Sl[ref]; rv = var[ref]
            wg = 1 / (1 + ((Sl - rs) ** 2 / np.maximum(dg_k * (var + rv), 1e-3)) ** 2); wg += (1 - ref_ok) * (1 - wg); wg[ref] = 1     # acuan clip: jangan dipakai menilai ghost
            w = wsat * wg / var; dead = w.sum(0) < 1e-9; w[int(np.argmin(expo))][dead] = 1
            ws = np.maximum(w.sum(0), 1e-9); var_map[r0:r1] = 1.0 / ws
            merged[r0:r1] = (w[..., None] * Sn).sum(0) / ws[..., None]
            if transfer:
                w2 = w * D[:, None, None]; s2 = w2.sum(0); ok2 = s2 > 1e-9; s2 = np.maximum(s2, 1e-9)
                m2 = (w2[..., None] * Sn).sum(0) / s2[..., None]
                merged2[r0:r1] = np.where(ok2[..., None], m2, merged[r0:r1]); sd2[r0:r1] = np.where(ok2, np.sqrt(1.0 / s2), 1e6)
            for i in range(n): share[i] += float((w[i] / ws).mean()) * (r1 - r0)
            s = luma(merged[r0:r1]); band = (s > 20) & (s < 80)                   # shadow band (brightest-frame units)
            if band.any():
                v_single = (a_i[longest, 0, 0, 0] * np.clip(s[band], 0, None) + b_i[longest, 0, 0])  # noise variance of the longest frame alone
                v_eff = 1.0 / ws[band]
                sd_gain.append(np.median(np.sqrt(v_single / np.maximum(v_eff, 1e-9))))
        shutil.rmtree(tmp, ignore_errors=True)
        share /= H
        if transfer:
            lp = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
            hf = merged2 - lp(merged2, 6.0); core = np.sign(hf) * np.maximum(np.abs(hf) - 1.5 * sd2[..., None], 0)     # noise-cored detail of the sharp frames
            fill = lp(merged, 6.0) + core                                                                              # blurred long frame (clean) + sharp detail
            snr = lp(luma(merged2), 3.0) / np.maximum(lp(sd2, 3.0), 1e-6)
            al = sstep_((snr - 4.0) / 6.0)[..., None]                                                                  # enough signal in the sharp frames -> use them directly
            merged = al * merged2 + (1 - al) * fill
            P('detail transfer: %.0f%% of pixels taken directly from the sharp frames' % (100 * float(al.mean())))
            del merged2, sd2, hf, core, fill, snr, al
    clamp_highlight(merged, np.mean([m['neutral'] for m in metas], 0), SAT / float(expo.min()))
    np.minimum(var_map, 1e5, out=var_map)
    wave_a.chroma_nr(merged, var_map); del var_map, veil, motion
    P('denoise warna berbasis noise: selesai (luma tidak diubah)')
    lsc = side.get('lsc')
    if lsc:
        gmax = wave_a.apply_shading(merged, lsc, SAT / float(expo.min()))
        P('lens shading: peta kamera %dx%d diterapkan, gain maksimum %.2fx' % (int(lsc['cols']), int(lsc['rows']), gmax))
    else: P('lens shading: tidak diterapkan (%s)' % side.get('lsc_note', 'tidak ada peta'))
    peak = float(np.percentile(cmax(merged), 99.995))
    if share is not None:
        P('share of final signal per frame:', ', '.join('%.2f' % s for s in share))
        P('shadow noise: about %.2fx lower than the longest single frame' % (np.median(sd_gain) if sd_gain else float('nan')))
    P('highlight headroom: %.2f stops above the brightest frame clip point' % np.log2(max(peak, SAT) / SAT))

    # ---------- write linear DNG ----------
    import hdr_merge_linear as HL
    neutralize_floor(merged, np.mean([m['neutral'] for m in metas], 0))
    peak, shoulder = HL.shoulder_pack(merged, SAT, peak)                                      # rentang lebar: tekan sorotan agar bayangan tidak berundak (16-bit)
    PED = float(int(np.clip(12 * 65535. / peak, 256, 9830)))                                  # v41: pedestal 16-bit setara ~12 DN (maks 15%): noise negatif tidak lagi terpotong ke 0 (bias warna di area gelap)
    m0 = metas[0]; k = (65535. - PED) / peak; c = peak / SAT
    gmed = float(np.median(merged[::4, ::4, 1])) / peak
    be_ev = float(np.clip(np.log2(0.22 / max(gmed, 1e-6)), 0.0, min(2.0, 3.5 if shoulder else np.log2(max(c, 1.0)) + 1.0))); P('default brightness: BaselineExposure %+.2f EV (median lands near mid-grey)' % be_ev)
    data = np.clip(merged * k + (PED + 0.5), 0, 65535).astype(np.uint16)
    neutral = np.mean([m['neutral'] for m in metas], 0)
    rat = lambda vals, den=100000: [x for v in vals for x in (int(round(v * den)), den)]
    model = (m0['make'] + ' ' + m0['model']).encode()
    tags = [(50706, 1, 4, (1, 4, 0, 0), True), (50707, 1, 4, (1, 1, 0, 0), True),
            (50708, 2, len(model) + 1, model.decode(), True),
            (271, 2, len(m0['make']) + 1, m0['make'], True), (272, 2, len(m0['model']) + 1, m0['model'], True),
            (50721, 10, 9, m0['cm'], True), (50778, 3, 1, 21, True),
            (50728, 5, 3, tuple(rat(neutral)), True),
            (50714, 4, 3, (int(PED), int(PED), int(PED)), True), (50717, 4, 3, (65535, 65535, 65535), True),
            (50730, 10, 1, (int(round(be_ev * 100000)), 100000), True),
            (274, 3, 1, m0['orient'], True)]
    if m0.get('fm'): tags.append((50964, 10, 9, m0['fm'], True))
    tifffile.imwrite(out_dng, data, photometric=34892, compression=None, extratags=tags, subfiletype=0, planarconfig='contig', description='hdr_peak_over_sat=%.5f hdr_ped=%d' % (c, int(PED)) + (' hdr_shoulder=%.6f,%.6f' % shoulder if shoulder else '') + (' hdr_lsc=1' if lsc or side.get('lsc_done') else ''), metadata=None)
    P('wrote', out_dng, '(%.1f MB)' % (os.path.getsize(out_dng) / 1e6))
    if out_tiff or out_prev:
        cm = (np.array(m0['cm'][0::2], float) / np.array(m0['cm'][1::2], float)).reshape(3, 3)
        D65 = np.array([0.95047, 1, 1.08883]); X2S = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.969266, 1.8760108, 0.041556], [0.0556434, -0.2040259, 1.0572252]])
        d65n = cm @ D65; d65n /= d65n[1]
        lin = np.clip((((merged / SAT / neutral) * d65n) @ np.linalg.inv(cm).T) @ X2S.T, 0, None)
        enc = lambda v: np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(np.clip(v, 1e-8, None), 1 / 2.4) - 0.055)
        if out_tiff:
            tifffile.imwrite(out_tiff, np.clip(enc(np.clip(lin / (peak / SAT), 0, 1)) * 65535 + 0.5, 0, 65535).astype(np.uint16), photometric='rgb', compression='deflate')
        if out_prev:
            small = cv2.resize(lin.astype(np.float32), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            gam = np.clip(np.log(0.3) / np.log(max(np.median(luma(small)), 1e-3)), 0.3, 1.0)
            cv2.imwrite(out_prev, cv2.cvtColor((np.clip(enc(np.clip(small, 0, 1)) ** gam, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    P('done in %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    a = sys.argv; opt = lambda k: a[a.index(k) + 1] if k in a else None
    merge(a[1], a[2], opt('--tiff'), opt('--preview'))
