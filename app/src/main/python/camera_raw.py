"""Kamera di dalam HdrMerge (v15): frame RAW mentah dari Camera2 (buffer + JSON metadata) -> DNG mosaik -> merge -> JPEG.
Format: RAW_SENSOR (16-bit), RAW10 (4 piksel / 5 byte), RAW12 (2 piksel / 3 byte); rowStride dari kamera dihormati.
Semua pola CFA dijadikan RGGB dengan memotong 1 baris/kolom (hdr_merge mengasumsikan RGGB).
diag(): laporan lengkap untuk RAW yang rusak (ukuran buffer, stride, statistik kanal, profil baris/kolom, geseran antar pita, quick-look)."""
import numpy as np, cv2, tifffile, json, glob, os, time, zipfile, shutil, tempfile
import hdr_merge, hdr_render, wave_a

LOG = print


def P(*a):
    LOG(' '.join(str(x) for x in a))


CFA_NAMES = {0: 'RGGB', 1: 'GRBG', 2: 'GBRG', 3: 'BGGR', 4: 'RGB', 5: 'MONO'}
CFA_SHIFT = {0: (0, 0), 1: (0, 1), 2: (1, 0), 3: (1, 1)}         # (dy, dx) agar piksel (0,0) = R


def row_bytes(fmt, w):
    return {'RAW_SENSOR': 2 * w, 'RAW10': w * 5 // 4, 'RAW12': w * 3 // 2}[fmt]


def detect_layout(buf, m, report=None):
    """v17: HAL OnePlus 8 (ultrawide) melaporkan RAW10 4656x3496 / rowStride 5824, padahal data sebenarnya 3200x2400 rapat
    (stride 4000) di awal buffer dan sisanya nol. Bila ekor buffer kosong, ukuran dan stride asli dicari dari data:
    panjang data = stride x tinggi, aspek mendekati yang dilaporkan, dan baris berwarna sama (jarak 2 baris) paling mirip."""
    w, h, rs, fmt = int(m['w']), int(m['h']), int(m['rowStride']), m['format']
    nz = np.flatnonzero(buf[::16])
    if nz.size == 0: return m
    L = int(nz[-1]) * 16; L += int(np.flatnonzero(buf[L:L + 16])[-1]) + 1 if np.any(buf[L:L + 16]) else 0
    full = rs * (h - 1) + row_bytes(fmt, w)
    if L >= 0.97 * full: return m
    seg = buf[:min(L, 1_500_000)].astype(np.float32); ar = w / h; best = None
    for w2 in range(256, w + 1, 8):
        S = row_bytes(fmt, w2)
        for S2 in sorted({S, (S + 15) // 16 * 16, (S + 63) // 64 * 64}):
            h2 = int(round(L / S2))
            if h2 < 64 or abs(L - S2 * h2) > 16 or abs((w2 / h2) / ar - 1) > 0.12 or 2 * S2 >= seg.size: continue
            sc = float(np.abs(seg[:-2 * S2:3] - seg[2 * S2::3]).mean()) / max(float(np.abs(seg[:-1:3] - seg[1::3]).mean()), 1e-3)
            sc += 0.01 * (S2 - S) / S2                                      # sama skornya: pilih tanpa padding (lebar terbesar)
            if best is None or sc < best[0]: best = (sc, w2, h2, S2)
    if best is None:
        if report is not None: report.append('PERINGATAN: data hanya %d dari %d byte, tata letak asli tidak ditemukan' % (L, full))
        return m
    sc, w2, h2, S2 = best
    if report is not None: report.append('TATA LETAK DIPERBAIKI: kamera melaporkan %dx%d stride %d, data sebenarnya %dx%d stride %d (%d byte, skor %.2f)' % (w, h, rs, w2, h2, S2, L, sc))
    return dict(m, w=w2, h=h2, rowStride=S2, reported='%dx%d/%d' % (w, h, rs))


def data_len(path):
    """posisi byte bukan-nol terakhir + 1"""
    b = np.memmap(path, np.uint8, 'r')
    for end in range(b.size, 0, -(1 << 20)):
        s = max(0, end - (1 << 20)); nz = np.flatnonzero(b[s:end])
        if nz.size: return s + int(nz[-1]) + 1
    return 0


def unpack(raw_path, m, report=None, fix=True):
    """buffer mentah -> (h, w) uint16. Buffer pendek diisi nol (dilaporkan). fix: periksa tata letak sebenarnya (lihat detect_layout)."""
    buf = np.fromfile(raw_path, np.uint8)
    if fix: m.update(detect_layout(buf, m, report))
    w, h, rs, fmt = int(m['w']), int(m['h']), int(m['rowStride']), m['format']
    rb = row_bytes(fmt, w)
    need = rs * (h - 1) + rb
    msg = '%s %dx%d rowStride %d (minimal %d, padding %d byte/baris), buffer %d byte (perlu %d)%s' % (
        fmt, w, h, rs, rb, rs - rb, buf.size, need, '' if buf.size >= need else '  <-- BUFFER KURANG')
    if report is not None: report.append(msg)
    if rs < rb: raise ValueError('rowStride %d < %d: format/ukuran tidak cocok dengan buffer' % (rs, rb))
    if buf.size < rs * h: buf = np.concatenate([buf, np.zeros(rs * h - buf.size, np.uint8)])
    b = buf[:rs * h].reshape(h, rs)[:, :rb]
    if fmt == 'RAW_SENSOR':
        return np.ascontiguousarray(b).view('<u2').reshape(h, w).astype(np.uint16)
    if fmt == 'RAW10':
        a = b.reshape(h, w // 4, 5).astype(np.uint16)
        return ((a[..., :4] << 2) | ((a[..., 4:5] >> np.array([0, 2, 4, 6], np.uint16)) & 3)).reshape(h, w)
    if fmt == 'RAW12':
        a = b.reshape(h, w // 2, 3).astype(np.uint16)
        return np.stack([(a[..., 0] << 4) | (a[..., 2] & 15), (a[..., 1] << 4) | (a[..., 2] >> 4)], -1).reshape(h, w)
    raise ValueError('format tidak dikenal: ' + str(fmt))


def to_rggb(a, m):
    cfa = int(m.get('cfa', 0))
    if cfa not in CFA_SHIFT: raise ValueError('CFA %s bukan Bayer' % CFA_NAMES.get(cfa, cfa))
    dy, dx = CFA_SHIFT[cfa]; a = a[dy:, dx:]; h, w = a.shape; a = a[:h - h % 2, :w - w % 2]
    bl = np.roll(np.array(m['black'], float).reshape(2, 2), (-dy, -dx), (0, 1)).ravel()
    return np.ascontiguousarray(a), bl


def _rat(vals, den=10000): return tuple(x for v in vals for x in (int(round(float(v) * den)), den))


def bin2(a, white):
    """setengah resolusi tetap mosaik RGGB (rata-rata 2x2 piksel warna sama). Blok yang punya piksel clip -> tetap clip (merge mengenalinya)"""
    h, w = a.shape; a = a[:h // 4 * 4, :w // 4 * 4]; out = np.empty((h // 4 * 2, w // 4 * 2), np.uint16)
    for y in (0, 1):
        for x in (0, 1):
            p = a[y::2, x::2]; q = [p[0::2, 0::2], p[0::2, 1::2], p[1::2, 0::2], p[1::2, 1::2]]
            v = (sum(t.astype(np.float32) for t in q) / 4 + 0.5).astype(np.uint16)
            out[y::2, x::2] = np.where(np.maximum.reduce(q) >= white - 1, np.uint16(white), v)
    return out


def write_dng(path, a, m, bl):
    make, model = str(m.get('make', 'Android')), str(m.get('model', 'kamera'))
    um = (make + ' ' + model)
    tags = [(50706, 1, 4, (1, 4, 0, 0), True), (50707, 1, 4, (1, 1, 0, 0), True),
            (33421, 3, 2, (2, 2), True), (33422, 1, 4, (0, 1, 1, 2), True),
            (50708, 2, len(um) + 1, um, True), (271, 2, len(make) + 1, make, True), (272, 2, len(model) + 1, model, True),
            (50721, 10, 9, _rat(m['cm']), True), (50778, 3, 1, int(m.get('illum', 21)), True),
            (50728, 5, 3, _rat(m['neutral'], 1000000), True),
            (50713, 3, 2, (2, 2), True), (50714, 4, 4, tuple(int(round(x)) for x in bl), True),
            (50717, 4, 1, int(m['white']), True), (274, 3, 1, int(m.get('orient', 1)), True)]
    if m.get('fm'): tags.append((50964, 10, 9, _rat(m['fm']), True))
    tifffile.imwrite(path, a, photometric=32803, compression=None, extratags=tags, subfiletype=0, metadata=None)


def _metas(d):
    out = []
    for jf in sorted(glob.glob(os.path.join(d, '*.json'))):
        rf = jf[:-5] + '.raw'
        if os.path.exists(rf):
            with open(jf) as f: out.append((rf, json.load(f)))
    return out


def _stats(a, m, bl):
    white = float(m['white']); names = ['R', 'G1', 'G2', 'B']; s = []
    for i, (y, x) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        c = a[y::2, x::2][::2, ::2].astype(np.float32)
        s.append('%s rata %.1f med %.0f p99.9 %.0f | nol %.2f%% clip %.2f%%' % (names[i], c.mean() - bl[i], np.median(c) - bl[i],
                 np.percentile(c, 99.9) - bl[i], 100 * float((c <= 0).mean()), 100 * float((c >= white - 1).mean())))
    return ' ; '.join(s)


def noise_corr(a, bl):
    """korelasi derau antar piksel bertetangga (bidang G1, tile datar). ~0 = derau murni sensor; > 0.15 = RAW sudah dihaluskan noise-reduction kamera"""
    try:
        p = a[0::2, 1::2].astype(np.float32) - bl[1]; h, w = p.shape; p = p[h // 4:3 * h // 4, w // 4:3 * w // 4]
        mu = cv2.blur(p, (5, 5)); r = p - mu
        g = np.hypot(cv2.Sobel(cv2.GaussianBlur(p, (0, 0), 2), cv2.CV_32F, 1, 0), cv2.Sobel(cv2.GaussianBlur(p, (0, 0), 2), cv2.CV_32F, 0, 1))
        m = (g < np.percentile(g, 40)) & (mu > 8)
        if m.sum() < 2000: return None
        c = lambda dx, dy: float(np.mean((r * np.roll(np.roll(r, dx, 1), dy, 0))[m]) / max(float(np.mean((r * r)[m])), 1e-6))
        return 0.5 * (c(1, 0) + c(0, 1)) + 0.05          # +0.05: koreksi bias blur 5x5 (derau putih memberi ~ -0.05)
    except Exception:
        return None


def ingest(burst_dir, half=False):
    """semua frame .raw + .json di burst_dir -> burst_dir/dng/*.dng (nama memuat ISO; eksposur tetap diukur dari data).
    half: mosaik dirata-rata 2x2 (4x lebih cepat, noise lebih rendah, resolusi setengah)"""
    out = os.path.join(burst_dir, 'dng'); os.makedirs(out, exist_ok=True)
    fr = _metas(burst_dir); assert len(fr) >= 2, 'burst butuh minimal 2 frame (ada %d)' % len(fr)
    cidx = int(np.argmin([abs(float(m.get('ev', 0))) for _, m in fr]))                     # frame dengan EV target paling dekat 0 = pusat (eksposur aktif)
    neutral = np.mean([m['neutral'] for _, m in fr], 0)
    cm, fm, cct = wave_a.color_matrices(fr[cidx][1], neutral)
    for _, m in fr:
        m['cm'] = cm
        if fm: m['fm'] = fm
        if cct: m['illum'] = 21
    P('warna: %s, forward matrix %s' % ('matriks diinterpolasi pada ~%.0f K' % cct if cct else 'matriks tunggal dari kamera', 'dipakai' if fm else 'tidak'))
    g = fr[cidx][1].get('gains')
    if g: P('   gains kamera R %.3f B %.3f | dari neutral R %.3f B %.3f' % (2 * g[0] / (g[1] + g[2]), 2 * g[3] / (g[1] + g[2]), neutral[1] / neutral[0], neutral[1] / neutral[2]))
    mc = fr[cidx][1]; side = dict(antiveil=bool(mc.get('antiveil', True)), noise={})
    if mc.get('lsc_applied'): side['lsc_note'] = 'RAW sudah dikoreksi oleh HAL'; side['lsc_done'] = True
    elif mc.get('lsc'): side['lsc'] = mc['lsc']
    else: side['lsc_note'] = 'dimatikan atau kamera tidak melaporkan peta'
    # satu burst = satu tata letak: dideteksi dari frame paling terang (frame gelap = noise, deteksinya bisa salah)
    brf, bm = max(fr, key=lambda f: f[1]['exp_ns'] * f[1]['iso'])
    lay = detect_layout(np.fromfile(brf, np.uint8), bm)
    P('tata letak RAW burst: %dx%d stride %d' % (lay['w'], lay['h'], lay['rowStride']))
    # v33: buang frame yang panjang datanya tidak cocok dengan tata letak burst
    want = lay['rowStride'] * lay['h']; good = []
    for rf, m in fr:
        L = data_len(rf)
        if 0.97 * want <= L <= 1.03 * want: good.append((rf, m))
        else: P('frame DIBUANG (data %d byte, seharusnya sekitar %d): %s' % (L, want, os.path.basename(rf)))
    assert len(good) >= 2, 'frame sah hanya %d' % len(good)
    if len(good) != len(fr):
        fr = good; cidx = int(np.argmin([abs(float(m.get('ev', 0))) for _, m in fr]))
    if len(fr) < 9: P('catatan: %d frame (bracket penuh = 9)' % len(fr))
    for i, (rf, m) in enumerate(fr):
        t = time.time(); rep = []
        m.update({k: lay[k] for k in ('w', 'h', 'rowStride')})
        a, bl = to_rggb(unpack(rf, m, rep, fix=False), m)
        if half: a = bin2(a, int(m['white']))
        name = 'cam_%02d_iso%d_%dus%s.dng' % (i, int(m['iso']), int(m['exp_ns']) // 1000, '_ref' if i == cidx else '')
        write_dng(os.path.join(out, name), a, m, bl)
        ab = wave_a.noise_ab(m, bl, half)
        if not ab: P('   SENSOR_NOISE_PROFILE %s' % ('tidak dilaporkan kamera' if not m.get('noise') else 'ditolak (di luar rentang wajar): %s' % m['noise']))
        if ab: side['noise'][name] = ab
        for x in rep[:-1]: P('   ' + x)
        P('frame %d: %s | %dx%d | ISO %d %.2f ms (target EV %+.1f) | CFA %s black %s white %d | %.1fs' % (
            i + 1, rep[-1], a.shape[1], a.shape[0], int(m['iso']), m['exp_ns'] / 1e6, float(m.get('ev', 0)), CFA_NAMES.get(int(m.get('cfa', 0))),
            '/'.join('%.0f' % x for x in bl), int(m['white']), time.time() - t))
        nc = noise_corr(a, bl)
        P('   ' + _stats(a, m, bl) + ('' if nc is None else ' | korelasi derau %.2f (NR kamera: %s)' % (nc, 'TERDETEKSI' if nc > 0.15 else 'tidak ada')))
        P('   lantai gelap (persentil 0,1 dikurangi black): %.1f DN' % float(np.percentile(a[::3, ::3].astype(np.float32) - np.mean(bl), 0.1)))
        os.remove(rf)                                                        # hemat ruang: DNG sudah menyimpan datanya
    if len(side['noise']) != len(fr): side['noise'] = {}                      # semua frame atau tidak sama sekali
    with open(os.path.join(out, 'wave_a.json'), 'w') as fj: json.dump(side, fj)
    return out


def clean_tmp():
    """sisa file sementara merge (mm_*) dari proses yang terhenti (aplikasi ditutup paksa / kehabisan memori)"""
    n = 0
    for d in glob.glob(os.path.join(tempfile.gettempdir(), 'mm_*')):
        shutil.rmtree(d, ignore_errors=True); n += 1
    if n: P('dibersihkan: %d folder sementara lama' % n)


def fit_scale(dng, scale=1.0, avail_gb=None):
    """v33: render butuh ~0,29 GB per MP (diukur di PC). Perkecil bila memori tersedia tidak cukup, agar aplikasi tidak dimatikan sistem."""
    try:
        with tifffile.TiffFile(dng) as t: h, w = t.pages[0].shape[:2]
        if avail_gb is None:
            with open('/proc/meminfo') as f:
                avail_gb = next(int(x.split()[1]) for x in f if x.startswith('MemAvailable')) / 1e6
        mp = h * w / 1e6
        fit = (max(avail_gb - 0.8, 0.1) / (0.29 * mp)) ** 0.5
        s = min(scale, max(fit, 0.5))
        P('memori tersedia %.1f GB -> render %.1f MP%s' % (avail_gb, mp * s * s, '' if s >= 0.999 else ' (diperkecil; DNG tetap %.1f MP)' % mp))
        return s
    except Exception as e:
        P('perkiraan memori gagal: %r' % (e,)); return scale


def process(burst_dir, out_dng, out_jpg, js, scale=1.0, ai_cfg=''):
    import ai_tiles; ai_tiles.configure(ai_cfg)
    t0 = time.time(); clean_tmp(); half = scale < 0.99
    fd = ingest(burst_dir, half); P('ingest selesai %.1fs%s' % (time.time() - t0, ' (setengah resolusi)' if half else ''))
    t1 = time.time(); hdr_merge.merge(fd, out_dng); P('merge selesai %.1fs' % (time.time() - t1))
    t2 = time.time(); hdr_render.open_dng(out_dng, fit_scale(out_dng)); hdr_render.save(js, out_jpg); hdr_render.close()
    P('render JPEG (skala %.2f) selesai %.1fs | total %.1fs' % (scale, time.time() - t2, time.time() - t0))
    shutil.rmtree(fd, ignore_errors=True)


# ------------------------------------------------------------------ diagnostik RAW
def _quick_rgb(a, m, bl):
    """setengah resolusi: R, (G1+G2)/2, B dengan WB dari kamera, tanpa matriks warna"""
    f = a.astype(np.float32); w = float(m['white'])
    r = f[0::2, 0::2] - bl[0]; g = (f[0::2, 1::2] - bl[1] + f[1::2, 0::2] - bl[2]) / 2; b = f[1::2, 1::2] - bl[3]
    n = np.array(m['neutral'], float); rgb = np.stack([r / n[0], g / n[1], b / n[2]], -1) / max(w - bl.mean(), 1)
    k = 0.75 / max(float(np.percentile(rgb[::4, ::4].mean(-1), 99)), 1e-4)
    return np.clip(np.clip(rgb * k, 0, 1) ** (1 / 2.2), 0, 1)


def _band_shift(a, band=128, lag=48):
    """geseran horizontal tiap pita baris terhadap pita sebelumnya (stride salah -> geseran bertambah terus)"""
    g = a[:, 1::2].astype(np.float32); out = []
    prev = None
    for r0 in range(0, g.shape[0] - band, band):
        p = g[r0:r0 + band].mean(0); p = p - cv2.GaussianBlur(p[None, :], (0, 0), 8)[0]
        if prev is not None:
            n = len(p); c = [float(np.dot(prev[lag:n - lag], p[lag + k:n - lag + k])) for k in range(-lag, lag + 1)]
            out.append(int(np.argmax(c)) - lag)
        prev = p
    return out


def _blocks(a, bl, white, B=64):
    """peta blok G: rata-rata, std; blok yang 'mati' (konstan / nol / jenuh) ditandai"""
    g = a[0::2, 1::2].astype(np.float32) - bl[1]; h, w = g.shape; h2, w2 = h // B, w // B
    t = g[:h2 * B, :w2 * B].reshape(h2, B, w2, B)
    mean = t.mean((1, 3)); sd = t.std((1, 3))
    dead = (sd < 0.5) | (mean <= 0.5) | (mean >= white - bl[1] - 2)
    return mean, sd, dead


def diag(diag_dir, small_zip, full_zip):
    t0 = time.time(); rep = ['DIAGNOSTIK RAW HdrMerge', 'folder: ' + diag_dir, '']
    small = os.path.join(diag_dir, '_ringkas'); os.makedirs(small, exist_ok=True)
    for fn in ('characteristics.txt', 'camera_log.txt'):
        if os.path.exists(os.path.join(diag_dir, fn)): shutil.copy(os.path.join(diag_dir, fn), small)
    subs = sorted(d for d in glob.glob(os.path.join(diag_dir, '*')) if os.path.isdir(d) and not d.endswith('_ringkas'))
    for sd in subs:
        tag = os.path.basename(sd); rep.append('=' * 70); rep.append('== ' + tag)
        for fn in glob.glob(os.path.join(sd, '*.txt')): shutil.copy(fn, os.path.join(small, tag + '_' + os.path.basename(fn)))
        fr = _metas(sd)
        if not fr: rep.append('   tidak ada frame (lihat log: penangkapan gagal?)'); continue
        for rf, m in fr:
            shutil.copy(rf[:-4] + '.json', os.path.join(small, tag + '.json'))
            try:
                r = []; a = unpack(rf, m, r); rep += ['   ' + x for x in r]
                with open(os.path.join(small, tag + '.json'), 'w') as jf: json.dump(m, jf, indent=1)
                rep.append('   ISO %d, %.2f ms, CFA %s, black %s, white %d, neutral %s' % (int(m['iso']), m['exp_ns'] / 1e6,
                           CFA_NAMES.get(int(m.get('cfa', 0))), m['black'], int(m['white']), ['%.3f' % x for x in m['neutral']]))
                cfa = int(m.get('cfa', 0))
                if cfa not in CFA_SHIFT: rep.append('   CFA bukan Bayer: dilewati'); continue
                ar, bl = to_rggb(a, m)
                rep.append('   ' + _stats(ar, m, bl))
                rm = ar.astype(np.float32).mean(1); cm = ar.astype(np.float32).mean(0)
                np.savetxt(os.path.join(small, tag + '_profil_baris.csv'), rm, fmt='%.2f')
                np.savetxt(os.path.join(small, tag + '_profil_kolom.csv'), cm, fmt='%.2f')
                dr = np.abs(np.diff(rm[::2])); jr = np.where(dr > 6 * np.median(dr) + 5)[0]
                rep.append('   lompatan profil baris: %d%s' % (len(jr), (' (baris ~%s)' % (jr[:12] * 2).tolist()) if len(jr) else ''))
                sh = _band_shift(ar); rep.append('   geseran antar pita 128 baris (px): %s' % sh)
                if sh and np.count_nonzero(sh) > len(sh) // 2:
                    rep.append('   ==> geseran konsisten: kemungkinan rowStride/lebar salah tafsir (data bergeser tiap baris)')
                mean, sd_, dead = _blocks(ar, bl, float(m['white']))
                rows_ok = np.where(~dead.all(1))[0]; cols_ok = np.where(~dead.all(0))[0]
                rep.append('   blok 128x128 mati: %.1f%%; baris blok hidup %s..%s dari %d, kolom blok %s..%s dari %d' % (
                    100 * float(dead.mean()), rows_ok.min() if len(rows_ok) else '-', rows_ok.max() if len(rows_ok) else '-', dead.shape[0],
                    cols_ok.min() if len(cols_ok) else '-', cols_ok.max() if len(cols_ok) else '-', dead.shape[1]))
                bm = np.clip(np.log2(np.maximum(mean, 0.5)) / np.log2(max(float(m['white']), 2)), 0, 1)
                vis = cv2.cvtColor((bm * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); vis[dead] = (0, 0, 255)
                cv2.imwrite(os.path.join(small, tag + '_peta_blok.png'), cv2.resize(vis, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST))
                q = _quick_rgb(ar, m, bl); s = 1600 / max(q.shape[:2])
                cv2.imwrite(os.path.join(small, tag + '_quicklook.jpg'), cv2.cvtColor((cv2.resize(q, None, fx=min(s, 1), fy=min(s, 1), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
                H, W = q.shape[:2]
                for nm, (y, x) in (('tengah', (H // 2 - 300, W // 2 - 300)), ('kiri_atas', (0, 0)), ('kanan_bawah', (H - 600, W - 600))):
                    c = q[max(y, 0):max(y, 0) + 600, max(x, 0):max(x, 0) + 600]
                    cv2.imwrite(os.path.join(small, '%s_100_%s.jpg' % (tag, nm)), cv2.cvtColor((c * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
                write_dng(rf[:-4] + '.dng', ar, m, bl)
            except Exception as e:
                rep.append('   GAGAL dianalisis: %r' % (e,))
        P('diag: %s selesai' % tag)
    rep.append(''); rep.append('selesai dalam %.0fs' % (time.time() - t0))
    with open(os.path.join(small, 'laporan.txt'), 'w') as f: f.write('\n'.join(rep))
    for zp, root in ((small_zip, small), (full_zip, diag_dir)):
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED if zp == small_zip else zipfile.ZIP_STORED) as z:
            for dp, _, fs in os.walk(root):
                if zp == full_zip and dp.startswith(small): continue
                for fn in fs: z.write(os.path.join(dp, fn), os.path.relpath(os.path.join(dp, fn), root))
    P('\n'.join(rep))
