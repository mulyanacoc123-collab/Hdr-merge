"""Kamera di dalam HdrMerge (v15): frame RAW mentah dari Camera2 (buffer + JSON metadata) -> DNG mosaik -> merge -> JPEG.
Format: RAW_SENSOR (16-bit), RAW10 (4 piksel / 5 byte), RAW12 (2 piksel / 3 byte); rowStride dari kamera dihormati.
Semua pola CFA dijadikan RGGB dengan memotong 1 baris/kolom (hdr_merge mengasumsikan RGGB).
diag(): laporan lengkap untuk RAW yang rusak (ukuran buffer, stride, statistik kanal, profil baris/kolom, geseran antar pita, quick-look)."""
import numpy as np, cv2, tifffile, json, glob, os, time, zipfile, shutil
import hdr_merge, hdr_render

LOG = print


def P(*a):
    LOG(' '.join(str(x) for x in a))


CFA_NAMES = {0: 'RGGB', 1: 'GRBG', 2: 'GBRG', 3: 'BGGR', 4: 'RGB', 5: 'MONO'}
CFA_SHIFT = {0: (0, 0), 1: (0, 1), 2: (1, 0), 3: (1, 1)}         # (dy, dx) agar piksel (0,0) = R


def row_bytes(fmt, w):
    return {'RAW_SENSOR': 2 * w, 'RAW10': w * 5 // 4, 'RAW12': w * 3 // 2}[fmt]


def unpack(raw_path, m, report=None):
    """buffer mentah -> (h, w) uint16. Buffer pendek diisi nol (dilaporkan)."""
    w, h, rs, fmt = int(m['w']), int(m['h']), int(m['rowStride']), m['format']
    rb = row_bytes(fmt, w); buf = np.fromfile(raw_path, np.uint8)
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


def ingest(burst_dir):
    """semua frame .raw + .json di burst_dir -> burst_dir/dng/*.dng (nama memuat ISO; eksposur tetap diukur dari data)"""
    out = os.path.join(burst_dir, 'dng'); os.makedirs(out, exist_ok=True)
    fr = _metas(burst_dir); assert len(fr) >= 2, 'burst butuh minimal 2 frame (ada %d)' % len(fr)
    for i, (rf, m) in enumerate(fr):
        t = time.time(); rep = []
        a, bl = to_rggb(unpack(rf, m, rep), m)
        name = 'cam_%02d_iso%d_%dus.dng' % (i, int(m['iso']), int(m['exp_ns']) // 1000)
        write_dng(os.path.join(out, name), a, m, bl)
        P('frame %d: %s | ISO %d %.2f ms (target EV %+.1f) | CFA %s black %s white %d | %.1fs' % (
            i + 1, rep[0], int(m['iso']), m['exp_ns'] / 1e6, float(m.get('ev', 0)), CFA_NAMES.get(int(m.get('cfa', 0))),
            '/'.join('%.0f' % x for x in bl), int(m['white']), time.time() - t))
        P('   ' + _stats(a, m, bl))
        os.remove(rf)                                                        # hemat ruang: DNG sudah menyimpan datanya
    return out


def process(burst_dir, out_dng, out_jpg, js, scale=1.0):
    t0 = time.time()
    fd = ingest(burst_dir); P('ingest selesai %.1fs' % (time.time() - t0))
    t1 = time.time(); hdr_merge.merge(fd, out_dng); P('merge selesai %.1fs' % (time.time() - t1))
    t2 = time.time(); hdr_render.open_dng(out_dng, scale); hdr_render.save(js, out_jpg); hdr_render.close()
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
