"""areas.py v30: semantic tuning per area. Mode 0=Off, 1=Aturan bawaan (heuristik), 2=TFLite, 3=Otomatis.
Membungkus fungsi hdr_render (berkas hdr_render tidak diubah). Mask dihitung SEKALI di proxy dari tampilan netral,
jadi preview, jendela 100% dan simpan memakai area yang sama. Gagal di mana pun -> gambar tanpa perlakuan + alasan di log."""
import numpy as np, cv2, json, os, time, tempfile, threading
from concurrent.futures import ThreadPoolExecutor
import gpu
from fast3 import cmax, cmin, cmean

R = None                                   # modul hdr_render, diisi install()
MODES = ['Off', 'Aturan bawaan', 'TFLite', 'Otomatis']
# kunci, nama, warna overlay RGB, (saturasi, detail, tekan highlight, denoise warna, denoise luma)
CATS = [
    ('langit',    'Langit',            (0, 140, 255),   (1.04, 0.00, .50, .5, 0)),
    ('daun',      'Daun',              (0, 200, 0),     (0.96, .25, .10, .1, 0)),
    ('batu',      'Bebatuan',          (140, 140, 140), (1.00, .25, 0, .2, 0)),
    ('tanah',     'Tanah',             (150, 90, 30),   (0.98, .20, 0, .2, 0)),
    ('air',       'Air',               (0, 255, 255),   (1.00, .10, .40, .3, 0)),
    ('tembok',    'Tembok',            (240, 225, 160), (0.98, .05, .15, .3, 0)),
    ('kulit',     'Kulit',             (255, 170, 140), (0.97, -.15, .30, .3, 0)),
    ('kayu',      'Kayu',              (200, 130, 0),   (1.00, .25, 0, .1, 0)),
    ('kendaraan', 'Kendaraan',         (255, 0, 0),     (0.93, .15, .70, .2, 0)),
    ('cahaya',    'Cahaya kuat',       (255, 255, 0),   (0.95, 0.00, 1.0, .3, 0)),
    ('bayangan',  'Bayangan',          (90, 0, 160),    (0.92, -.20, 0, .8, 0)),
    ('jalan',     'Jalan/aspal',       (60, 60, 110),   (0.95, .15, .20, .4, 0)),
    ('lantai',    'Lantai indoor',     (180, 180, 80),  (0.97, .10, .25, .3, 0)),
    ('pakaian',   'Pakaian/kain',      (255, 0, 200),   (0.97, .20, .20, .2, 0)),
    ('bangunan',  'Bangunan/atap',     (255, 120, 0),   (0.98, .20, .20, .2, 0)),
    ('bunga',     'Bunga/semak',       (150, 255, 0),   (0.97, .25, .35, .1, 0)),
    ('kaca',      'Kaca/mengkilap',    (170, 220, 255), (0.97, .10, .80, .2, 0)),
    ('subjek',    'Subjek/objek',      (255, 255, 255), (1.00, .30, .20, .1, 0)),
]
KEYS = [c[0] for c in CATS]
TONAL = ('cahaya', 'bayangan')
# 21 kelas PASCAL VOC (DeepLabV3): yang dipakai
VOC_VEH = (1, 2, 4, 6, 7, 14, 19)
VOC_OBJ = (3, 5, 8, 9, 10, 11, 12, 13, 17, 18)
STRENGTH = 1.0
TILE, MARGIN, FEATHER = 1024, 256, 64
class _CtxTL(threading.local):
    v = None                                   # wilayah render saat ini (koordinat gambar penuh); v40: per thread agar render potongan bisa paralel
_CT = _CtxTL()
C = {}                                     # cache sesi
STATUS = ''
ORIG = None                                # render_img asli


def log(m):
    R.LOG(str(m))


def cfg():
    try:
        with open(os.path.join(os.environ.get('HOME', '.'), 'sem.json')) as f:
            o = json.load(f)
        return int(np.clip(o.get('mode', 3), 0, 3)), bool(o.get('overlay', False))
    except Exception:
        return 3, False


def sstep(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def gb(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


# ------------------------------------------------------------------ model TFLite
def _infer(rgb):
    """satu potongan persegi -> peta kelas VOC 520x520"""
    from java import jclass
    tmp = tempfile.gettempdir(); os.makedirs(tmp, exist_ok=True)
    fi, fo = os.path.join(tmp, 'seg_in.bin'), os.path.join(tmp, 'seg_out.bin')
    try:
        np.ascontiguousarray(cv2.resize(rgb, (520, 520), interpolation=cv2.INTER_AREA), dtype='<f4').tofile(fi)
        if os.path.exists(fo): os.remove(fo)
        t = time.time()
        r = str(jclass('com.hdrmerge.SegRunner').run(fi, fo))
        if not r.startswith('OK'): raise RuntimeError(r)
        m = np.fromfile(fo, np.uint8)
        if m.size != 520 * 520: raise RuntimeError('ukuran keluaran %d, harus %d' % (m.size, 520 * 520))
        if m.max() > 20: raise RuntimeError('kelas di luar 0..20 (maks %d)' % m.max())
        log('TFLite: %s | %.0f ms' % (r, (time.time() - t) * 1000))
        return m.reshape(520, 520)
    finally:
        for p in (fi, fo):
            if os.path.exists(p): os.remove(p)


def tflite_classes(rgb):
    """v35: gambar 3:4 tidak lagi dipipihkan ke persegi. Dua potongan persegi yang bertumpang tindih (resolusi lebih tinggi),
    digabung: kelas objek menang atas latar. Melempar galat dengan alasan yang jelas."""
    h, w = rgb.shape[:2]; s = min(h, w)
    out = np.zeros((h, w), np.uint8)
    boxes = [(0, 0)] if h == w else [(0, 0), (h - s, w - s)]
    for y, x in boxes:
        m = cv2.resize(_infer(rgb[y:y + s, x:x + s]), (s, s), interpolation=cv2.INTER_NEAREST)
        part = out[y:y + s, x:x + s]; part[m > 0] = m[m > 0]
    frac = np.bincount(out.ravel(), minlength=21)[1:] / float(out.size)
    if frac.max() > 0.85: raise RuntimeError('tidak wajar: satu kelas objek menutupi %.0f%% gambar' % (100 * frac.max()))
    log('TFLite: objek %.1f%% piksel (%d potongan)' % (100 * float((out > 0).mean()), len(boxes)))
    return out


# ------------------------------------------------------------------ aturan
def features(base, ylin):
    h, w = base.shape[:2]
    hsv = cv2.cvtColor(base, cv2.COLOR_RGB2HSV)
    ycc = cv2.cvtColor((base * 255 + .5).astype(np.uint8), cv2.COLOR_RGB2YCrCb)
    g = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    mu = cv2.blur(g, (9, 9)); std = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - mu * mu, 0))
    s = gb(g, 1.0); gx = cv2.Sobel(s, cv2.CV_32F, 1, 0); gy = cv2.Sobel(s, cv2.CV_32F, 0, 1)
    jxx = cv2.blur(gx * gx, (21, 21)); jyy = cv2.blur(gy * gy, (21, 21)); jxy = cv2.blur(gx * gy, (21, 21))
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)          # 1 = garis searah
    rel = np.maximum(ylin, 1e-6) / max(float(np.median(ylin)), 1e-5)
    y = np.repeat(np.linspace(0, 1, h, dtype=np.float32)[:, None], w, 1)
    return dict(h=hsv[..., 0], s=hsv[..., 1], v=hsv[..., 2], cr=ycc[..., 1], cb=ycc[..., 2], g=g, std=std, coh=coh,
                ev=np.log2(rel).astype(np.float32), y=y, lab=cv2.cvtColor(base, cv2.COLOR_RGB2LAB))


def hue(f, lo, hi, soft=10):
    return sstep(f['h'], lo - soft, lo) * (1 - sstep(f['h'], hi, hi + soft))


def connected(score, edge, min_frac=0.005):
    """hanya komponen yang menyentuh tepi atas ('top') atau bawah ('bottom')"""
    m = cv2.morphologyEx((score > 0.35).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
    h = m.shape[0]; keep = np.zeros(m.shape, np.float32)
    for i in range(1, n):
        top = st[i, cv2.CC_STAT_TOP]; bot = top + st[i, cv2.CC_STAT_HEIGHT]
        if st[i, cv2.CC_STAT_AREA] < min_frac * m.size: continue
        if (edge == 'top' and top <= 0.05 * h) or (edge == 'bottom' and bot >= 0.95 * h): keep[lb == i] = 1
    return keep * score


def rules(f):
    h, s, v, std, coh, ev, y = [f[k] for k in ('h', 's', 'v', 'std', 'coh', 'ev', 'y')]
    smooth = 1 - sstep(std, .025, .06); rough = sstep(std, .04, .09); low = 1 - sstep(s, .18, .32)
    o = {}
    bluish = sstep(f['cb'].astype(np.float32) - f['cr'].astype(np.float32), 4, 12)                  # langit condong biru; kain/abu-abu netral tidak
    bluish = sstep(f['cb'].astype(np.float32) - f['cr'].astype(np.float32), 4, 12)                  # langit condong biru; kain/abu-abu netral tidak
    smooth_s = 1 - sstep(std, .035, .09)                                                            # v39: awan bertekstur tetap langit (dulu .025-.06)
    sky = np.maximum(hue(f, 190, 250) * sstep(s, .10, .22), low * sstep(v, .88, .95) * np.maximum(bluish, sstep(ev, 2.0, 3.0))) * sstep(v, .45, .6) * smooth_s * (1 - sstep(y, .45, .7)) * sstep(ev, -.3, .6)
    dusk = hue(f, 190, 250) * sstep(s, .14, .28) * sstep(v, .16, .28) * smooth_s * (1 - sstep(y, .3, .5))     # langit senja redup (v39: tidak untuk gelap gulita / noise warna)
    overcast = low * sstep(v, .7, .8) * smooth_s * (1 - sstep(y, .3, .5)) * sstep(ev, .8, 1.6)           # langit mendung / putih terang
    core = connected(np.maximum(np.maximum(sky, dusk), overcast).astype(np.float32), 'top', .002)
    g_ = (core > .5).astype(np.uint8)
    if g_.any():                                                                                     # v39: tumbuh ke piksel langit lebih lemah (tepi awan) yang tersambung, kecerahan mirip inti
        vc = float(np.median(v[g_ > 0]))
        cand = ((np.maximum(np.maximum(sky, dusk), overcast) > .2) & (v > vc - .15) & (std < .05)).astype(np.uint8)
        for _ in range(4): g_ = cv2.dilate(g_, np.ones((7, 7), np.uint8)) & cand
    o['langit'] = np.maximum(core, g_.astype(np.float32) * .85)
    green = hue(f, 65, 165) * sstep(s, .18, .3) * sstep(v, .08, .16)
    o['daun'] = green * sstep(std, .012, .03)
    near = cv2.dilate((o['daun'] > .4).astype(np.float32), np.ones((15, 15), np.uint8))
    vivid = (1 - hue(f, 45, 175)) * sstep(s, .45, .65) * sstep(v, .25, .4) * rough
    o['bunga'] = np.maximum(green * sstep(std, .10, .16), vivid * near * .95)
    skin = sstep(f['cr'].astype(np.float32), 136, 142) * (1 - sstep(f['cr'].astype(np.float32), 168, 176)) * \
        sstep(f['cb'].astype(np.float32), 78, 86) * (1 - sstep(f['cb'].astype(np.float32), 122, 130))
    skin = skin * sstep(v, .3, .45) * sstep(s, .18, .28) * (1 - sstep(s, .55, .7)) * (1 - sstep(std, .03, .06))
    sm = cv2.morphologyEx((skin > .5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n_, lb_, st_, _ = cv2.connectedComponentsWithStats(sm, 8); okk = np.zeros(skin.shape, np.float32)
    for i in range(1, n_):                                                  # kayu / tembok berwarna kulit = komponen besar: ditolak
        fr = st_[i, cv2.CC_STAT_AREA] / float(sm.size)
        if .002 < fr < .02: okk[lb_ == i] = 1                              # wajah/tangan kecil; pintu kayu (> 2%) ditolak
    o['kulit'] = skin * okk
    below = cv2.warpAffine((o['kulit'] > .5).astype(np.float32), np.float32([[1, 0, 0], [0, 1, 24]]), (s.shape[1], s.shape[0]))
    o['pakaian'] = cv2.dilate(below, np.ones((31, 31), np.uint8)) * (1 - skin) * (1 - sstep(std, .08, .12)) * .6
    brown = hue(f, 12, 42, 6) * sstep(s, .22, .34) * (1 - sstep(s, .75, .85)) * sstep(v, .1, .18) * (1 - sstep(v, .72, .85))
    o['kayu'] = brown * np.maximum(sstep(coh, .3, .5) * sstep(std, .015, .03), (1 - sstep(std, .05, .09)) * sstep(std, .008, .02) * .8)   # papan polos juga kayu
    o['tanah'] = brown * (1 - sstep(coh, .3, .5)) * sstep(std, .02, .04) * sstep(y, .5, .65)
    ground = low * sstep(v, .06, .14) * (1 - sstep(v, .93, .99)) * (1 - sstep(std, .12, .18)) * sstep(y, .5, .62)
    ground = connected(ground, 'bottom', .01)
    free = 1 - sstep(gb(ground, 3), .1, .4)                                  # tanah/jalan bukan kulit atau kain
    o['kulit'] = o['kulit'] * free; o['pakaian'] = o['pakaian'] * free
    indoor = float((o['langit'] > .35).mean()) < .01 and float((o['daun'] > .35).mean()) < .03
    o['lantai' if indoor else 'jalan'] = ground
    o['bangunan'] = sstep(coh, .45, .65) * sstep(std, .025, .05) * (1 - sstep(y, .65, .8)) * (1 - green) * .85
    o['tembok'] = (1 - sstep(std, .035, .065)) * (1 - sstep(s, .4, .55)) * sstep(v, .2, .32) * sstep(y, .08, .2) * (1 - sstep(y, .55, .7)) * .7                                  # tembok tidak di sepertiga bawah
    o['batu'] = low * rough * (1 - sstep(coh, .3, .5)) * sstep(v, .08, .16) * .65
    # air: sangat ketat (dulu banyak salah positif di bayangan): biru/toska, halus, lebar, bawah, langit terlihat
    water = hue(f, 175, 235) * sstep(s, .2, .32) * sstep(v, .3, .45) * smooth * sstep(y, .5, .62)
    wm = (water > .4).astype(np.uint8); n, lb, st, _ = cv2.connectedComponentsWithStats(wm, 8)
    air = np.zeros_like(water)
    if float((o['langit'] > .35).mean()) > .03:
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] > .03 * wm.size and st[i, cv2.CC_STAT_WIDTH] > 1.5 * st[i, cv2.CC_STAT_HEIGHT]: air[lb == i] = water[lb == i]
    o['air'] = air
    spec = sstep(f['g'] - gb(f['g'], 8), .18, .3) * (1 - sstep(s, .25, .4))
    o['kaca'] = cv2.dilate(spec, np.ones((5, 5), np.uint8)) * (1 - sstep(cv2.blur(std, (31, 31)), .06, .1)) * .9
    dist = np.sqrt(((f['lab'] - f['lab'].reshape(-1, 3).mean(0)) ** 2).sum(-1)).astype(np.float32)
    yy, xx = np.mgrid[-1:1:s.shape[0] * 1j, -1:1:s.shape[1] * 1j]
    sal = gb(dist, 6) * gb(std, 6) * np.exp(-(xx ** 2 + yy ** 2) * 1.2).astype(np.float32)
    o['subjek'] = sstep(sal, float(np.percentile(sal, 94)), float(np.percentile(sal, 99))) * .5
    return o


def tonal(f):
    hi = np.maximum(sstep(f['v'], .91, .975), sstep(f['ev'], 3.0, 4.0) * sstep(f['v'], .72, .85))
    sh = sstep(-f['ev'], .8, 1.8) * (1 - sstep(f['v'], .3, .48))
    return {'cahaya': hi, 'bayangan': sh}


def from_model(cls, f, o):
    """objek dari model menimpa tebakan aturan"""
    veh = np.isin(cls, VOC_VEH); person = cls == 15; plant = cls == 16; obj = np.isin(cls, VOC_OBJ); glass = cls == 20
    any_ = veh | person | plant | obj | glass
    for k in o:
        o[k] = o[k] * (~any_)
    skin = (f['cr'] >= 137) & (f['cr'] <= 173) & (f['cb'] >= 80) & (f['cb'] <= 128) & (f['v'] > .25)
    o['kendaraan'] = veh.astype(np.float32)
    o['kulit'] = np.maximum(o.get('kulit', 0) * (~any_), (person & skin).astype(np.float32))
    o['pakaian'] = np.maximum(o.get('pakaian', 0) * (~any_), (person & ~skin).astype(np.float32))
    o['bunga'] = np.maximum(o.get('bunga', 0), plant.astype(np.float32))
    o['subjek'] = np.maximum(o.get('subjek', 0), obj.astype(np.float32))
    o['kaca'] = np.maximum(o.get('kaca', 0), glass.astype(np.float32))


def build_maps(base, ylin, mode):
    """-> (masks {kunci: float32 h x w}, teks status). Material saling eksklusif; cahaya/bayangan lapisan terpisah."""
    f = features(base, ylin); h, w = f['g'].shape
    zero = lambda: np.zeros((h, w), np.float32)
    cls = None; why = ''
    if mode in (2, 3):
        try:
            cls = tflite_classes(base)
        except Exception as e:
            why = str(e)[:200]; log('TFLite TIDAK dipakai, alasan: ' + why)
    if mode == 2 and cls is None:
        return {k: zero() for k in KEYS}, 'TFLite GAGAL -> netral (tanpa perlakuan): ' + why
    o = rules(f) if mode in (1, 3) else {k: zero() for k in KEYS if k not in TONAL}
    for k in KEYS:
        if k not in TONAL and k not in o: o[k] = zero()
    if cls is not None:
        from_model(cls, f, o)
    names = [k for k in KEYS if k not in TONAL]
    st = np.stack([o[k] for k in names]).astype(np.float32)
    best = np.argmax(st, 0); top = st.max(0)
    lab = np.where(top > .35, best, 255).astype(np.uint8)
    lab = cv2.medianBlur(lab, 9)                                              # bintik dan lubang kecil hilang; batas lebih rata
    guide = f['g'].astype(np.float32)
    masks = {}
    for i, k in enumerate(names):
        m = (lab == i).astype(np.float32)
        if m.any(): m = np.clip(R.guided(guide, m, 8, .015 ** 2), 0, 1).astype(np.float32)   # tepi mengikuti tepi gambar, tidak bocor
        masks[k] = m
    t = tonal(f)
    if 'langit' in masks:                                                    # langit terang biasa bukan 'cahaya kuat', kecuali hampir clip
        t['cahaya'] = t['cahaya'] * (1 - masks['langit'] * (1 - sstep(f['v'], .965, .995)))
    for k in TONAL:
        masks[k] = np.clip(R.guided(guide, t[k].astype(np.float32), 6, .03 ** 2), 0, 1).astype(np.float32)
    status = {1: 'Aturan bawaan', 2: 'TFLite (objek dari model + cahaya/bayangan)',
              3: 'Otomatis: TFLite + aturan' if cls is not None else 'Otomatis: jatuh ke aturan (%s)' % why}[mode]
    return masks, status


# ------------------------------------------------------------------ sesi
def ensure():
    """mask untuk sesi Studio sekarang (dihitung ulang bila mode berubah). None = mode Off / gagal"""
    global STATUS
    mode, _ = cfg()
    S = R._S
    if 'proxy' not in S: return None
    key = (id(S['proxy']), mode)
    if C.get('key') == key: return C.get('val')
    C.clear(); C['key'] = key; C['val'] = None
    if mode == 0:
        STATUS = 'Off: tanpa segmentasi dan perlakuan area'; log('semantic: mode Off'); return None
    try:
        t = time.time()
        p = dict(R.DEFAULTS)
        lin = R.cam_to_lin(S['proxy'], p)
        base = np.clip(ORIG(lin, p, {}, full=False), 0, 1).astype(np.float32)
        masks, status = build_maps(base, np.clip(R.lum(lin), 0, None), mode)
        pct = {k: 100 * float(m.mean()) for k, m in masks.items()}
        STATUS = status
        log('semantic: mode %s | aktif: %s | %.1f s' % (MODES[mode], status, time.time() - t))
        log('area: ' + ', '.join('%s %.1f%%' % (k, pct[k]) for k in KEYS if pct[k] >= .05))
        h, w = base.shape[:2]
        pm = [np.ones((h, w), np.float32)] + [np.zeros((h, w), np.float32) for _ in range(4)]
        for k, _, _, par in CATS:
            if k in TONAL: continue
            pm[0] += masks[k] * (par[0] - 1)
            for j in range(1, 5): pm[j] += masks[k] * par[j]
        sat, det, hl, cnr, lnr = pm
        hi, sh = masks['cahaya'], masks['bayangan']
        P = {k: par for k, _, _, par in CATS}
        sat *= (1 + (P['cahaya'][0] - 1) * hi) * (1 + (P['bayangan'][0] - 1) * sh)
        hl = np.maximum(hl, hi * P['cahaya'][2])
        cnr = np.maximum(cnr, np.maximum(sh * P['bayangan'][3], hi * P['cahaya'][3]))
        lnr = np.maximum(lnr, sh * P['bayangan'][4])
        det = det * (1 - .8 * sh) * (1 - hi)
        halo = np.clip(gb(hi, 14) * 2.0, 0, 1) * (1 - hi)                   # pendar di sekitar sumber terang
        if mode == 2 and status.startswith('TFLite GAGAL'): return None
        C['val'] = dict(masks=masks, pct=pct, par=[m.astype(np.float32) for m in (sat, det, hl, cnr, lnr, halo)], size=(w, h))
        L_ = cv2.cvtColor(base, cv2.COLOR_RGB2LAB)[..., 0]
        C['val']['Lb'] = cv2.GaussianBlur(L_, (0, 0), 1.5)
        C['val']['mean'] = {k: float((L_ * m).sum() / max(float(m.sum()), 1.0)) for k, m in masks.items()}
    except Exception as e:
        STATUS = 'gagal: %s' % str(e)[:160]
        log('semantic GAGAL (%s): gambar tanpa perlakuan area' % str(e)[:200])
    return C['val']


def region(m, size, shape):
    """ambil wilayah CTX dari peta proxy, seukuran gambar yang dirender"""
    h, w = shape[:2]
    if _CT.v is None or _CT.v[0] == 'full':
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    _, X0, Y0, X1, Y1, Ww, Hh = _CT.v
    if (X1 - X0, Y1 - Y0) != (w, h): raise ValueError('wilayah 100%% tidak cocok (%dx%d vs %dx%d)' % (w, h, X1 - X0, Y1 - Y0))
    sx, sy = size[0] / float(Ww), size[1] / float(Hh)
    M = np.float32([[sx, 0, (X0 + .5) * sx - .5], [0, sy, (Y0 + .5) * sy - .5]])
    return cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def treat(e, d, full):
    sat, det, hl, cnr, lnr, halo = [region(m, d['size'], e.shape) * 1.0 for m in d['par']]
    s = STRENGTH
    ycc = cv2.cvtColor(np.clip(e, 0, 1).astype(np.float32), cv2.COLOR_RGB2YCrCb)
    Y = ycc[..., 0].copy()
    sg = 2.0 if full else 1.0
    for c in (1, 2):
        ch = ycc[..., c]
        ch = ch + s * np.clip(cnr, 0, 1) * (gb(ch, 2 * sg) - ch)
        ycc[..., c] = .5 + (ch - .5) * (1 + s * (sat - 1))
    if full and float(lnr.max()) > .01:
        Y += s * np.clip(lnr, 0, 1) * (R.guided(Y, Y, 3, .025 ** 2) - Y)
    if full:
        x = Y - gb(Y, 1.2)
        tau = max(float(np.median(np.abs(x[::4, ::4]))) * 2.0, .004)          # setara noise: tidak dikuatkan
        x = x * sstep(np.abs(x), .5 * tau, 2 * tau)
        k = np.ones((3, 3), np.uint8); lo = cv2.erode(Y, k); hh = cv2.dilate(Y, k); mg = .1 * (hh - lo)
        Y = np.clip(Y + s * det * x, lo - mg, hh + mg)                        # anti-halo
    Y -= s * .06 * halo * sstep(Y, .08, .3) * (1 - sstep(Y, .75, .95))        # redam pendar (bloom)
    knee = .78
    Y = np.where(Y > knee, knee + (Y - knee) * (1 - .3 * s * np.clip(hl, 0, 1)), Y)
    ycc[..., 0] = np.clip(Y, 0, 1)
    out = np.clip(cv2.cvtColor(ycc.astype(np.float32), cv2.COLOR_YCrCb2RGB), 0, 1)
    mx = cmax(out)
    soft = np.where(mx > .94, .94 + .055 * np.tanh((mx - .94) / .055), mx)    # bahu anti-clipping
    return (out * (soft / np.maximum(mx, 1e-6))[..., None]).astype(np.float32)


AREA_PARAMS = ('sat', 'satd', 'satb', 'con', 'rng', 'det', 'lum', 'hue', 'grad')
SKY = dict(a_langit_gstr=0.0, a_langit_gang=270.0, a_langit_ghue=265.0, a_langit_gpos=0.5, wp_gstr=0.0, wp_gang=270.0, wp_ghue=265.0, wp_gpos=0.5)


def sky_ramp(d, ang, pos, m=None):
    """ramp 0..1 pada arah 'ang' derajat (0 = kanan, 90 = bawah, 270 = atas), dinormalkan ke luas mask (langit atau area titik putih); dihitung di proxy"""
    if m is None: m = d['masks']['langit']
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = xx * np.cos(np.radians(ang)) + yy * np.sin(np.radians(ang))
    sel = m > .5
    if sel.sum() < 50: return None
    lo, hi = np.percentile(t[sel], [2, 98])
    t = np.clip((t - lo) / max(hi - lo, 1.0), 0, 1)
    return np.clip(t + (0.5 - pos), 0, 1).astype(np.float32)


def user_treat(e, d, p, full):
    """pengaturan pengguna per area (kunci a_<area>_<param>), di ruang Lab, dibatasi mask area"""
    used = [k for k in KEYS if any(abs(p.get('a_%s_%s' % (k, n), 0.0)) > 1e-3 for n in AREA_PARAMS)]
    gstr = p.get('a_langit_gstr', 0.0); wstr = p.get('wp_gstr', 0.0)
    if not used and gstr <= 1e-3 and wstr <= 1e-3: return e
    lab = cv2.cvtColor(np.clip(e, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0].copy(), lab[..., 1].copy(), lab[..., 2].copy()
    scale = max(1.0, max(L.shape) / 900.0)
    for k in used:
        w = np.clip(region(d['masks'][k], d['size'], e.shape), 0, 1).astype(np.float32)
        if float(w.max()) < .05: continue
        g = lambda n: float(p.get('a_%s_%s' % (k, n), 0.0))
        # rata-rata area dari proxy yang sama untuk preview, 100% dan simpan
        mean = d.setdefault('mean', {}).get(k)
        if mean is None:
            if _CT.v is not None and _CT.v[0] == 'full':
                mean = float((L * w).sum() / max(float(w.sum()), 1.0)); d['mean'][k] = mean
            else: mean = 50.0
        L2 = L; a2 = a; b2 = b
        if g('rng') != 0:                                                   # + = rentang dipadatkan, - = dilebarkan; detail tetap
            base = R.guided(L / 100, L / 100, max(int(8 * scale), 2), .1 ** 2) * 100
            L2 = L2 + (mean - base) * 0.5 * g('rng')
        if g('con') != 0: L2 = mean + (L2 - mean) * (1 + 0.6 * g('con'))
        if g('det') != 0:
            hp = L - cv2.GaussianBlur(L, (0, 0), 1.5 * scale)
            L2 = L2 + 1.5 * g('det') * hp * sstep(np.abs(hp), .4, 1.6)
        if g('lum') != 0: L2 = L2 + 20 * g('lum') * sstep(L, 1, 15)          # hitam pekat tidak diangkat
        k_c = (1 + g('sat')) * (1 + g('satd') * (1 - sstep(L, 25, 55))) * (1 + g('satb') * sstep(L, 45, 75))
        k_c = np.maximum(k_c, 0)
        a2 = a2 * k_c; b2 = b2 * k_c
        if g('hue') != 0:
            t = np.radians(45 * g('hue')); a2, b2 = a2 * np.cos(t) - b2 * np.sin(t), a2 * np.sin(t) + b2 * np.cos(t)
        if g('grad') != 0: b2 = b2 + 14 * g('grad') * np.clip((L - 50) / 40, -1, 1)     # terang hangat, gelap sejuk
        L = L + w * (L2 - L); a = a + w * (a2 - a); b = b + w * (b2 - b)
    def grad(w, ramp, gs, hue_deg):
        """gradasi buatan: warna dan gelap-terang di sepanjang ramp, hanya di dalam mask w"""
        t = region(ramp, d['size'], e.shape).astype(np.float32); th = np.radians(hue_deg); k = w * gs * t
        return k * (35 * np.cos(th)), k * (35 * np.sin(th)), k, w * gs * (6 * (1 - t) - 14 * t) * sstep(L, 5, 30)
    if gstr > 1e-3:
        ramp = sky_ramp(d, p.get('a_langit_gang', 270.0), p.get('a_langit_gpos', .5))
        if ramp is not None:
            w = np.clip(region(d['masks']['langit'], d['size'], e.shape), 0, 1).astype(np.float32)
            ta, tb, k, dl = grad(w, ramp, gstr, p.get('a_langit_ghue', 265.0))
            a = a + (ta - k * a) * .8; b = b + (tb - k * b) * .8; L = L + dl
    if wstr > 1e-3 and d.get('Lb') is not None:                                # v39: gradasi di area TITIK PUTIH (langit terang masuk ke area ini)
        lthr = 88.0 - 38.0 * p.get('wp_rng', 0.5)
        wm = sstep(d['Lb'] - lthr, 0, max(100.0 - lthr, 1.0))
        ramp = sky_ramp(d, p.get('wp_gang', 270.0), p.get('wp_gpos', .5), wm)
        if ramp is not None:
            w = np.clip(region(wm, d['size'], e.shape), 0, 1).astype(np.float32)
            ta, tb, k, dl = grad(w, ramp, wstr, p.get('wp_ghue', 265.0))
            a = a + (ta - k * a) * .8; b = b + (tb - k * b) * .8; L = L + dl
    out = np.stack([np.clip(L, 0, 100), a, b], -1).astype(np.float32)
    return np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2RGB), 0, 1)


def overlay(e, d):
    out = np.clip(e, 0, 1).astype(np.float32).copy()
    h, w = out.shape[:2]
    get = lambda k: np.clip(region(d['masks'][k], d['size'], out.shape), 0, 1)[..., None]
    col = {k: np.array(c, np.float32) / 255 for k, _, c, _ in CATS}
    for k in KEYS:
        if k in TONAL: continue
        m = get(k)
        out += .55 * m * (col[k] - out)
    yy, xx = np.mgrid[0:h, 0:w]
    stripe = (((xx + yy) % 12) < 4)[..., None]
    out += get('bayangan') * stripe * .85 * (col['bayangan'] - out)          # bayangan: arsir di atas material
    out += .7 * get('cahaya') * (col['cahaya'] - out)
    return out.astype(np.float32)


def legend(width, d):
    cols = 3; rows = (len(CATS) + cols - 1) // cols
    img = np.zeros((rows * 30 + 40, width, 3), np.uint8)   # putText butuh uint8
    cv2.putText(img, 'arsir = bayangan', (10, rows * 30 + 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (200, 200, 200), 1, cv2.LINE_AA)
    for i, (k, name, c, _) in enumerate(CATS):
        x = (i % cols) * (width // cols) + 10; y = (i // cols) * 30 + 8
        cv2.rectangle(img, (x, y), (x + 20, y + 20), c, -1)
        pc = d['pct'][k] if d else 0
        cv2.putText(img, '%s %.1f%%' % (name, pc), (x + 28, y + 16), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    return img.astype(np.float32) / 255


def debug(js, out_jpg, out_txt):
    """panel: tanpa perlakuan | dengan perlakuan | overlay, + legenda; catatan teks terpisah. Tidak menyentuh hasil utama."""
    mode, _ = cfg()
    d = ensure()
    p = R.params(js); G = R._globals(p)
    plain = np.clip(ORIG(R.cam_to_lin(R._S['proxy'], p), p, G, full=False), 0, 1).astype(np.float32)
    done = user_treat(treat(plain, d, False), d, p, False) if d else plain
    ov = overlay(done, d) if d else plain
    h = plain.shape[0]; gap = np.zeros((h, 6, 3), np.float32)
    panel = np.concatenate([plain, gap, done, gap, ov], 1)
    top = np.zeros((36, panel.shape[1], 3), np.uint8)
    cv2.putText(top, 'tanpa perlakuan | dengan perlakuan | overlay  -  mode %s' % MODES[mode], (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1, cv2.LINE_AA)
    R.write_jpg(np.concatenate([top.astype(np.float32) / 255, panel, legend(panel.shape[1], d)], 0), out_jpg, 92)
    with open(out_txt, 'w') as f:
        f.write('mode: %s\naktif: %s\nukuran penuh: %dx%d\n' % (MODES[mode], STATUS, R._S['cam'].shape[1], R._S['cam'].shape[0]))
        if d: f.write(''.join('%s: %.2f%%\n' % (n, d['pct'][k]) for k, n, _, _ in CATS))
        f.write('parameter: %s\n' % js)


def install(mod):
    global R
    R = mod
    if getattr(mod, '_areas_on', False): return
    mod._areas_on = True
    mod.DEFAULTS.update({'a_%s_%s' % (k, n): 0.0 for k in KEYS for n in AREA_PARAMS}); mod.DEFAULTS.update(SKY)
    o_render, o_open, o_close, o_prev, o_crop, o_save, o_glob = (mod.render_img, mod.open_dng, mod.close, mod.preview,
                                                                 mod.crop, mod.save, mod._globals)

    def render_img(x, p, G, full=False, r=None, H=None):
        e = o_render(x, p, G, full=full, r=r, H=H)
        if _CT.v is None: return e
        d = C.get('val')
        if d is None or cfg()[0] == 0: return e
        try:
            out = user_treat(treat(e, d, full), d, p, full)
            if cfg()[1] and not C.get('saving'): out = overlay(out, d)
            return out
        except Exception as ex:
            log('perlakuan area gagal (%s): gambar tanpa perlakuan' % str(ex)[:160]); return e

    def with_ctx(ctx, fn, *a, **k):
        _CT.v = ctx
        try: return fn(*a, **k)
        finally: _CT.v = None

    def open_dng(path, scale=1.0):
        C.clear()
        r = o_open(path, scale)
        ensure()
        return r

    def close():
        C.clear()
        return o_close()

    def _globals(p):
        old, _CT.v = _CT.v, None
        try: return o_glob(p)
        finally: _CT.v = old

    def preview(js, out):
        ensure()
        return with_ctx(('full',), o_prev, js, out)

    def crop(js, fx, fy, out, size=900, margin=96):
        ensure()
        Hh, Ww = mod._S['cam'].shape[:2]
        x0 = int(np.clip(int(fx * Ww) - size // 2, 0, max(Ww - size, 0))); y0 = int(np.clip(int(fy * Hh) - size // 2, 0, max(Hh - size, 0)))
        box = ('crop', max(0, x0 - margin), max(0, y0 - margin), min(Ww, x0 + size + margin), min(Hh, y0 + size + margin), Ww, Hh)
        return with_ctx(box, o_crop, js, fx, fy, out, size, margin)

    def save(js, out):
        """v36: SELALU resolusi penuh, dirender per potongan bertumpang tindih (memori terbatas), sambungan dibaurkan.
        v40: potongan dirender paralel (gpu.workers()); penjumlahan tetap berurutan agar hasil sama persis dengan satu pekerja."""
        ensure(); C['saving'] = True
        try:
            p = mod.params(js); G = _globals(p)
            cam = mod._S['cam']; H, W = cam.shape[:2]; big = max(H, W)
            nw = gpu.workers(); tile = TILE                                          # ukuran potongan tetap: hasil tidak bergantung jumlah pekerja
            res = np.zeros((H, W, 3), np.float32); tot = np.zeros((H, W), np.float32)
            boxes = [(y, x) for y in range(0, H, tile) for x in range(0, W, tile)]

            def ramp(a0, a1, n):                       # bobot 1 di inti, turun linear di pita baur ke arah tetangga
                c = np.arange(a0, a1, dtype=np.float32) + .5
                up = np.clip((c - a0) / (2.0 * FEATHER), 0, 1) if a0 > 0 else 1.0
                dn = np.clip((a1 - c) / (2.0 * FEATHER), 0, 1) if a1 < n else 1.0
                return (np.ones_like(c) * up * dn).astype(np.float32)

            def work(box):
                y, x = box
                y0, y1 = max(0, y - FEATHER), min(H, y + tile + FEATHER); x0, x1 = max(0, x - FEATHER), min(W, x + tile + FEATHER)
                Y0, Y1 = max(0, y0 - MARGIN), min(H, y1 + MARGIN); X0, X1 = max(0, x0 - MARGIN), min(W, x1 + MARGIN)
                _CT.v = ('crop', X0, Y0, X1, Y1, W, H)
                try:
                    t = mod.denoise(mod.cam_to_lin(cam[Y0:Y1, X0:X1], p, off=(X0, Y0), full=(W, H)), p)
                    e = mod.render_img(t, p, G, full=True, r=max(8, int(0.02 * big)), H=big)
                finally:
                    _CT.v = None
                e = e[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
                wt = ramp(y0, y1, H)[:, None] * ramp(x0, x1, W)[None, :]
                return y0, y1, x0, x1, e * wt[..., None], wt

            t0 = time.time()
            with ThreadPoolExecutor(max_workers=nw) as ex:
                futs = [ex.submit(work, b) for b in boxes]
                for k, fu in enumerate(futs):                                      # urutan tetap -> penjumlahan deterministik
                    y0, y1, x0, x1, ew, wt = fu.result()
                    res[y0:y1, x0:x1] += ew; tot[y0:y1, x0:x1] += wt; del ew, wt
                    futs[k] = None
                    if k % 4 == 0 or k + 1 == len(boxes): log('simpan: potongan %d/%d (%d pekerja)' % (k + 1, len(boxes), nw))
            res /= tot[..., None]; del tot
            mod.write_jpg(res, out, 95, dither=True)
            Yf = mod.lum(res[::4, ::4]); log('resolusi penuh %dx%d, render %.0f s' % (W, H, time.time() - t0))
            log('done: p1 %.3f median %.3f p99 %.3f' % tuple(np.percentile(Yf, [1, 50, 99])))
        finally:
            _CT.v = None; C['saving'] = False

    global ORIG
    ORIG = o_render
    mod.render_img, mod.open_dng, mod.close, mod.preview, mod.crop, mod.save, mod._globals = render_img, open_dng, close, preview, crop, save, _globals
