"""detail.py v31: redam magenta/noise bayangan -> redam noise mid-shadow -> penajaman terpisah (mikro, tepi, kontras lokal).
Membungkus hdr_render.render_img; semua kontrol 0 = keluaran identik dengan sebelumnya. Urutan penting: NR dulu, baru tajam."""
import numpy as np, cv2

NEW = dict(s_micro=0.5, s_edge=0.3, s_local=0.0, s_psh=0.6, s_phl=0.5, s_noise=1.5, nr_mg=0.0, nr_mid=0.0)
R = None


def sstep(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def gb(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def core(d, tau):
    return d * sstep(np.abs(d) / tau, .5, 2.0)


def apply(e, p, full):
    mg, mid = float(p['nr_mg']), float(p['nr_mid'])
    mi, ed, lo_ = [float(p[k]) for k in ('s_micro', 's_edge', 's_local')]
    if mg <= 0 and (not full or (mid <= 0 and mi <= 0 and ed <= 0 and lo_ <= 0)):
        return e
    ycc = cv2.cvtColor(np.clip(e, 0, 1).astype(np.float32), cv2.COLOR_RGB2YCrCb)
    Y = ycc[..., 0].copy(); h, w = Y.shape
    if mg > 0:
        s = 4 if full else 2
        sm = lambda a: cv2.resize(a, (max(w // s, 1), max(h // s, 1)), interpolation=cv2.INTER_AREA)
        gY = sm(Y)
        wd = 1 - sstep(Y, .15, .48)
        k = min(mg, 1.0) * wd
        C = []
        for c in (1, 2):
            wide = cv2.resize(R.guided(gY, sm(ycc[..., c]), 6, .03 ** 2), (w, h), interpolation=cv2.INTER_LINEAR)
            C.append(ycc[..., c] + k * (wide - ycc[..., c]) - .5)
        m = np.minimum(np.maximum(C[0], 0), np.maximum(C[1], 0))           # magenta = Cr dan Cb sama-sama positif
        cut = np.clip(mg, 0, 2) * .5 * wd * m
        ycc[..., 1], ycc[..., 2] = .5 + C[0] - cut, .5 + C[1] - cut
    if full:
        hp = Y - gb(Y, 1.0)
        sig = max(float(np.median(np.abs(hp[::3, ::3]))) * 1.48, .002)     # perkiraan noise global
        if mid > 0:
            band = sstep(Y, .02, .10) * (1 - sstep(Y, .40, .65))
            sm = R.guided(Y, Y, 3, (2.0 * sig) ** 2)
            Y = Y + min(mid, 1.0) * band * (sm - Y)
        if mi > 0 or ed > 0 or lo_ > 0:
            a, b = gb(Y, .7), gb(Y, 2.0)
            tau = max(float(p['s_noise']) * sig, 1e-4)
            d = 1.6 * mi * core(Y - a, tau) + 1.5 * ed * core(a - b, .6 * tau)
            if lo_ > 0:
                q = (max(w // 4, 1), max(h // 4, 1))
                base = cv2.resize(Y, q, interpolation=cv2.INTER_AREA)
                base = cv2.resize(R.guided(base, base, 8, .1 ** 2), (w, h), interpolation=cv2.INTER_LINEAR)
                d = d + .8 * lo_ * core(Y - base, tau)
            prot = (1 - p['s_psh'] * (1 - sstep(Y, .05, .35))) * (1 - p['s_phl'] * sstep(Y, .70, .95))
            k3 = np.ones((3, 3), np.uint8); mn = cv2.erode(Y, k3); mx = cv2.dilate(Y, k3)
            mg_ = (.10 + .22 * max(mi, ed)) * (mx - mn)                      # batas halo melebar sesuai kekuatan
            Y = np.clip(Y + d * prot, mn - mg_, mx + mg_)
    ycc[..., 0] = np.clip(Y, 0, 1)
    return np.clip(cv2.cvtColor(ycc.astype(np.float32), cv2.COLOR_YCrCb2RGB), 0, 1)


def install(mod):
    global R
    R = mod
    if getattr(mod, '_detail_on', False): return
    mod._detail_on = True
    mod.DEFAULTS.update(NEW)                 # agar params() meneruskan kunci baru
    orig = mod.render_img

    def render_img(x, p, G, full=False, r=None, H=None):
        e = orig(x, p, G, full=full, r=r, H=H)
        try:
            return apply(e, p, full)
        except Exception as ex:
            mod.LOG('detail v31 gagal (%s): dilewati' % str(ex)[:160]); return e

    mod.render_img = render_img
