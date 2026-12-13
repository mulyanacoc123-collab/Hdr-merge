"""Membuat model ONNX uji TANPA paket onnx (protobuf ditulis manual): NHWC [1,T,T,3] -> Transpose -> Conv depthwise (kernel Gauss 5x5, sigma s) -> Transpose -> NHWC.
Bukan model AI: hanya untuk menguji rantai tile + runtime di perangkat (hasilnya = gambar sedikit diburamkan, bila 'residual' aktif = sisa/detail).
Pakai: python3 tools/make_test_onnx.py out.onnx [tile] [sigma]   (tile 0 = ukuran dinamis)"""
import struct, sys, numpy as np


def v(n):                                   # varint
    o = bytearray()
    while True:
        b = n & 0x7F; n >>= 7
        if n: o.append(b | 0x80)
        else: o.append(b); return bytes(o)


def fld(num, wt, payload): return v((num << 3) | wt) + payload
def ln(num, b): return fld(num, 2, v(len(b)) + b)
def s(num, t): return ln(num, t.encode())
def i(num, n): return fld(num, 0, v(n))


def tensor(name, arr):
    arr = np.asarray(arr, np.float32)
    return b''.join([i(1, d) for d in arr.shape]) + i(2, 1) + s(8, name) + ln(9, arr.astype('<f4').tobytes())


def attr_ints(name, vals): return ln(5, s(1, name) + i(20, 7) + b''.join(i(8, x) for x in vals))
def attr_int(name, x): return ln(5, s(1, name) + i(20, 2) + i(3, x))


def node(op, ins, outs, attrs=b'', name=''):
    return ln(1, b''.join(s(1, x) for x in ins) + b''.join(s(2, x) for x in outs) + s(3, name or op) + s(4, op) + attrs)


def vinfo(name, shape):
    dims = b''.join(ln(1, i(1, d) if d > 0 else s(2, 'd%d' % k)) for k, d in enumerate(shape))
    return s(1, name) + ln(2, ln(1, i(1, 1) + ln(2, dims)))


def build(tile=0, sigma=1.0):
    k = 5; ax = np.arange(k) - k // 2; g = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * sigma ** 2)); g /= g.sum()
    w = np.tile(g[None, None], (3, 1, 1, 1)).astype(np.float32)          # [3,1,5,5] depthwise
    t = tile if tile > 0 else -1
    nodes = (node('Transpose', ['x'], ['xc'], attr_ints('perm', [0, 3, 1, 2]), 'to_nchw') +
             node('Conv', ['xc', 'w'], ['yc'], attr_ints('kernel_shape', [k, k]) + attr_ints('pads', [2, 2, 2, 2]) + attr_int('group', 3), 'blur') +
             node('Transpose', ['yc'], ['y'], attr_ints('perm', [0, 2, 3, 1]), 'to_nhwc'))
    graph = nodes + s(2, 'blur_test') + ln(5, tensor('w', w)) + ln(11, vinfo('x', [1, t, t, 3])) + ln(12, vinfo('y', [1, t, t, 3]))
    return i(1, 8) + ln(8, s(1, '') + i(2, 13)) + s(2, 'hdrmerge-test') + ln(7, graph)


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'test_blur.onnx'
    open(out, 'wb').write(build(int(sys.argv[2]) if len(sys.argv) > 2 else 0, float(sys.argv[3]) if len(sys.argv) > 3 else 1.0)); print('ditulis', out)
