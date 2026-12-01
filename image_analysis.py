"""Analisis keamanan enkripsi gambar."""
import numpy as np


def preset_image(size=256):
    """Gambar uji sintetis berwarna (RGB): latar, lingkaran, kotak, gradasi."""
    y, x = np.mgrid[0:size, 0:size]
    img = np.full((size, size), 200, np.uint8)
    c = size / 2
    r = np.hypot(x - c, y - c * 0.85)
    img[r < size * 0.38] = 60
    img[r < size * 0.22] = 150
    img[(x > size * .12) & (x < size * .32) & (y > size * .1) & (y < size * .3)] = 30
    band = y > size * 0.75
    img[band] = (x[band] * 255 // (size - 1)).astype(np.uint8)
    rgb = np.stack([img, np.roll(img, size // 6, axis=1), 255 - img], axis=-1)
    return rgb.astype(np.uint8)


def entropy(a):
    h = np.bincount(a.ravel(), minlength=256) / a.size
    h = h[h > 0]
    return float(-(h * np.log2(h)).sum())


def chi_square(a):
    h = np.bincount(a.ravel(), minlength=256)
    e = a.size / 256
    return float(((h - e) ** 2 / e).sum())


CHI_CRIT = 293.2478   # chi^2(0.05; df=255)


def correlation(ch):
    ch = ch.astype(np.float64)
    pairs = {
        "Horizontal": (ch[:, :-1], ch[:, 1:]),
        "Vertikal": (ch[:-1, :], ch[1:, :]),
        "Diagonal": (ch[:-1, :-1], ch[1:, 1:]),
    }
    out = {}
    for k, (a, b) in pairs.items():
        a, b = a.ravel(), b.ravel()
        if a.std() == 0 or b.std() == 0:
            out[k] = 1.0
        else:
            out[k] = float(np.corrcoef(a, b)[0, 1])
    return out


def npcr_uaci(c1, c2):
    c1 = c1.astype(np.int16)
    c2 = c2.astype(np.int16)
    npcr = float((c1 != c2).mean() * 100)
    uaci = float((np.abs(c1 - c2) / 255).mean() * 100)
    return npcr, uaci


def mse(a, b):
    return float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())


def encrypt_image(img, cipher, iv):
    ct = cipher.encrypt_image_bytes(np.ascontiguousarray(img).tobytes(), iv)
    return np.frombuffer(ct, np.uint8).reshape(img.shape).copy()


def decrypt_image(enc, cipher, iv):
    pt = cipher.decrypt_image_bytes(np.ascontiguousarray(enc).tobytes(), iv)
    return np.frombuffer(pt, np.uint8).reshape(enc.shape).copy()


def psnr(a, b):
    m = mse(a, b)
    return float("inf") if m == 0 else float(10 * np.log10(255 ** 2 / m))


# Nilai kritis Wu dkk. (2011), alpha = 0.05
WU = {256: (99.5693, 33.2824, 33.6447), 512: (99.5893, 33.3730, 33.5541)}


def wu_criteria(size):
    k = min(WU, key=lambda s: abs(s - size))
    return WU[k], k


def fit_image(img, max_side):
    """Perkecil agar sisi terpanjang <= max_side dan lebar/tinggi kelipatan 16."""
    from PIL import Image
    im = Image.fromarray(img)
    w, h = im.size
    s = min(1.0, max_side / max(w, h))
    w2, h2 = max(16, int(w * s) // 16 * 16), max(16, int(h * s) // 16 * 16)
    return np.array(im.resize((w2, h2)))
