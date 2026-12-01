"""
Konstruksi & evaluasi S-box berbasis modifikasi AES
(mengikuti metode Alamsyah dkk., Nonlinear Dyn 2025;113:3869-3890).

S(x) = K . x^{-1} + C  (mod 2)
  - x^{-1} : invers multiplikatif di GF(2^8) modulo polinomial irredusibel
  - K      : matriks afin 8x8 biner (harus invertible agar S-box bijektif)
  - C      : konstanta 8-bit
Konvensi bit sama dengan jurnal: vektor kolom ditulis LSB di atas (bit 0).
"""
import numpy as np

AES_POLY = 0x11B                     # x^8 + x^4 + x^3 + x + 1
C_AES = 0x63                         # 01100011
K_AES_ROW0 = 0b10001111              # baris pertama K_AES (dibaca kiri->kanan)


# ---------------------------------------------------------------- GF(2^8)
def gf_mul(a, b, poly):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & 0x100:
            a ^= poly
        b >>= 1
    return r


def is_irreducible(poly):
    """Cek polinomial derajat 8 irredusibel (tidak punya faktor derajat 1..4)."""
    def pmod(a, b):
        db = b.bit_length() - 1
        while a and a.bit_length() - 1 >= db:
            a ^= b << (a.bit_length() - 1 - db)
        return a
    for d in range(2, 1 << 5):          # semua polinomial derajat 1..4
        if pmod(poly, d) == 0:
            return False
    return True


def irreducible_polys():
    return [p for p in range(0x100, 0x200) if is_irreducible(p)]


def inverse_table(poly):
    inv = [0] * 256
    for a in range(1, 256):
        for b in range(1, 256):
            if gf_mul(a, b, poly) == 1:
                inv[a] = b
                break
    return inv


# ---------------------------------------------------------------- matriks afin
def row_bits(row_int):
    """Baris matriks ditulis seperti di jurnal (kiri = kolom 0)."""
    return [(row_int >> (7 - j)) & 1 for j in range(8)]


def circulant(row0):
    """Matriks sirkulan: tiap baris = baris sebelumnya digeser 1 ke kanan."""
    rows, r = [], row0
    for _ in range(8):
        rows.append(row_bits(r))
        r = ((r >> 1) | ((r & 1) << 7)) & 0xFF
    return np.array(rows, dtype=np.uint8)


def rank_gf2(M):
    M = M.copy() % 2
    r = 0
    for c in range(M.shape[1]):
        piv = [i for i in range(r, M.shape[0]) if M[i, c]]
        if not piv:
            continue
        M[[r, piv[0]]] = M[[piv[0], r]]
        for i in range(M.shape[0]):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        r += 1
    return r


def affine(K, x, c):
    xb = np.array([(x >> i) & 1 for i in range(8)], dtype=np.uint8)   # LSB dulu
    cb = np.array([(c >> i) & 1 for i in range(8)], dtype=np.uint8)
    yb = (K.dot(xb) + cb) % 2
    return int(sum(int(b) << i for i, b in enumerate(yb)))


def build_sbox(K, c=C_AES, poly=AES_POLY, inv=None):
    inv = inv if inv is not None else inverse_table(poly)
    return [affine(K, inv[x], c) for x in range(256)]


# ---------------------------------------------------------------- uji validitas
def is_balanced(S):
    S = np.array(S)
    return all(((S >> b) & 1).sum() == 128 for b in range(8))


def is_bijective(S):
    return sorted(S) == list(range(256))


# ---------------------------------------------------------------- uji kekuatan
def _walsh(f):
    """f: array 0/1 panjang 256 -> spektrum Walsh-Hadamard."""
    w = (1 - 2 * f.astype(np.int64)).copy()
    h = 1
    while h < 256:
        w = w.reshape(-1, 2 * h)
        a, b = w[:, :h].copy(), w[:, h:].copy()
        w[:, :h], w[:, h:] = a + b, a - b
        w = w.reshape(-1)
        h *= 2
    return w


def _nl(f):
    return 128 - np.abs(_walsh(f)).max() // 2


def bits_of(S):
    S = np.array(S)
    return [(S >> b) & 1 for b in range(8)]


def nonlinearity(S):
    return min(_nl(f) for f in bits_of(S))


def sac_matrix(S):
    S = np.array(S)
    x = np.arange(256)
    M = np.zeros((8, 8))
    for i in range(8):
        d = S ^ S[x ^ (1 << i)]
        for j in range(8):
            M[i, j] = ((d >> j) & 1).mean()
    return M


def bic_nl(S):
    f = bits_of(S)
    return min(_nl(f[j] ^ f[k]) for j in range(8) for k in range(j + 1, 8))


def bic_sac(S):
    S = np.array(S)
    x = np.arange(256)
    vals = []
    for j in range(8):
        for k in range(j + 1, 8):
            tot = 0.0
            for i in range(8):
                d = S ^ S[x ^ (1 << i)]
                tot += (((d >> j) ^ (d >> k)) & 1).mean()
            vals.append(tot / 8)
    return float(np.mean(vals))


def lap(S):
    S = np.array(S)
    best = 0
    for b in range(1, 256):
        g = np.array([bin(v & b).count("1") & 1 for v in S])
        best = max(best, np.abs(_walsh(g)).max() // 2)
    return best / 256


def dap(S):
    S = np.array(S)
    x = np.arange(256)
    best = 0
    for dx in range(1, 256):
        best = max(best, np.bincount(S ^ S[x ^ dx], minlength=256).max())
    return best / 256


def fixed_points(S):
    return [x for x in range(256) if S[x] == x]


def evaluate(S):
    sac = sac_matrix(S).mean()
    bs = bic_sac(S)
    return {
        "NL": int(nonlinearity(S)),
        "SAC": round(float(sac), 5),
        "BIC-NL": int(bic_nl(S)),
        "BIC-SAC": round(bs, 5),
        "LAP": lap(S),
        "DAP": dap(S),
        "S_value": round((abs(sac - 0.5) + abs(bs - 0.5)) / 2, 5),   # Pers. (9)
    }


def inverse_sbox(S):
    inv = [0] * 256
    for x, y in enumerate(S):
        inv[y] = x
    return inv


def print_table(S, hexa=False):
    for r in range(16):
        row = S[16 * r:16 * r + 16]
        print(" ".join(f"{v:02X}" if hexa else f"{v:3d}" for v in row))
