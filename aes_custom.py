"""AES-128 (implementasi T-table) dengan S-box yang bisa diganti.

- encrypt_cbc / decrypt_cbc : mode CBC + padding PKCS#7 (untuk teks)
- encrypt_image_bytes / decrypt_image_bytes : CBC dua arah tanpa padding
  (maju, lalu dibalik dan dienkripsi lagi) agar perubahan 1 piksel menyebar
  ke seluruh citra. Panjang data harus kelipatan 16 byte.
"""
import hashlib
import struct


def _mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & 0x100:
            a ^= 0x11B
        b >>= 1
    return r


class AES128:
    def __init__(self, key: bytes, sbox):
        assert len(key) == 16, "Kunci harus 16 byte"
        S = list(sbox)
        Si = [0] * 256
        for i, v in enumerate(S):
            Si[v] = i
        self.S, self.Si = S, Si

        Te0, Te1, Te2, Te3 = [], [], [], []
        Td0, Td1, Td2, Td3 = [], [], [], []
        for x in range(256):
            s = S[x]
            m2, m3 = _mul(s, 2), _mul(s, 3)
            Te0.append((m2 << 24) | (s << 16) | (s << 8) | m3)
            Te1.append((m3 << 24) | (m2 << 16) | (s << 8) | s)
            Te2.append((s << 24) | (m3 << 16) | (m2 << 8) | s)
            Te3.append((s << 24) | (s << 16) | (m3 << 8) | m2)
            t = Si[x]
            a, b, c, d = _mul(t, 14), _mul(t, 9), _mul(t, 13), _mul(t, 11)
            Td0.append((a << 24) | (b << 16) | (c << 8) | d)
            Td1.append((d << 24) | (a << 16) | (b << 8) | c)
            Td2.append((c << 24) | (d << 16) | (a << 8) | b)
            Td3.append((b << 24) | (c << 16) | (d << 8) | a)
        self.Te = (Te0, Te1, Te2, Te3)
        self.Td = (Td0, Td1, Td2, Td3)

        # ekspansi kunci (memakai S-box yang sama)
        rcon = [1, 2, 4, 8, 16, 32, 64, 128, 27, 54]
        w = list(struct.unpack(">4I", key))
        for i in range(4, 44):
            t = w[i - 1]
            if i % 4 == 0:
                t = ((t << 8) & 0xFFFFFFFF) | (t >> 24)
                t = (S[t >> 24] << 24) | (S[(t >> 16) & 255] << 16) | (S[(t >> 8) & 255] << 8) | S[t & 255]
                t ^= rcon[i // 4 - 1] << 24
            w.append(w[i - 4] ^ t)
        self.ek = w
        dk = w[:]
        for i in range(4, 40):
            v = w[i]
            dk[i] = (Td0[S[v >> 24]] ^ Td1[S[(v >> 16) & 255]] ^
                     Td2[S[(v >> 8) & 255]] ^ Td3[S[v & 255]])
        self.dk = dk

    # ------------------------------------------------------------ blok
    def _enc(self, s0, s1, s2, s3):
        Te0, Te1, Te2, Te3 = self.Te
        rk, S = self.ek, self.S
        s0 ^= rk[0]; s1 ^= rk[1]; s2 ^= rk[2]; s3 ^= rk[3]
        for r in range(4, 40, 4):
            t0 = Te0[s0 >> 24] ^ Te1[(s1 >> 16) & 255] ^ Te2[(s2 >> 8) & 255] ^ Te3[s3 & 255] ^ rk[r]
            t1 = Te0[s1 >> 24] ^ Te1[(s2 >> 16) & 255] ^ Te2[(s3 >> 8) & 255] ^ Te3[s0 & 255] ^ rk[r + 1]
            t2 = Te0[s2 >> 24] ^ Te1[(s3 >> 16) & 255] ^ Te2[(s0 >> 8) & 255] ^ Te3[s1 & 255] ^ rk[r + 2]
            t3 = Te0[s3 >> 24] ^ Te1[(s0 >> 16) & 255] ^ Te2[(s1 >> 8) & 255] ^ Te3[s2 & 255] ^ rk[r + 3]
            s0, s1, s2, s3 = t0, t1, t2, t3
        return ((S[s0 >> 24] << 24 | S[(s1 >> 16) & 255] << 16 | S[(s2 >> 8) & 255] << 8 | S[s3 & 255]) ^ rk[40],
                (S[s1 >> 24] << 24 | S[(s2 >> 16) & 255] << 16 | S[(s3 >> 8) & 255] << 8 | S[s0 & 255]) ^ rk[41],
                (S[s2 >> 24] << 24 | S[(s3 >> 16) & 255] << 16 | S[(s0 >> 8) & 255] << 8 | S[s1 & 255]) ^ rk[42],
                (S[s3 >> 24] << 24 | S[(s0 >> 16) & 255] << 16 | S[(s1 >> 8) & 255] << 8 | S[s2 & 255]) ^ rk[43])

    def _dec(self, s0, s1, s2, s3):
        Td0, Td1, Td2, Td3 = self.Td
        dk, Si = self.dk, self.Si
        s0 ^= dk[40]; s1 ^= dk[41]; s2 ^= dk[42]; s3 ^= dk[43]
        for r in range(36, 0, -4):
            t0 = Td0[s0 >> 24] ^ Td1[(s3 >> 16) & 255] ^ Td2[(s2 >> 8) & 255] ^ Td3[s1 & 255] ^ dk[r]
            t1 = Td0[s1 >> 24] ^ Td1[(s0 >> 16) & 255] ^ Td2[(s3 >> 8) & 255] ^ Td3[s2 & 255] ^ dk[r + 1]
            t2 = Td0[s2 >> 24] ^ Td1[(s1 >> 16) & 255] ^ Td2[(s0 >> 8) & 255] ^ Td3[s3 & 255] ^ dk[r + 2]
            t3 = Td0[s3 >> 24] ^ Td1[(s2 >> 16) & 255] ^ Td2[(s1 >> 8) & 255] ^ Td3[s0 & 255] ^ dk[r + 3]
            s0, s1, s2, s3 = t0, t1, t2, t3
        return ((Si[s0 >> 24] << 24 | Si[(s3 >> 16) & 255] << 16 | Si[(s2 >> 8) & 255] << 8 | Si[s1 & 255]) ^ dk[0],
                (Si[s1 >> 24] << 24 | Si[(s0 >> 16) & 255] << 16 | Si[(s3 >> 8) & 255] << 8 | Si[s2 & 255]) ^ dk[1],
                (Si[s2 >> 24] << 24 | Si[(s1 >> 16) & 255] << 16 | Si[(s0 >> 8) & 255] << 8 | Si[s3 & 255]) ^ dk[2],
                (Si[s3 >> 24] << 24 | Si[(s2 >> 16) & 255] << 16 | Si[(s1 >> 8) & 255] << 8 | Si[s0 & 255]) ^ dk[3])

    def encrypt_block(self, b):
        return struct.pack(">4I", *self._enc(*struct.unpack(">4I", b)))

    def decrypt_block(self, b):
        return struct.pack(">4I", *self._dec(*struct.unpack(">4I", b)))

    # ------------------------------------------------------------ CBC
    def _cbc_enc_raw(self, data, iv):
        n = len(data) // 4
        w = struct.unpack(f">{n}I", data)
        out = [0] * n
        p0, p1, p2, p3 = struct.unpack(">4I", iv)
        enc = self._enc
        for i in range(0, n, 4):
            p0, p1, p2, p3 = enc(w[i] ^ p0, w[i + 1] ^ p1, w[i + 2] ^ p2, w[i + 3] ^ p3)
            out[i], out[i + 1], out[i + 2], out[i + 3] = p0, p1, p2, p3
        return struct.pack(f">{n}I", *out)

    def _cbc_dec_raw(self, data, iv):
        n = len(data) // 4
        w = struct.unpack(f">{n}I", data)
        out = [0] * n
        p0, p1, p2, p3 = struct.unpack(">4I", iv)
        dec = self._dec
        for i in range(0, n, 4):
            d0, d1, d2, d3 = dec(w[i], w[i + 1], w[i + 2], w[i + 3])
            out[i], out[i + 1], out[i + 2], out[i + 3] = d0 ^ p0, d1 ^ p1, d2 ^ p2, d3 ^ p3
            p0, p1, p2, p3 = w[i], w[i + 1], w[i + 2], w[i + 3]
        return struct.pack(f">{n}I", *out)

    def encrypt_cbc(self, data: bytes, iv: bytes):
        p = 16 - len(data) % 16
        return self._cbc_enc_raw(data + bytes([p]) * p, iv)

    def decrypt_cbc(self, data: bytes, iv: bytes):
        if len(data) == 0 or len(data) % 16:
            raise ValueError("Panjang ciphertext harus kelipatan 16 byte")
        out = self._cbc_dec_raw(data, iv)
        p = out[-1]
        if not 1 <= p <= 16 or out[-p:] != bytes([p]) * p:
            raise ValueError("Padding salah (kunci/IV/S-box tidak cocok)")
        return out[:-p]

    # ------------------------------------------------------------ citra
    def encrypt_image_bytes(self, data: bytes, iv: bytes):
        assert len(data) % 16 == 0
        c1 = self._cbc_enc_raw(data, iv)
        return self._cbc_enc_raw(c1[::-1], iv)

    def decrypt_image_bytes(self, data: bytes, iv: bytes):
        c1 = self._cbc_dec_raw(data, iv)[::-1]
        return self._cbc_dec_raw(c1, iv)


def kdf(text: str) -> bytes:
    """Kunci teks -> 16 byte (SHA-256, diambil 16 byte pertama)."""
    return hashlib.sha256(text.encode("utf-8")).digest()[:16]


def iv_from_key(text: str) -> bytes:
    return hashlib.sha256(("IV|" + text).encode("utf-8")).digest()[:16]
