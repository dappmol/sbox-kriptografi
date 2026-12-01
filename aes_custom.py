"""AES-128 (mode CBC, padding PKCS#7) yang S-box-nya bisa diganti."""
import os


def _xtime(a):
    a <<= 1
    return (a ^ 0x11B) & 0xFF if a & 0x100 else a


def _mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a = _xtime(a)
        b >>= 1
    return r


class AES128:
    def __init__(self, key: bytes, sbox):
        assert len(key) == 16, "Kunci harus 16 byte"
        self.S = list(sbox)
        self.Si = [0] * 256
        for i, v in enumerate(self.S):
            self.Si[v] = i
        self.rk = self._expand(key)

    def _expand(self, key):
        rcon = [1, 2, 4, 8, 16, 32, 64, 128, 27, 54]
        w = [list(key[4 * i:4 * i + 4]) for i in range(4)]
        for i in range(4, 44):
            t = w[i - 1][:]
            if i % 4 == 0:
                t = t[1:] + t[:1]
                t = [self.S[b] for b in t]
                t[0] ^= rcon[i // 4 - 1]
            w.append([a ^ b for a, b in zip(w[i - 4], t)])
        return [sum(w[4 * r:4 * r + 4], []) for r in range(11)]

    @staticmethod
    def _shift(s, inv=False):
        o = [0] * 16
        for c in range(4):
            for r in range(4):
                src = (c + r) % 4 if not inv else (c - r) % 4
                o[4 * c + r] = s[4 * src + r]
        return o

    @staticmethod
    def _mix(s, inv=False):
        m = [14, 11, 13, 9] if inv else [2, 3, 1, 1]
        o = []
        for c in range(4):
            col = s[4 * c:4 * c + 4]
            for r in range(4):
                v = 0
                for k in range(4):
                    v ^= _mul(col[k], m[(k - r) % 4])
                o.append(v)
        return o

    def encrypt_block(self, b):
        s = [x ^ k for x, k in zip(b, self.rk[0])]
        for r in range(1, 11):
            s = [self.S[x] for x in s]
            s = self._shift(s)
            if r != 10:
                s = self._mix(s)
            s = [x ^ k for x, k in zip(s, self.rk[r])]
        return bytes(s)

    def decrypt_block(self, b):
        s = [x ^ k for x, k in zip(b, self.rk[10])]
        for r in range(9, -1, -1):
            s = self._shift(s, inv=True)
            s = [self.Si[x] for x in s]
            s = [x ^ k for x, k in zip(s, self.rk[r])]
            if r != 0:
                s = self._mix(s, inv=True)
        return bytes(s)

    def encrypt_cbc(self, data: bytes, iv: bytes):
        p = 16 - len(data) % 16
        data += bytes([p]) * p
        out, prev = b"", iv
        for i in range(0, len(data), 16):
            prev = self.encrypt_block(bytes(a ^ b for a, b in zip(data[i:i + 16], prev)))
            out += prev
        return out

    def decrypt_cbc(self, data: bytes, iv: bytes):
        out, prev = b"", iv
        for i in range(0, len(data), 16):
            blk = data[i:i + 16]
            out += bytes(a ^ b for a, b in zip(self.decrypt_block(blk), prev))
            prev = blk
        p = out[-1]
        if not 1 <= p <= 16 or out[-p:] != bytes([p]) * p:
            raise ValueError("Padding salah (kunci/IV/S-box tidak cocok)")
        return out[:-p]


def kdf(text: str) -> bytes:
    """Ubah teks kunci jadi 16 byte (dipotong / diisi nol)."""
    return text.encode("utf-8")[:16].ljust(16, b"\0")


def random_iv():
    return os.urandom(16)
