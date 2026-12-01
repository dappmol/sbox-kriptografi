import numpy as np
import pandas as pd
import streamlit as st

from sbox import (AES_POLY, C_AES, K_AES_ROW0, bic_nl, bic_sac, build_sbox,
                  circulant, dap, fixed_points, inverse_sbox, inverse_table,
                  irreducible_polys, is_balanced, is_bijective, lap,
                  nonlinearity, rank_gf2, sac_matrix)
from aes_custom import AES128, kdf, random_iv

st.set_page_config(page_title="S-box Kriptografi", page_icon="🔐", layout="wide")

# ------------------------------------------------------------ util
def poly_str(p):
    terms = []
    for i in range(8, -1, -1):
        if p >> i & 1:
            terms.append("1" if i == 0 else ("x" if i == 1 else f"x^{i}"))
    return " + ".join(terms)


def hex_df(S):
    df = pd.DataFrame(np.array(S).reshape(16, 16),
                      index=[f"{i:X}" for i in range(16)],
                      columns=[f"{i:X}" for i in range(16)])
    return df.map(lambda v: f"{v:02X}")


def dec_df(S):
    return pd.DataFrame(np.array(S).reshape(16, 16))


@st.cache_data(show_spinner=False)
def full_eval(S):
    S = list(S)
    sac = float(sac_matrix(S).mean())
    bs = float(bic_sac(S))
    e = {"NL": int(nonlinearity(S)), "SAC": sac, "BIC-NL": int(bic_nl(S)),
         "BIC-SAC": bs, "LAP": float(lap(S)), "DAP": float(dap(S))}
    e["S"] = (abs(sac - .5) + abs(bs - .5)) / 2
    e["SV"] = (120 - e["NL"]) + abs(.5 - sac) + (120 - e["BIC-NL"]) + abs(.5 - bs)
    return e


@st.cache_data(show_spinner=False)
def explore(polys):
    rows = []
    for p in polys:
        inv = inverse_table(p)
        for r0 in range(256):
            K = circulant(r0)
            if rank_gf2(K) != 8:
                continue
            S = build_sbox(K, C_AES, p, inv)
            sac = sac_matrix(S).mean()
            bs = bic_sac(S)
            rows.append({"Polinomial": hex(p), "Baris-0 K": format(r0, "08b"),
                         "SAC": round(sac, 5), "BIC-SAC": round(bs, 5),
                         "S": round((abs(sac - .5) + abs(bs - .5)) / 2, 5),
                         "Titik tetap": len(fixed_points(S))})
    return pd.DataFrame(rows).sort_values(["S", "Titik tetap"]).reset_index(drop=True)


POLYS = irreducible_polys()
AES_SBOX = build_sbox(circulant(K_AES_ROW0))
SBOX44 = build_sbox(circulant(0b01010111))

# ------------------------------------------------------------ sidebar
st.sidebar.title("🔐 Konfigurasi S-box")
st.sidebar.caption("S(x) = K · x⁻¹ ⊕ C  (mod 2)")
poly = st.sidebar.selectbox(
    "Polinomial irredusibel", POLYS, index=POLYS.index(0x1C3),
    format_func=lambda p: f"{hex(p).upper().replace('X', 'x')}  ({poly_str(p)})")
k_row = st.sidebar.text_input("Baris pertama matriks afin K (8 bit)", "00011111")
c_hex = st.sidebar.text_input("Konstanta C (hex)", "63")
st.sidebar.caption("Default = S-box usulan: polinomial 0x1C3, K = 00011111, C = 0x63. "
                   "AES asli: 0x11B, 10001111, 63.")

try:
    assert len(k_row) == 8 and set(k_row) <= {"0", "1"}
    K = circulant(int(k_row, 2))
    C = int(c_hex, 16)
    assert 0 <= C <= 255
except Exception:
    st.error("Input tidak valid: K harus 8 digit 0/1, C harus hex 00–FF.")
    st.stop()

invertible = rank_gf2(K) == 8
S = build_sbox(K, C, poly)

st.title("Konstruksi S-box — Modifikasi AES S-box")
st.caption("Metode: eksplorasi polinomial irredusibel & matriks afin "
           "(acuan: Alamsyah dkk., Nonlinear Dynamics, 2025)")

tab1, tab2, tab3, tab4 = st.tabs(["① Konstruksi S-box", "② Uji Kekuatan",
                                  "③ Eksplorasi Kandidat", "④ Demo Enkripsi AES"])

# ------------------------------------------------------------ tab 1
with tab1:
    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader("Matriks afin K")
        st.dataframe(pd.DataFrame(K), hide_index=True)
        st.write(f"**Polinomial:** {poly_str(poly)}")
        st.write(f"**Konstanta C:** 0x{C:02X} = {C:08b}")
        bal, bij = is_balanced(S), is_bijective(S)
        st.write(f"Matriks K invertible: {'✅' if invertible else '❌'}")
        st.write(f"Uji balance: {'✅ lolos' if bal else '❌ gagal'}")
        st.write(f"Uji bijektif: {'✅ lolos' if bij else '❌ gagal'}")
        st.write(f"Titik tetap S(x)=x: **{len(fixed_points(S))}**")
        if not (bal and bij):
            st.error("Kandidat ini BUKAN S-box yang valid. Pilih K dengan jumlah bit 1 ganjil.")
    with c2:
        st.subheader("Contoh perhitungan")
        x = st.number_input("Input x (0–255)", 0, 255, 15)
        inv = inverse_table(poly)
        st.markdown(f"""
1. x = **{x}** = `{x:08b}`
2. Invers multiplikatif di GF(2⁸) mod ({poly_str(poly)}): x⁻¹ = **{inv[x]}** = `{inv[x]:08b}`
3. Transformasi afin: K · x⁻¹ ⊕ C = **{S[x]}** = `{S[x]:08b}` (0x{S[x]:02X})
""")
    st.subheader("Tabel S-box")
    fmt = st.radio("Format", ["Heksadesimal", "Desimal"], horizontal=True)
    st.dataframe(hex_df(S) if fmt == "Heksadesimal" else dec_df(S), width="stretch")
    st.subheader("Tabel invers S-box")
    if bij:
        st.dataframe(hex_df(inverse_sbox(S)), width="stretch")
    st.download_button("Unduh S-box (CSV)", dec_df(S).to_csv(index=False, header=False),
                       "sbox.csv", "text/csv")

# ------------------------------------------------------------ tab 2
with tab2:
    if not is_bijective(S):
        st.warning("S-box tidak valid, uji kekuatan tidak dijalankan.")
    else:
        with st.spinner("Menghitung NL, SAC, BIC, LAP, DAP..."):
            e = full_eval(tuple(S))
            ea = full_eval(tuple(AES_SBOX))
            e44 = full_eval(tuple(SBOX44))
        m = st.columns(6)
        m[0].metric("NL", e["NL"], help="Ideal mendekati 120; AES 112")
        m[1].metric("SAC", f"{e['SAC']:.5f}", f"{e['SAC']-0.5:+.5f} dari ideal 0.5", delta_color="off")
        m[2].metric("BIC-NL", e["BIC-NL"])
        m[3].metric("BIC-SAC", f"{e['BIC-SAC']:.5f}", f"{e['BIC-SAC']-0.5:+.5f} dari ideal 0.5", delta_color="off")
        m[4].metric("LAP", f"{e['LAP']:.4f}", help="Makin kecil makin tahan serangan linear")
        m[5].metric("DAP", f"{e['DAP']:.6f}", help="Makin kecil makin tahan serangan diferensial")

        st.subheader("Perbandingan")
        comp = pd.DataFrame([dict(**{"S-box": "AES (standar)"}, **ea),
                             dict(**{"S-box": "S-box44 (jurnal)"}, **e44),
                             dict(**{"S-box": "S-box ini"}, **e)])
        st.dataframe(comp.style.format({"SAC": "{:.5f}", "BIC-SAC": "{:.5f}", "LAP": "{:.4f}",
                                        "DAP": "{:.6f}", "S": "{:.5f}", "SV": "{:.5f}"}),
                     hide_index=True, width="stretch")
        st.caption("S = (|SAC−0.5| + |BIC-SAC−0.5|)/2 ; SV = (120−NL) + |0.5−SAC| + "
                   "(120−BIC-NL) + |0.5−BIC-SAC|. Untuk keduanya, makin kecil makin baik.")

        st.subheader("Matriks SAC (baris = bit input, kolom = bit output)")
        sac = pd.DataFrame(sac_matrix(S), index=[f"in b{i}" for i in range(8)],
                           columns=[f"out b{j}" for j in range(8)])
        st.dataframe(sac.style.format("{:.4f}").background_gradient(cmap="coolwarm", vmin=0.4, vmax=0.6),
                     width="stretch")

# ------------------------------------------------------------ tab 3
with tab3:
    st.write("Menguji semua matriks afin sirkulan invertible (128 buah) untuk polinomial terpilih, "
             "lalu mengurutkan berdasarkan nilai S (terbaik di atas).")
    mode = st.radio("Ruang pencarian", ["Polinomial terpilih saja (128 kandidat)",
                                        "Semua 30 polinomial (3.840 kandidat, ±30 detik)"])
    if st.button("Jalankan eksplorasi"):
        polys = tuple(POLYS) if mode.startswith("Semua") else (poly,)
        with st.spinner("Menguji kandidat..."):
            df = explore(polys)
        st.success(f"{len(df)} kandidat valid (lolos balance & bijektif).")
        st.dataframe(df.head(50), width="stretch")
        st.download_button("Unduh hasil (CSV)", df.to_csv(index=False), "eksplorasi.csv", "text/csv")

# ------------------------------------------------------------ tab 4
with tab4:
    st.write("Enkripsi teks dengan AES-128 mode CBC, tetapi tabel SubBytes diganti S-box dari tab ①.")
    if not is_bijective(S):
        st.warning("S-box tidak valid, tidak bisa dipakai untuk enkripsi.")
    else:
        if "iv" not in st.session_state:
            st.session_state.iv = random_iv().hex()
        c1, c2 = st.columns(2)
        key = c1.text_input("Kunci (maks 16 karakter)", "KunciRahasia2026")
        iv_hex = c2.text_input("IV (32 digit hex)", st.session_state.iv)
        plain = st.text_area("Plaintext", "Halo, ini pesan rahasia untuk tugas kriptografi.")
        try:
            iv = bytes.fromhex(iv_hex)
            assert len(iv) == 16
        except Exception:
            st.error("IV harus 32 digit hex.")
            st.stop()
        cipher = AES128(kdf(key), S)
        ct = cipher.encrypt_cbc(plain.encode("utf-8"), iv)
        ct_aes = AES128(kdf(key), AES_SBOX).encrypt_cbc(plain.encode("utf-8"), iv)
        st.write("**Ciphertext (S-box ini):**")
        st.code(ct.hex().upper())
        st.write("**Ciphertext (S-box AES standar, pembanding):**")
        st.code(ct_aes.hex().upper())
        st.write("**Hasil dekripsi:**")
        st.code(cipher.decrypt_cbc(ct, iv).decode("utf-8"))

        st.divider()
        st.write("**Dekripsi ciphertext sendiri**")
        ct_in = st.text_input("Ciphertext (hex)")
        if ct_in:
            try:
                st.success(cipher.decrypt_cbc(bytes.fromhex(ct_in.strip()), iv).decode("utf-8"))
            except Exception as ex:
                st.error(f"Gagal dekripsi: {ex}")
