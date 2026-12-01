import io
import json
import time

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from sbox import (AES_POLY, C_AES, K_AES_ROW0, _nl, bic_sac, bits_of,
                  build_sbox, circulant, dap, fixed_points, inverse_sbox,
                  inverse_table, irreducible_polys, is_balanced, is_bijective,
                  lap, rank_gf2, sac_matrix)
from aes_custom import AES128, iv_from_key, kdf
import image_analysis as ia

st.set_page_config(page_title="Konstruksi S-box & Enkripsi Citra", page_icon="🔐", layout="wide")


# =================================================================== util
def poly_str(p):
    t = []
    for i in range(8, -1, -1):
        if p >> i & 1:
            t.append("1" if i == 0 else ("x" if i == 1 else f"x^{i}"))
    return " + ".join(t)


def sbox_styled(S, hexa=True):
    df = pd.DataFrame(np.array(S).reshape(16, 16),
                      index=[f"{i:X}" for i in range(16)], columns=[f"{i:X}" for i in range(16)])
    return df.style.format("{:02X}" if hexa else "{:d}").background_gradient(cmap="viridis", vmin=0, vmax=255)


def plain_df(S):
    return pd.DataFrame(np.array(S).reshape(16, 16))


def matrix_style(K):
    df = pd.DataFrame(K, index=[f"r{i}" for i in range(8)], columns=[f"c{j}" for j in range(8)])
    return df.style.map(lambda v: "background-color:#1f4fd1;color:white" if v else "")


def cycles(S):
    seen, lens = [False] * 256, []
    for i in range(256):
        if not seen[i]:
            n, j = 0, i
            while not seen[j]:
                seen[j] = True
                j = S[j]
                n += 1
            lens.append(n)
    return lens


def parse_sbox_file(f):
    raw = f.read().decode("utf-8", "ignore")
    if f.name.lower().endswith(".json"):
        obj = json.loads(raw)
        if isinstance(obj, dict):
            obj = obj.get("sbox") or obj.get("S-box") or obj.get("sbox_dec") or next(iter(obj.values()))
        vals = np.array(obj).ravel().tolist()
        vals = [int(v, 16) if isinstance(v, str) else int(v) for v in vals]
    else:
        tok = [t for t in raw.replace(",", " ").replace(";", " ").split() if t]
        ishex = any(c in "abcdefABCDEF" for t in tok for c in t) or any(t.lower().startswith("0x") for t in tok)
        vals = [int(t, 16) if ishex else int(t) for t in tok]
    if len(vals) != 256 or not all(0 <= v <= 255 for v in vals):
        raise ValueError(f"Berkas harus berisi tepat 256 nilai 0–255 (terbaca {len(vals)} nilai).")
    return vals


@st.cache_data(show_spinner=False)
def full_eval(S):
    S = list(S)
    f = bits_of(S)
    nls = [int(_nl(b)) for b in f]
    bic_nls = [int(_nl(f[j] ^ f[k])) for j in range(8) for k in range(j + 1, 8)]
    M = sac_matrix(S)
    Sa = np.array(S)
    x = np.arange(256)
    bicsac_vals = []
    for j in range(8):
        for k in range(j + 1, 8):
            bicsac_vals.append(np.mean([(((Sa ^ Sa[x ^ (1 << i)]) >> j ^ (Sa ^ Sa[x ^ (1 << i)]) >> k) & 1).mean()
                                        for i in range(8)]))
    sac, bs = float(M.mean()), float(np.mean(bicsac_vals))
    cyc = cycles(S)
    e = {"NL": min(nls), "SAC": sac, "BIC-NL": min(bic_nls), "BIC-SAC": bs,
         "LAP": float(lap(S)), "DAP": float(dap(S))}
    e["S"] = (abs(sac - .5) + abs(bs - .5)) / 2
    e["SV"] = (120 - e["NL"]) + abs(.5 - sac) + (120 - e["BIC-NL"]) + abs(.5 - bs)
    e["St"] = (e["NL"] + sac + e["BIC-NL"] + bs + e["LAP"] + e["DAP"]) / 6
    e["_detail"] = {
        "nl_avg": float(np.mean(nls)), "nl_max": max(nls),
        "sac_min": float(M.min()), "sac_max": float(M.max()), "sac_dev": float(np.abs(M - .5).max()),
        "bicnl_avg": float(np.mean(bic_nls)),
        "bicsac_min": float(min(bicsac_vals)), "bicsac_max": float(max(bicsac_vals)),
        "du": int(round(e["DAP"] * 256)),
        "fp": len(fixed_points(S)), "ofp": sum(1 for v in range(256) if S[v] == v ^ 0xFF),
        "cyc_n": len(cyc), "cyc_min": min(cyc), "cyc_max": max(cyc),
    }
    return e


ODD_ROWS = [r for r in range(256) if bin(r).count("1") % 2 == 1]   # urutan K1..K128 jurnal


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


JURNAL = {
    4:   {"SAC": 0.50781, "BIC-SAC": 0.50572, "S": 0.00677},
    44:  {"SAC": 0.50073, "BIC-SAC": 0.50237, "S": 0.00155},
    81:  {"SAC": 0.50439, "BIC-SAC": 0.50098, "S": 0.00269},
    111: {"SAC": 0.50415, "BIC-SAC": 0.49902, "S": 0.00257},
    128: {"SAC": 0.49389, "BIC-SAC": 0.50572, "S": 0.00591},
}
TABEL20 = [
    ("[2] Artuğer", 110.5, 0.510010, 103, 0.496652), ("[3] Razaq dkk.", 112, 0.501465, 112, 0.502999),
    ("[4] Ma dkk.", 107.5, 0.500732, 104.428571, 0.502441), ("[5] Ning dkk.", 107, 0.504150, 104, 0.502720),
    ("[6] Zhao dkk.", 110.25, 0.492431, 110.14286, 0.500627), ("[7] Ali dkk.", 112, 0.500488, 112, 0.505162),
    ("[11] Si dkk.", 111.75, 0.502930, 111.571428, 0.502651), ("[12] Chemlal dkk.", 110.75, 0.498535, 104, 0.500140),
    ("[16] Khan dkk.", 108.5, 0.504639, 108.642857, 0.504046), ("[18] Zahid dkk.", 111.5, 0.509521, 103.928571, 0.498605),
    ("[24] Ahmad dkk.", 111.5, 0.502197, 110.285714, 0.506557), ("[25] Tolba dkk.", 112, 0.504883, 112, 0.504604),
    ("[30] Hua dkk.", 105.25, 0.535156, 103.214286, 0.508510), ("[34] Khan dkk.", 104.5, 0.500000, 102.857143, 0.498535),
]

POLYS = irreducible_polys()
AES_SBOX = build_sbox(circulant(K_AES_ROW0))
SBOX44 = build_sbox(circulant(0b01010111))

# =================================================================== sidebar
st.sidebar.title("⚙️ Pengaturan")
src = st.sidebar.radio("Sumber S-box", ["S-box usulan (atur sendiri)", "S-box44 (jurnal)",
                                        "AES standar", "Unggah berkas S-box (.json / .csv)"])
poly, K, C = 0x1C3, circulant(0b00011111), 0x63
if src.startswith("S-box usulan"):
    poly = st.sidebar.selectbox("Polinomial irredusibel", POLYS, index=POLYS.index(0x1C3),
                                format_func=lambda p: f"0x{p:03X}  ({poly_str(p)})")
    k_row = st.sidebar.text_input("Baris pertama matriks afin K (8 bit)", "00011111")
    c_hex = st.sidebar.text_input("Konstanta C (hex)", "63")
    try:
        assert len(k_row) == 8 and set(k_row) <= {"0", "1"}
        K, C = circulant(int(k_row, 2)), int(c_hex, 16)
        assert 0 <= C <= 255
    except Exception:
        st.error("Input tidak valid: K harus 8 digit 0/1, C harus hex 00–FF.")
        st.stop()
    S = build_sbox(K, C, poly)
    SNAME = "S-box usulan"
elif src.startswith("S-box44"):
    poly, K, C, S, SNAME = AES_POLY, circulant(0b01010111), 0x63, SBOX44, "S-box44"
elif src.startswith("AES"):
    poly, K, C, S, SNAME = AES_POLY, circulant(K_AES_ROW0), 0x63, AES_SBOX, "AES"
else:
    up = st.sidebar.file_uploader("Berkas S-box", type=["json", "csv", "txt"])
    if up is None:
        st.sidebar.info("Belum ada berkas. Memakai S-box usulan.")
        S, SNAME = build_sbox(K, C, poly), "S-box usulan"
    else:
        try:
            S, SNAME, K = parse_sbox_file(up), f"S-box unggahan ({up.name})", None
        except Exception as ex:
            st.sidebar.error(str(ex))
            st.stop()

st.sidebar.divider()
KEY = st.sidebar.text_input("Kunci enkripsi (teks)", "kunci-tugas-kriptografi",
                            help="Diubah menjadi kunci AES-128 dengan SHA-256 (16 byte pertama).")
MAX_SIDE = st.sidebar.selectbox("Ukuran maksimum sisi citra (piksel)", [128, 256, 512], index=1)
N_TRIAL = st.sidebar.slider("Jumlah uji sensitivitas NPCR/UACI", 1, 20, 5)

VALID = is_balanced(S) and is_bijective(S)
if VALID:
    es, ea_ = full_eval(tuple(S)), full_eval(tuple(AES_SBOX))
    st.sidebar.divider()
    st.sidebar.caption(f"Ringkasan **{SNAME}**")
    st.sidebar.metric("SAC", f"{es['SAC']:.5f}", f"error {abs(es['SAC']-.5):.5f} (AES {abs(ea_['SAC']-.5):.5f})",
                      delta_color="off")
    st.sidebar.metric("BIC-SAC", f"{es['BIC-SAC']:.5f}",
                      f"error {abs(es['BIC-SAC']-.5):.5f} (AES {abs(ea_['BIC-SAC']-.5):.5f})", delta_color="off")
    st.sidebar.metric("Nilai S (Pers. 9)", f"{es['S']:.5f}", f"AES {ea_['S']:.5f}", delta_color="off")

st.title("Konstruksi S-box Modifikasi AES dan Enkripsi Citra")
st.caption("Proyek mata kuliah Kriptografi - S-box 8-bit dari polinomial irredusibel × matriks afin × konstanta 8-bit, "
           "pengujian kriptografi, serta enkripsi/dekripsi teks dan citra yang dapat dibalik.")

tabs = st.tabs(["1. Rekonstruksi Jurnal", "2. S-box", "3. Pengujian S-box", "4. Eksplorasi",
                "5. Enkripsi Teks", "6. Enkripsi & Dekripsi Citra", "7. Analisis Citra", "8. Catatan"])

# =================================================================== 1
with tabs[0]:
    st.header("Rekonstruksi metode jurnal")
    st.markdown("""
**Langkah 1 — Eksplorasi matriks afin.** Matriks afin 8×8 biner → 2⁶⁴ = 18.446.744.073.709.551.616 kemungkinan.

**Langkah 2 — Konstruksi kandidat S-box.** Polinomial x⁸+x⁴+x³+x+1 (0x11B) × matriks afin × konstanta C_AES = 0x63,
dengan rumus B(X) = (K · X⁻¹ + C) mod 2.

**Langkah 3 — Uji kandidat.** Kandidat valid jika lolos uji *balance* dan *bijektif* → **128 matriks (K1–K128)**,
yaitu matriks sirkulan yang baris pertamanya berbobot ganjil.

**Langkah 4 — S-box final.** Lima matriks diuji (K4, K44, K81, K111, K128); dipilih nilai S terkecil (Pers. 9).
""")
    c1, c2 = st.columns([1, 2])
    with c1:
        idx = st.number_input("Lihat matriks K ke-", 1, 128, 44)
        r0 = ODD_ROWS[idx - 1]
        st.write(f"**K{idx}** (baris pertama `{r0:08b}`)")
        st.dataframe(matrix_style(circulant(r0)))
    with c2:
        Si_ = build_sbox(circulant(r0))
        st.write(f"**S-box{idx}** — balance: {'✅' if is_balanced(Si_) else '❌'}, "
                 f"bijektif: {'✅' if is_bijective(Si_) else '❌'}")
        st.dataframe(sbox_styled(Si_, hexa=False), width="stretch")

    st.subheader("Hasil uji 5 S-box jurnal: hitungan ulang vs nilai jurnal")
    with st.spinner("Menghitung..."):
        rows = []
        for k, ref in JURNAL.items():
            e = full_eval(tuple(build_sbox(circulant(ODD_ROWS[k - 1]))))
            rows.append({"S-box": f"S-box{k}", "NL": e["NL"], "BIC-NL": e["BIC-NL"], "LAP": e["LAP"],
                         "DAP": e["DAP"], "SAC (hitung)": e["SAC"], "SAC (jurnal)": ref["SAC"],
                         "BIC-SAC (hitung)": e["BIC-SAC"], "BIC-SAC (jurnal)": ref["BIC-SAC"],
                         "S (hitung)": e["S"], "S (jurnal)": ref["S"]})
    st.dataframe(pd.DataFrame(rows).style.format(precision=5), hide_index=True, width="stretch")
    st.info("Semua nilai cocok dengan jurnal (selisih pembulatan), kecuali BIC-SAC S-box4: jurnal menulis 0.50572 "
            "(sama persis dengan S-box128), sedangkan hitungan ulang 0.50460, sehingga nilai S-nya juga ikut berbeda. "
            "Kesimpulan jurnal tetap sama: **S-box44 terbaik** (S = 0.00155).")
    st.subheader("Contoh perhitungan S-box44 (Pers. 3 & 4 jurnal)")
    inv_aes = inverse_table(AES_POLY)
    for x in (15, 255):
        st.markdown(f"- x = {x} = `{x:08b}` → x⁻¹ = {inv_aes[x]} = `{inv_aes[x]:08b}` → "
                    f"K44·x⁻¹ ⊕ C = **{SBOX44[x]}** = `{SBOX44[x]:08b}`")

# =================================================================== 2
with tabs[1]:
    c1, c2 = st.columns([3, 2])
    with c1:
        fmt = st.radio("Format tabel", ["Heksadesimal", "Desimal"], horizontal=True)
        st.write(f"**Tabel {SNAME} 16 × 16** (baris = nibble tinggi x, kolom = nibble rendah x)")
        st.dataframe(sbox_styled(S, fmt == "Heksadesimal"), width="stretch", height=600)
    with c2:
        st.subheader("Informasi")
        st.write(f"**Nama:** {SNAME}")
        if K is not None:
            st.write(f"**Polinomial:** {poly_str(poly)} (0x{poly:03X})")
            st.write(f"**Konstanta C:** 0x{C:02X} = `{C:08b}`")
            st.write("**Matriks afin K:**")
            st.dataframe(matrix_style(K))
        st.write(f"Balance: {'✅' if is_balanced(S) else '❌'} | Bijektif: {'✅' if is_bijective(S) else '❌'}")
        if VALID:
            d = full_eval(tuple(S))["_detail"]
            st.write(f"Titik tetap / berlawanan: **{d['fp']} / {d['ofp']}**")
            st.write(f"Siklus: **{d['cyc_n']}** (terpendek {d['cyc_min']}, terpanjang {d['cyc_max']})")
        else:
            st.error("S-box tidak valid (tidak balance/bijektif).")
        if K is not None:
            st.subheader("Contoh perhitungan")
            x = st.number_input("Input x (0–255)", 0, 255, 15)
            inv = inverse_table(poly)
            st.markdown(f"1. x = **{x}** = `{x:08b}` (baris {x // 16:X}, kolom {x % 16:X})\n"
                        f"2. x⁻¹ mod ({poly_str(poly)}) = **{inv[x]}** = `{inv[x]:08b}`\n"
                        f"3. K · x⁻¹ ⊕ C = **{S[x]}** = `{S[x]:08b}` (0x{S[x]:02X})")
    if VALID:
        st.subheader("Tabel invers S-box")
        st.dataframe(sbox_styled(inverse_sbox(S)), width="stretch")
        spec = {"nama": SNAME, "polinomial": hex(poly) if K is not None else None,
                "K_baris0": "".join(map(str, K[0])) if K is not None else None,
                "C": hex(C) if K is not None else None, "sbox": list(map(int, S)),
                "inverse": inverse_sbox(S)}
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Unduh spesifikasi S-box (JSON)", json.dumps(spec, indent=1), "sbox.json")
        d2.download_button("⬇️ Unduh tabel S-box & invers (CSV)",
                           pd.DataFrame({"x": range(256), "S(x)": S, "S^-1(x)": inverse_sbox(S)}).to_csv(index=False),
                           "sbox.csv")

# =================================================================== 3
with tabs[2]:
    st.caption("Seluruh angka dihitung langsung oleh program dari S-box aktif, bukan nilai tetap.")
    if not VALID:
        st.warning("S-box tidak valid, pengujian tidak dijalankan.")
    else:
        e, ea, e44 = full_eval(tuple(S)), full_eval(tuple(AES_SBOX)), full_eval(tuple(SBOX44))
        d, da = e["_detail"], ea["_detail"]
        m = st.columns(7)
        m[0].metric("Bijektif", "Ya")
        m[1].metric("NL", e["NL"])
        m[2].metric("SAC", f"{e['SAC']:.5f}")
        m[3].metric("BIC-NL", e["BIC-NL"])
        m[4].metric("BIC-SAC", f"{e['BIC-SAC']:.5f}")
        m[5].metric("LAP", f"{e['LAP']:.4f}")
        m[6].metric("DAP", f"{e['DAP']:.6f}")

        st.subheader("Tabel pengujian")
        T = [
            ("Bijektif", "256 nilai unik", "Ya", "Ya", "Syarat S-box dapat dibalik"),
            ("Balance", "Jumlah bit 0 = bit 1 tiap output", "Ya" if is_balanced(S) else "Tidak", "128 / 128", ""),
            ("NL", "Nonlinearity minimum", e["NL"], ea["NL"], "Ideal 120; makin besar makin baik"),
            ("NL", "Nonlinearity rata-rata", round(d["nl_avg"], 4), round(da["nl_avg"], 4), "8 fungsi bit output"),
            ("NL", "Nonlinearity maksimum", d["nl_max"], da["nl_max"], ""),
            ("SAC", "Rata-rata matriks SAC", round(e["SAC"], 5), round(ea["SAC"], 5), "Ideal 0.5"),
            ("SAC", "Nilai SAC minimum", round(d["sac_min"], 5), round(da["sac_min"], 5), ""),
            ("SAC", "Nilai SAC maksimum", round(d["sac_max"], 5), round(da["sac_max"], 5), ""),
            ("SAC", "Deviasi maksimum dari 0.5", round(d["sac_dev"], 5), round(da["sac_dev"], 5), "Makin kecil makin baik"),
            ("BIC-NL", "BIC-NL minimum", e["BIC-NL"], ea["BIC-NL"], "28 pasangan bit output"),
            ("BIC-NL", "BIC-NL rata-rata", round(d["bicnl_avg"], 4), round(da["bicnl_avg"], 4), ""),
            ("BIC-SAC", "Rata-rata BIC-SAC", round(e["BIC-SAC"], 5), round(ea["BIC-SAC"], 5), "Ideal 0.5"),
            ("BIC-SAC", "BIC-SAC min / maks", f"{d['bicsac_min']:.5f} / {d['bicsac_max']:.5f}",
             f"{da['bicsac_min']:.5f} / {da['bicsac_max']:.5f}", ""),
            ("LAP", "Linear Approximation Probability", e["LAP"], ea["LAP"], "Makin kecil makin tahan serangan linear"),
            ("DAP", "Differential Approximation Probability", round(e["DAP"], 6), round(ea["DAP"], 6),
             "Makin kecil makin tahan serangan diferensial"),
            ("DU", "Differential uniformity", d["du"], da["du"], "DAP × 256"),
            ("Titik tetap", "S(x) = x / S(x) = x̄", f"{d['fp']} / {d['ofp']}", f"{da['fp']} / {da['ofp']}", "Ideal 0 / 0"),
            ("Siklus", "Jumlah (min / maks panjang)", f"{d['cyc_n']} ({d['cyc_min']} / {d['cyc_max']})",
             f"{da['cyc_n']} ({da['cyc_min']} / {da['cyc_max']})", "Siklus pendek kurang baik"),
            ("Nilai S", "Pers. (9) jurnal", round(e["S"], 5), round(ea["S"], 5), "Makin kecil makin baik"),
            ("SV", "Pers. (20) jurnal", round(e["SV"], 5), round(ea["SV"], 5), "Makin kecil makin baik"),
        ]
        st.dataframe(pd.DataFrame(T, columns=["Pengujian", "Metrik", f"Nilai ({SNAME})", "Acuan (AES)", "Keterangan"])
                     .astype(str), hide_index=True, width="stretch")

        st.subheader("Perbandingan dengan AES dan S-box44 jurnal")
        comp = pd.DataFrame([{"S-box": n, **{k: v for k, v in x.items() if not k.startswith("_") and k != "St"}}
                             for n, x in [("AES", ea), ("S-box44 (jurnal)", e44), (SNAME, e)]])
        st.dataframe(comp.style.format({"SAC": "{:.5f}", "BIC-SAC": "{:.5f}", "LAP": "{:.4f}", "DAP": "{:.6f}",
                                        "S": "{:.5f}", "SV": "{:.5f}"}), hide_index=True, width="stretch")

        st.subheader("Persentase peningkatan dibanding AES (Pers. 10–19 jurnal)")
        p = st.columns(3)
        p[0].metric("S_SAC", f"{(ea['SAC'] - e['SAC']) / e['SAC'] * 100:.5f}%")
        p[1].metric("S_BIC-SAC", f"{(ea['BIC-SAC'] - e['BIC-SAC']) / e['BIC-SAC'] * 100:.5f}%")
        p[2].metric("S_t (kekuatan keseluruhan)", f"{(ea['St'] - e['St']) / e['St'] * 100:.5f}%")
        st.caption(f"St AES = {ea['St']:.6f}; St {SNAME} = {e['St']:.6f}. "
                   "Rumus jurnal: (nilai AES − nilai usulan) / nilai usulan × 100%.")

        st.subheader("Heatmap matriks SAC (baris = bit input, kolom = bit output)")
        sac = pd.DataFrame(sac_matrix(S), index=[f"in b{i}" for i in range(8)], columns=[f"out b{j}" for j in range(8)])
        st.dataframe(sac.style.format("{:.5f}").background_gradient(cmap="coolwarm", vmin=0.4, vmax=0.6),
                     width="stretch")

        st.subheader("Perbandingan dengan penelitian sebelumnya (Tabel 20 jurnal)")
        t20 = pd.DataFrame(TABEL20, columns=["S-box", "NL", "SAC", "BIC-NL", "BIC-SAC"])
        t20 = pd.concat([t20, pd.DataFrame([
            ("AES", ea["NL"], ea["SAC"], ea["BIC-NL"], ea["BIC-SAC"]),
            ("S-box44 (jurnal)", e44["NL"], e44["SAC"], e44["BIC-NL"], e44["BIC-SAC"]),
            (f"⭐ {SNAME}", e["NL"], e["SAC"], e["BIC-NL"], e["BIC-SAC"])], columns=t20.columns)], ignore_index=True)
        t20["SV"] = (120 - t20["NL"]) + (0.5 - t20["SAC"]).abs() + (120 - t20["BIC-NL"]) + (0.5 - t20["BIC-SAC"]).abs()
        t20 = t20.sort_values("SV").reset_index(drop=True)
        t20.index += 1
        st.dataframe(t20.style.format({"SAC": "{:.6f}", "BIC-SAC": "{:.6f}", "SV": "{:.6f}"}), width="stretch")

# =================================================================== 4
with tabs[3]:
    st.header("Eksplorasi kandidat S-box")
    st.write("Menguji 128 matriks afin valid untuk satu polinomial, atau untuk semua 30 polinomial irredusibel, "
             "lalu mengurutkan berdasarkan nilai S (terbaik di atas).")
    mode = st.radio("Ruang pencarian", ["Polinomial 0x11B (AES) — sesuai jurnal (128 kandidat)",
                                        "Semua 30 polinomial — pengembangan (3.840 kandidat, ±30 detik)"])
    if st.button("Jalankan eksplorasi"):
        polys = tuple(POLYS) if mode.startswith("Semua") else (AES_POLY,)
        with st.spinner("Menguji kandidat..."):
            df = explore(polys)
        st.success(f"{len(df)} kandidat valid (lolos balance & bijektif).")
        st.dataframe(df.head(50), width="stretch")
        st.download_button("Unduh hasil (CSV)", df.to_csv(index=False), "eksplorasi.csv", "text/csv")

# =================================================================== 5
def bit_diff(a, b):
    return sum(bin(x ^ y).count("1") for x, y in zip(a, b)) / (8 * min(len(a), len(b))) * 100


with tabs[4]:
    st.header("Enkripsi & dekripsi teks — AES-128 CBC")
    st.write(f"Tabel SubBytes AES diganti dengan **{SNAME}**. Kunci diambil dari sidebar.")
    if not VALID:
        st.warning("S-box tidak valid.")
    else:
        key, iv = kdf(KEY), iv_from_key(KEY)
        plain = st.text_area("Plaintext", "Halo, ini pesan rahasia untuk tugas kriptografi.")
        pb = plain.encode("utf-8")
        cu, ca = AES128(key, S), AES128(key, AES_SBOX)
        t0 = time.perf_counter(); ct = cu.encrypt_cbc(pb, iv); t_enc = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter(); dec = cu.decrypt_cbc(ct, iv); t_dec = (time.perf_counter() - t0) * 1000
        ct_a = ca.encrypt_cbc(pb, iv)
        c1, c2 = st.columns(2)
        c1.write(f"**Ciphertext ({SNAME}, hex)**"); c1.code(ct.hex().upper())
        c2.write("**Ciphertext (AES standar, hex)**"); c2.code(ct_a.hex().upper())
        st.write("**Hasil dekripsi:**"); st.code(dec.decode("utf-8"))
        st.caption(f"IV (dari kunci): {iv.hex().upper()} | waktu enkripsi {t_enc:.2f} ms, dekripsi {t_dec:.2f} ms")

        st.subheader("Avalanche effect (ubah 1 bit)")
        pb2 = bytes([pb[0] ^ 1]) + pb[1:] if pb else b"\x01"
        key2 = bytes([key[0] ^ 1]) + key[1:]
        av = {
            (SNAME, "Plaintext"): bit_diff(ct, cu.encrypt_cbc(pb2, iv)),
            (SNAME, "Kunci"): bit_diff(ct, AES128(key2, S).encrypt_cbc(pb, iv)),
            ("AES standar", "Plaintext"): bit_diff(ct_a, ca.encrypt_cbc(pb2, iv)),
            ("AES standar", "Kunci"): bit_diff(ct_a, AES128(key2, AES_SBOX).encrypt_cbc(pb, iv)),
        }
        mc = st.columns(4)
        for col, ((n, t), v) in zip(mc, av.items()):
            col.metric(f"{t} avalanche — {n}", f"{v:.2f}%", "ideal ≈ 50%", delta_color="off")
        st.bar_chart(pd.DataFrame({"S-box": [k[0] for k in av], "Skenario": [k[1] for k in av],
                                   "Avalanche (%)": list(av.values())}),
                     x="Skenario", y="Avalanche (%)", color="S-box", stack=False)

        st.divider()
        ct_in = st.text_input("Dekripsi ciphertext sendiri (hex)")
        if ct_in:
            try:
                st.success(cu.decrypt_cbc(bytes.fromhex(ct_in.strip()), iv).decode("utf-8"))
            except Exception as ex:
                st.error(f"Gagal dekripsi: {ex}")

# =================================================================== 6
def png_bytes(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return buf.getvalue()


with tabs[5]:
    st.header("Enkripsi & dekripsi citra")
    if not VALID:
        st.warning("S-box tidak valid.")
    else:
        sumber = st.radio("Sumber citra", ["Citra uji sintetis bawaan", "Unggah citra sendiri"], horizontal=True)
        if sumber.startswith("Unggah"):
            upi = st.file_uploader("Citra (PNG/JPG/BMP)", type=["png", "jpg", "jpeg", "bmp"])
            img = ia.fit_image(np.array(Image.open(upi).convert("RGB")), MAX_SIDE) if upi else None
        else:
            img = ia.preset_image(MAX_SIDE)
        if img is not None:
            st.caption(f"Citra: {img.shape[1]}×{img.shape[0]} piksel, RGB (sisi dibulatkan ke kelipatan 16)")
            if st.button("Enkripsi lalu dekripsi", type="primary"):
                key, iv = kdf(KEY), iv_from_key(KEY)
                cu = AES128(key, S)
                t0 = time.perf_counter(); enc = ia.encrypt_image(img, cu, iv); te = time.perf_counter() - t0
                t0 = time.perf_counter(); dec = ia.decrypt_image(enc, cu, iv); td = time.perf_counter() - t0
                st.session_state["citra"] = {"img": img, "enc": enc, "dec": dec, "te": te, "td": td,
                                             "sbox": tuple(S), "key": KEY}
            r = st.session_state.get("citra")
            if r is not None and r["sbox"] == tuple(S) and r["key"] == KEY and r["img"].shape == img.shape:
                c = st.columns(3)
                c[0].image(r["img"], caption="Citra asli")
                c[1].image(r["enc"], caption=f"Citra terenkripsi ({r['te']*1000:.0f} ms)")
                c[2].image(r["dec"], caption=f"Hasil dekripsi ({r['td']*1000:.0f} ms) — "
                                             f"MSE {ia.mse(r['img'], r['dec']):.1f}")
                ok = np.array_equal(r["img"], r["dec"])
                (st.success if ok else st.error)("Dekripsi lossless: citra kembali utuh (MSE = 0)." if ok
                                                 else "Dekripsi tidak sama dengan citra asli.")
                st.download_button("⬇️ Unduh citra terenkripsi (PNG)", png_bytes(r["enc"]), "citra_terenkripsi.png",
                                   "image/png")
                st.info("Hasil ini juga dipakai di tab **7. Analisis Citra**.")

        st.divider()
        st.subheader("Dekripsi dari berkas citra terenkripsi")
        st.write("Unggah PNG terenkripsi yang diunduh dari aplikasi ini. S-box dan kunci di sidebar harus sama "
                 "dengan saat enkripsi.")
        upe = st.file_uploader("Citra terenkripsi (PNG)", type=["png"], key="enc_png")
        if upe:
            a = np.array(Image.open(upe).convert("RGB"))
            if a.size % 16:
                st.error("Ukuran citra tidak sesuai (bukan hasil aplikasi ini).")
            else:
                out = ia.decrypt_image(a, AES128(kdf(KEY), S), iv_from_key(KEY))
                c = st.columns(2)
                c[0].image(a, caption="Citra terenkripsi")
                c[1].image(out, caption="Hasil dekripsi")
                st.download_button("⬇️ Unduh hasil dekripsi (PNG)", png_bytes(out), "citra_dekripsi.png", "image/png")

# =================================================================== 7
with tabs[6]:
    st.header("Analisis keamanan citra")
    r = st.session_state.get("citra")
    if not VALID:
        st.warning("S-box tidak valid.")
    elif r is None:
        st.info("Jalankan dulu **Enkripsi lalu dekripsi** di tab 6.")
    else:
        img = r["img"]
        (npcr_c, ulo, uhi), wsize = ia.wu_criteria(max(img.shape[:2]))
        if st.button(f"Jalankan analisis (perbandingan dengan AES standar, {N_TRIAL}× uji NPCR/UACI)", type="primary"):
            rng = np.random.default_rng(2026)
            key, iv = kdf(KEY), iv_from_key(KEY)
            res = {}
            with st.spinner("Menganalisis..."):
                for name, sb in [("AES standar", AES_SBOX), (SNAME, S)]:
                    c = AES128(key, sb)
                    t0 = time.perf_counter(); enc = ia.encrypt_image(img, c, iv); te = time.perf_counter() - t0
                    t0 = time.perf_counter(); dec = ia.decrypt_image(enc, c, iv); td = time.perf_counter() - t0
                    pn, pu, kn, ku = [], [], [], []
                    for _ in range(N_TRIAL):
                        i2 = img.copy()
                        pos = tuple(rng.integers(0, s) for s in img.shape)
                        i2[pos] = (int(i2[pos]) + 1) % 256
                        n_, u_ = ia.npcr_uaci(enc, ia.encrypt_image(i2, c, iv)); pn.append(n_); pu.append(u_)
                        k2 = bytearray(key); b = int(rng.integers(0, 128)); k2[b // 8] ^= 1 << (b % 8)
                        n_, u_ = ia.npcr_uaci(enc, ia.encrypt_image(img, AES128(bytes(k2), sb), iv))
                        kn.append(n_); ku.append(u_)
                    res[name] = {"enc": enc, "dec": dec, "te": te, "td": td, "pn": np.mean(pn), "pu": np.mean(pu),
                                 "kn": np.mean(kn), "ku": np.mean(ku)}
            st.session_state["analisis"] = (res, r["sbox"], r["key"])

        a = st.session_state.get("analisis")
        if a is not None and a[1] == r["sbox"] and a[2] == r["key"]:
            res = a[0]
            names = list(res)
            st.subheader("Citra")
            c = st.columns(3)
            c[0].image(img, caption="Plainimage")
            for col, n in zip(c[1:], names):
                col.image(res[n]["enc"], caption=f"Cipherimage — {n}")

            st.subheader("Histogram")
            hc = st.columns(3)
            for col, (n, arr) in zip(hc, [("Plainimage", img)] + [(n, res[n]["enc"]) for n in names]):
                col.write(f"**{n}**")
                col.bar_chart(pd.DataFrame({"Frekuensi": np.bincount(arr.ravel(), minlength=256)}), height=200)

            def pf(ok):
                return "✅ PASS" if ok else "❌ FAIL"

            def corr_avg(x):
                cs = [ia.correlation(x[..., ch]) for ch in range(x.shape[2])]
                return {k: np.mean([d[k] for d in cs]) for k in cs[0]}

            cp = corr_avg(img)
            cc = {n: corr_avg(res[n]["enc"]) for n in names}
            chi_p = ia.chi_square(img)
            rows = [("Entropi (ideal ≈ 8)", f"{ia.entropy(img):.5f}",
                     *[f"{ia.entropy(res[n]['enc']):.5f}" for n in names]),
                    (f"Histogram χ² (< {ia.CHI_CRIT:.2f} = PASS)", f"{chi_p:.1f} ({pf(chi_p < ia.CHI_CRIT)})",
                     *[f"{ia.chi_square(res[n]['enc']):.2f} ({pf(ia.chi_square(res[n]['enc']) < ia.CHI_CRIT)})"
                       for n in names])]
            for k in ["Horizontal", "Vertikal", "Diagonal"]:
                rows.append((f"Korelasi piksel — {k} (ideal ≈ 0)", f"{cp[k]:+.5f}", *[f"{cc[n][k]:+.5f}" for n in names]))
            rows += [
                (f"Sensitivitas plaintext — NPCR (≥ {npcr_c}%)", "—",
                 *[f"{res[n]['pn']:.4f}% ({pf(res[n]['pn'] >= npcr_c)})" for n in names]),
                (f"Sensitivitas plaintext — UACI ({ulo}–{uhi}%)", "—",
                 *[f"{res[n]['pu']:.4f}% ({pf(ulo <= res[n]['pu'] <= uhi)})" for n in names]),
                (f"Sensitivitas kunci — NPCR (≥ {npcr_c}%)", "—",
                 *[f"{res[n]['kn']:.4f}% ({pf(res[n]['kn'] >= npcr_c)})" for n in names]),
                (f"Sensitivitas kunci — UACI ({ulo}–{uhi}%)", "—",
                 *[f"{res[n]['ku']:.4f}% ({pf(ulo <= res[n]['ku'] <= uhi)})" for n in names]),
                ("Dekripsi lossless (MSE / PSNR)", "—",
                 *[f"MSE={ia.mse(img, res[n]['dec']):.1f}, PSNR={ia.psnr(img, res[n]['dec'])} "
                   f"({pf(np.array_equal(img, res[n]['dec']))})" for n in names]),
                ("Waktu enkripsi / dekripsi (ms)", "—",
                 *[f"{res[n]['te']*1000:.1f} / {res[n]['td']*1000:.1f}" for n in names]),
            ]
            st.subheader("Ringkasan analisis")
            st.dataframe(pd.DataFrame(rows, columns=["Metrik", "Plainimage", *names]), hide_index=True, width="stretch")
            st.caption(f"Kriteria NPCR/UACI dari Wu dkk. (2011), α = 0.05, untuk citra {wsize}×{wsize}. "
                       f"Rata-rata dari {N_TRIAL} uji (posisi piksel / bit kunci acak).")

# =================================================================== 8
with tabs[7]:
    st.header("Catatan")
    st.markdown(f"""
### Metode konstruksi S-box
- Rumus: **S(x) = K · x⁻¹ ⊕ C (mod 2)**, dengan x⁻¹ invers multiplikatif di GF(2⁸) modulo polinomial irredusibel,
  K matriks afin 8×8 biner, dan C konstanta 8-bit.
- Jurnal acuan hanya memakai polinomial AES (0x11B) dan mengeksplorasi matriks afin → 128 matriks valid → S-box44 terbaik.
- **Pengembangan:** mengikuti saran penelitian lanjutan di jurnal, eksplorasi digabung dengan **semua 30 polinomial
  irredusibel** GF(2⁸) (3.840 kandidat). S-box usulan memakai polinomial 0x1C3 (x⁸+x⁷+x⁶+x+1), K = sirkulan `00011111`,
  C = 0x63, dengan SAC = 0.50000 dan BIC-SAC = 0.49993.
- NL, LAP, dan DAP sama dengan AES (112; 0.0625; 0.015625), karena S-box berbasis invers + transformasi afin
  ekuivalen afin dengan S-box AES. Peningkatan terjadi pada SAC dan BIC-SAC.

### Validasi program
- Program menghasilkan ulang S-box AES dan S-box44 persis sama dengan jurnal, termasuk contoh hitungan
  (x = 15 → 214, x = 255 → 70) dan nilai SAC/BIC-SAC pada Tabel 19.
- Ditemukan ketidaksesuaian di jurnal: BIC-SAC S-box4 ditulis 0.50572 (sama dengan S-box128), hasil hitung 0.50460.
  Pada Pers. (18) jurnal juga tertulis 0.50273, padahal Tabel 12 dan 19 menyebut 0.50237.

### Skema enkripsi
- AES-128 standar (10 ronde) dengan tabel SubBytes diganti S-box aktif; ekspansi kunci memakai S-box yang sama.
  Implementasi diuji dengan vektor uji resmi FIPS-197.
- Kunci teks diubah menjadi kunci 128-bit dengan SHA-256; IV juga diturunkan dari kunci.
- **Teks:** mode CBC + padding PKCS#7.
- **Citra:** mode CBC **dua arah** (maju, lalu urutan byte dibalik dan dienkripsi lagi). Dengan CBC satu arah,
  perubahan 1 piksel hanya memengaruhi piksel sesudahnya, sehingga uji NPCR/UACI gagal. Lebar citra dibulatkan
  ke kelipatan 16 piksel agar tidak perlu padding, dan berkas PNG terenkripsi bisa didekripsi kembali utuh.

### Catatan keamanan
Skema ini dibuat untuk tujuan belajar/tugas kuliah dan belum dianalisis secara kriptografis formal.
Enkripsi bersifat deterministik: citra dan kunci yang sama menghasilkan citra sandi yang sama.

### Rumus uji
- **NL** = 2ⁿ⁻¹ − ½·max|W_f(ω)| (min dari 8 fungsi bit output) · **SAC** = rata-rata P(bit output j berubah | bit input i dibalik)
- **BIC-NL / BIC-SAC**: NL dan SAC dari f_j ⊕ f_k untuk 28 pasangan bit output
- **LAP** = max |#{{x : a·x = b·S(x)}} − 128| / 256 · **DAP** = max #{{x : S(x) ⊕ S(x ⊕ Δx) = Δy}} / 256
- **Nilai S** = (|SAC − 0.5| + |BIC-SAC − 0.5|) / 2 · **SV** = (120 − NL) + |0.5 − SAC| + (120 − BIC-NL) + |0.5 − BIC-SAC|
""")
