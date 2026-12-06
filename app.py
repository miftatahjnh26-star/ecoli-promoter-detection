import random
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import promoter_utils as u

st.set_page_config(page_title="Detektor Promoter E. coli", page_icon="🧬", layout="wide")


@st.cache_resource
def get_artifacts():
    return u.load_artifacts("model")


try:
    art = get_artifacts()
except Exception as e:
    st.error(f"Model tidak dapat dimuat dari folder `model/`: {e}")
    st.stop()

MODELS = {"Random Forest (direkomendasikan)": "rf", "K-Nearest Neighbors": "knn"}
pos_idx = {p: i for i, p in enumerate(u.POSITIONS)}


def shade(ax):
    ax.axvspan(pos_idx[u.BOX35[0]] - .5, pos_idx[u.BOX35[1]] + .5, color="green", alpha=.15, label="kotak -35")
    ax.axvspan(pos_idx[u.BOX10[0]] - .5, pos_idx[u.BOX10[1]] + .5, color="red", alpha=.15, label="kotak -10")


def contribution_plot(contrib, seq):
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.bar(range(57), contrib, color=["tab:green" if c >= 0 else "tab:red" for c in contrib])
    shade(ax)
    ax.axhline(0, color="k", lw=.6)
    ax.set_xticks(range(57))
    ax.set_xticklabels([f"{u.POSITIONS[i]:+d}\n{seq[i]}" for i in range(57)], fontsize=6)
    ax.set_ylabel("Kontribusi ke P(promoter)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def importance_plot(values, title, color):
    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.bar(range(57), [values[n] for n in u.POS_NAMES], color=color)
    shade(ax)
    ax.set_xticks(range(57))
    ax.set_xticklabels(u.POS_NAMES, rotation=90, fontsize=6)
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def colored_sequence(seq):
    """Tampilkan sekuens dengan kotak -35 (hijau) dan -10 (merah) diberi warna."""
    a35, b35 = u._slice(u.BOX35)
    a10, b10 = u._slice(u.BOX10)
    html = []
    for i, ch in enumerate(seq):
        if a35 <= i < b35:
            html.append(f"<span style='background:#c8e6c9'>{ch}</span>")
        elif a10 <= i < b10:
            html.append(f"<span style='background:#ffcdd2'>{ch}</span>")
        else:
            html.append(ch)
    return ("<div style='font-family:monospace;font-size:1.15rem;letter-spacing:1px;word-break:break-all'>"
            + "".join(html) + "</div>")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Pengaturan")
    model_label = st.radio("Model untuk prediksi utama", list(MODELS))
    model_key = MODELS[model_label]
    threshold = st.slider("Ambang keputusan P(promoter)", 0.30, 0.70, 0.50, 0.05,
                          help="Sekuens dilabeli promoter jika probabilitas ≥ ambang. Default 0,50.")
    st.caption("Model: Random Forest dan KNN hasil tuning, dilatih pada 106 sekuens UCI "
               "(53 promoter, 53 non-promoter) dengan fitur one-hot posisional.")
    for w in art["warnings"]:
        st.warning(w)

st.title("🧬 Detektor Sekuens Promoter *E. coli*")
st.write("Masukkan potongan DNA **57 nukleotida** (posisi -50 s.d. +7 terhadap titik awal transkripsi). "
         "Aplikasi memprediksi apakah sekuens tersebut **promoter** atau **bukan**, beserta posisi-posisi yang "
         "paling memengaruhi prediksi.")

tab_pred, tab_batch, tab_info = st.tabs(["🔬 Prediksi satu sekuens", "📂 Prediksi banyak sekuens", "📊 Tentang model"])

# ---------------------------------------------------------------- tab 1
with tab_pred:
    examples = art["examples"]

    def set_seq(s):
        st.session_state["seq_input"] = s

    st.caption("Contoh cepat (diambil dari dataset, jadi ikut dipakai saat pelatihan; probabilitasnya lebih optimistis daripada data baru):")
    cols = st.columns(4)
    prom = [e for e in examples if e["label"] == "promoter"]
    nonp = [e for e in examples if e["label"] == "non-promoter"]
    if prom:
        cols[0].button("Contoh promoter", on_click=set_seq, args=(prom[0]["seq"],))
    if nonp:
        cols[1].button("Contoh non-promoter", on_click=set_seq, args=(nonp[0]["seq"],))
    cols[2].button("Sekuens acak", on_click=set_seq,
                   args=("".join(random.choice("ACGT") for _ in range(57)),))
    cols[3].button("Kosongkan", on_click=set_seq, args=("",))

    raw = st.text_area("Sekuens DNA (A/C/G/T, 57 nt)", key="seq_input", height=90,
                       placeholder="Tempel sekuens di sini, mis. TACTAGCAATACGCTTGCGTTCGG...")
    seq = u.clean_sequence(raw)
    if raw:
        st.caption(f"Panjang terdeteksi: {len(seq)} nt")

    if not raw:
        st.info("Pilih salah satu contoh di atas atau tempel sekuens Anda untuk memulai.")
    else:
        ok, msg = u.validate(seq)
        if not ok:
            st.error(msg)
        else:
            model = art[model_key]
            p_main, contrib = u.position_contributions(model, seq)
            p_rf = float(u.predict_proba(art["rf"], [seq])[0])
            p_knn = float(u.predict_proba(art["knn"], [seq])[0])
            is_prom = p_main >= threshold

            c1, c2 = st.columns([1.2, 1])
            with c1:
                if is_prom:
                    st.success(f"### PROMOTER\nP(promoter) = **{p_main:.1%}** ({model_label})")
                else:
                    st.error(f"### BUKAN PROMOTER\nP(promoter) = **{p_main:.1%}** ({model_label})")
                st.progress(min(max(p_main, 0.0), 1.0))
                st.markdown(colored_sequence(seq), unsafe_allow_html=True)
                st.caption("Hijau = jendela -35, merah = jendela -10 (penomoran dataset UCI).")
            with c2:
                m1, m2 = st.columns(2)
                m1.metric("Random Forest", f"{p_rf:.1%}")
                m2.metric("KNN", f"{p_knn:.1%}")
                if (p_rf >= threshold) != (p_knn >= threshold):
                    st.warning("Kedua model tidak sepakat. Pada evaluasi, KNN cenderung terlalu mudah melabeli promoter.")
                rep = u.motif_report(seq)
                st.markdown("**Kemiripan dengan motif konsensus σ70**")
                for name, r in rep.items():
                    st.markdown(f"- Kotak {name}: `{r['observed']}` vs `{r['consensus']}` → **{r['matches']}/6** basa cocok")

            st.subheader("Posisi yang berkontribusi")
            st.pyplot(contribution_plot(contrib, seq))
            st.caption("Kontribusi dihitung dengan oklusi: P(promoter) sekuens asli dikurangi rata-rata P setelah basa di posisi itu "
                       "diganti tiga basa lain. Hijau = basa tersebut mendukung kelas promoter; merah = menentang.")
            top = np.argsort(-np.abs(contrib))[:5]
            st.write("Lima posisi paling berpengaruh: " +
                     ", ".join(f"**{u.POSITIONS[i]:+d}** ({seq[i]})" for i in top))

            with st.expander("🧪 Eksperimen mutasi in silico"):
                st.write("Ganti satu kotak dengan `GCGCGC` (jauh dari konsensus) dan lihat perubahan probabilitas.")
                tests = {}
                for name, box in (("-35", u.BOX35), ("-10", u.BOX10)):
                    a, b = u._slice(box)
                    mutant = seq[:a] + "GCGCGC" + seq[b:]
                    tests[name] = float(u.predict_proba(model, [mutant])[0])
                d1, d2, d3 = st.columns(3)
                d1.metric("Asli", f"{p_main:.1%}")
                d2.metric("Kotak -35 dirusak", f"{tests['-35']:.1%}", f"{tests['-35'] - p_main:+.1%}")
                d3.metric("Kotak -10 dirusak", f"{tests['-10']:.1%}", f"{tests['-10'] - p_main:+.1%}")
                st.caption("Jika model benar-benar mengandalkan kotak -35/-10, probabilitas pada promoter akan turun.")

# ---------------------------------------------------------------- tab 2
with tab_batch:
    st.write("Tempel beberapa sekuens (FASTA atau satu sekuens per baris), atau unggah berkas FASTA/CSV/TXT. "
             "Untuk CSV, gunakan kolom `seq` (dan opsional `id`).")
    txt = st.text_area("Tempel FASTA / daftar sekuens", height=140, key="batch_text")
    up = st.file_uploader("…atau unggah berkas", type=["fasta", "fa", "txt", "csv"])
    records = []
    if up is not None:
        try:
            if up.name.lower().endswith(".csv"):
                records = u.parse_csv(up)
            else:
                records = u.parse_text(up.getvalue().decode("utf-8", errors="ignore"))
        except Exception as e:
            st.error(f"Berkas tidak dapat dibaca: {e}")
    elif txt.strip():
        records = u.parse_text(txt)

    if records:
        model = art[model_key]
        rows, valid = [], []
        for name, s in records:
            ok, msg = u.validate(s)
            rows.append({"id": name, "panjang": len(s), "status": "OK" if ok else msg})
            valid.append(ok)
        df = pd.DataFrame(rows)
        if any(valid):
            seqs = [s for (n, s), ok in zip(records, valid) if ok]
            probs = u.predict_proba(model, seqs)
            df["P(promoter)"] = np.nan
            df.loc[valid, "P(promoter)"] = probs
            df["prediksi"] = np.where(df["P(promoter)"].isna(), "-",
                                      np.where(df["P(promoter)"] >= threshold, "promoter", "bukan promoter"))
        st.dataframe(df)
        n_ok = int(sum(valid))
        st.caption(f"{n_ok} dari {len(df)} sekuens valid diproses dengan {model_label}.")
        st.download_button("Unduh hasil (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_prediksi_promoter.csv", mime="text/csv")
    else:
        st.info("Belum ada sekuens.")

# ---------------------------------------------------------------- tab 3
with tab_info:
    res, meta = art["results"], art["meta"]
    st.subheader("Kinerja model (nested cross-validation)")
    if res.get("nested_cv"):
        names = {"accuracy": "Akurasi", "precision": "Presisi", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}
        tbl = pd.DataFrame({m: {names[k]: f"{v[0]:.3f} ± {v[1]:.3f}" for k, v in d.items()}
                            for m, d in res["nested_cv"].items()}).T
        st.dataframe(tbl)
        st.caption(f"Rata-rata ± simpangan baku antar-lipatan (5-fold x 2 ulangan). Data: {res.get('n_samples', '?')} sekuens. "
                   "Skor ini berasal dari evaluasi nested CV, bukan dari model final.")
        pv = [f"Wilcoxon p = {res['p_wilcoxon']:.4f}" if res.get("p_wilcoxon") is not None else None,
              f"t-test p = {res['p_ttest']:.4f}" if res.get("p_ttest") is not None else None,
              f"t-test terkoreksi p = {res['p_ttest_corrected']:.4f}" if res.get("p_ttest_corrected") is not None else None]
        st.write("Uji selisih F1 RF vs KNN: " + "; ".join(p for p in pv if p))
        with st.expander("Parameter terbaik hasil tuning"):
            st.json(res.get("best_params", {}))
    else:
        st.info("results.json tidak ditemukan.")

    st.subheader("Posisi penting menurut model")
    if meta.get("rf_position_importance"):
        st.pyplot(importance_plot(meta["rf_position_importance"], "Random Forest: impurity importance per posisi", "darkorange"))
    if meta.get("perm_importance_knn"):
        st.pyplot(importance_plot(meta["perm_importance_knn"], "KNN: permutation importance per posisi", "tab:blue"))
    st.write("Promoter σ70 pada *E. coli* dikenali lewat kotak **-35 (TTGACA)** dan kotak **-10 / Pribnow (TATAAT)** "
             "yang dipisahkan jarak sekitar 17 pasang basa. Jika posisi penting model menumpuk di dua daerah ini, "
             "model belajar sinyal yang masuk akal secara biologis.")

    st.subheader("Batasan")
    st.markdown("""
- Hanya menerima **57 nt** pada penomoran -50 s.d. +7; bukan pemindai genom.
- Dilatih pada **106 sekuens** promoter *E. coli* (kelas σ70); hasil pada bakteri/promoter jenis lain tidak terjamin.
- Probabilitas Random Forest **tidak terkalibrasi**; gunakan sebagai skor relatif.
- Sampel non-promoter berasal dari satu dataset; hasil dapat berubah dengan jenis sampel negatif lain.
- Ini alat **penapisan awal dan pembelajaran**; kandidat promoter tetap perlu divalidasi di laboratorium.
""")
