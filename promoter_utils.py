"""Fungsi inti aplikasi (tanpa Streamlit, supaya mudah diuji)."""
import io, json, os, re
import numpy as np
import pandas as pd
import joblib

BASES = "acgt"
SEQ_LEN = 57
POSITIONS = list(range(-50, 0)) + list(range(1, 8))
POS_NAMES = [f"p{p:+d}" for p in POSITIONS]
BOX35 = (-36, -31)          # jendela aproksimasi pada penomoran dataset UCI
BOX10 = (-12, -7)
CONS35, CONS10 = "TTGACA", "TATAAT"


def encode(seqs):
    """One-hot posisional 57 x 4 = 228 fitur (identik dengan notebook)."""
    seqs = [s.lower() for s in seqs]
    X = np.zeros((len(seqs), SEQ_LEN * 4), dtype=np.int8)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s):
            X[i, j * 4 + BASES.index(ch)] = 1
    return X


def clean_sequence(raw):
    """Hapus spasi/baris baru/angka, jadikan huruf kapital."""
    return re.sub(r"[\s\d]+", "", raw or "").upper()


def validate(seq):
    """Kembalikan (ok, pesan_error)."""
    if not seq:
        return False, "Sekuens kosong."
    bad = sorted(set(seq.lower()) - set(BASES))
    if bad:
        return False, f"Karakter tidak valid: {', '.join(bad).upper()} (hanya A, C, G, T)."
    if len(seq) != SEQ_LEN:
        return False, f"Panjang {len(seq)} nt; model membutuhkan tepat {SEQ_LEN} nt (posisi -50 s.d. +7)."
    return True, ""


def parse_text(text):
    """FASTA (banyak record) atau satu sekuens per baris -> list[(id, seq_bersih)]."""
    text = (text or "").strip()
    if not text:
        return []
    records = []
    if ">" in text:
        name, buf = None, []
        for line in text.splitlines():
            if line.startswith(">"):
                if name is not None:
                    records.append((name, clean_sequence("".join(buf))))
                name, buf = line[1:].strip() or f"seq{len(records)+1}", []
            elif name is not None:
                buf.append(line)
        if name is not None:
            records.append((name, clean_sequence("".join(buf))))
    else:
        for i, line in enumerate([l for l in text.splitlines() if l.strip()], 1):
            records.append((f"seq{i}", clean_sequence(line)))
    return records


def parse_csv(file_like):
    """CSV dengan kolom sekuens (seq/sequence/sekuens) atau kolom terakhir; kolom id opsional."""
    df = pd.read_csv(file_like)
    low = {c.lower().strip(): c for c in df.columns}
    seq_col = next((low[k] for k in ("seq", "sequence", "sekuens") if k in low), df.columns[-1])
    id_col = next((low[k] for k in ("id", "name", "nama") if k in low), None)
    ids = df[id_col].astype(str) if id_col else pd.Series([f"seq{i+1}" for i in range(len(df))])
    return [(i, clean_sequence(str(s))) for i, s in zip(ids, df[seq_col])]


def predict_proba(model, seqs):
    return model.predict_proba(encode(seqs))[:, 1]


def position_contributions(model, seq):
    """Kontribusi tiap posisi dengan 'oklusi': P(asli) dikurangi rata-rata P setelah basa
    di posisi itu diganti ketiga basa lain. Positif = basa asli mendorong ke arah promoter."""
    seq = seq.lower()
    variants = [seq]
    for j, ch in enumerate(seq):
        variants += [seq[:j] + b + seq[j + 1:] for b in BASES if b != ch]
    p = predict_proba(model, variants)
    return float(p[0]), p[0] - p[1:].reshape(SEQ_LEN, 3).mean(axis=1)


def _slice(box):
    return POSITIONS.index(box[0]), POSITIONS.index(box[1]) + 1


def motif_report(seq):
    """Bandingkan jendela -35 dan -10 dengan konsensus (TTGACA / TATAAT)."""
    seq = seq.upper()
    out = {}
    for name, box, cons in (("-35", BOX35, CONS35), ("-10", BOX10, CONS10)):
        a, b = _slice(box)
        obs = seq[a:b]
        out[name] = {"observed": obs, "consensus": cons, "box": box,
                     "matches": sum(x == y for x, y in zip(obs, cons))}
    return out


def load_artifacts(model_dir="model"):
    """Muat model + metadata. Kembalikan dict; kunci 'warnings' berisi peringatan versi."""
    art = {"warnings": []}
    art["rf"] = joblib.load(os.path.join(model_dir, "rf.joblib"))
    art["knn"] = joblib.load(os.path.join(model_dir, "knn.joblib"))
    for key, fn, default in (("meta", "meta.json", {}), ("results", "results.json", {}),
                             ("examples", "examples.json", [])):
        path = os.path.join(model_dir, fn)
        art[key] = json.load(open(path)) if os.path.exists(path) else default
    try:
        import sklearn
        trained = art["meta"].get("sklearn_version")
        if trained and trained != sklearn.__version__:
            art["warnings"].append(f"Model dilatih dengan scikit-learn {trained}, aplikasi memakai {sklearn.__version__}. "
                                   "Samakan versi di requirements.txt.")
    except Exception:
        pass
    return art
