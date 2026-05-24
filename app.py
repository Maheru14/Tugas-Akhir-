import io, os, joblib, numpy as np, pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from preprocessing import preprocess_single, preprocess_series

LABEL_MAP = {
    0.0: "Negatif", 1.0: "Positif",
    0:   "Negatif", 1:   "Positif",
}

LABEL_TEXT_MAP = {
    "negatif": "Negatif",
    "positif": "Positif",
    "negative": "Negatif",
    "positive": "Positif",
    "0": "Negatif",
    "1": "Positif",
    "0.0": "Negatif",
    "1.0": "Positif",
}

CLASSES = ["Negatif", "Positif"]

BASE = os.path.dirname(__file__)

@st.cache_resource
def load_models():
    vec = joblib.load(os.path.join(BASE, "models/tfidf_vectorizer-2.pkl"))
    nb  = joblib.load(os.path.join(BASE, "models/model_nb_best.pkl"))
    svm = joblib.load(os.path.join(BASE, "models/model_svm_best.pkl"))
    return vec, nb, svm


def predict_one(text, vec, nb, svm):
    X   = vec.transform([text])
    cls = nb.classes_
    np_ = nb.predict_proba(X)[0]
    sp_ = svm.predict_proba(X)[0]
    sv_ = (np_ + sp_) / 2

    def fmt(p):
        i = int(np.argmax(p))
        return {
            "label": LABEL_MAP.get(cls[i], str(cls[i])),
            "conf":  round(float(p[i]) * 100, 2),
            "proba": {
                LABEL_MAP.get(c, str(c)): round(float(v) * 100, 2)
                for c, v in zip(cls, p)
            },
        }
    return fmt(np_), fmt(sp_), fmt(sv_)


def predict_many(texts, vec, nb, svm):
    X    = vec.transform(texts)
    cls  = nb.classes_

    # 1. Ambil Probabilitas HANYA untuk kebutuhan Soft Voting
    np_prob  = nb.predict_proba(X)
    sp_prob  = svm.predict_proba(X)
    sv_prob  = (np_prob + sp_prob) / 2

    # 2. Ambil Prediksi Keras (Hard Prediction) langsung dari model agar SAMA dengan Colab
    nb_pred_hard = nb.predict(X)
    svm_pred_hard = svm.predict(X)

    # 3. Helper untuk mapping label
    def lbl_sv(p, i):
        return LABEL_MAP.get(cls[int(np.argmax(p[i]))], str(cls[int(np.argmax(p[i]))]))

    def lbl_hard(pred_val):
        return LABEL_MAP.get(pred_val, str(pred_val))

    return [
        {
            "Prediksi NB":         lbl_hard(nb_pred_hard[i]),
            "Prediksi SVM":        lbl_hard(svm_pred_hard[i]),
            "Prediksi SoftVoting": lbl_sv(sv_prob, i),
        }
        for i in range(len(texts))
    ]


def to_csv(df):
    buf = io.BytesIO()
    df.to_csv(buf, index=False, sep=';', encoding='utf-8-sig')
    return buf.getvalue()


def normalize_label(val):
    """Normalisasi label CSV berlabel ke string baku (Negatif/Positif)."""
    return LABEL_TEXT_MAP.get(str(val).strip().lower(), str(val).strip())


def read_csv_auto(file_obj):
    """Baca CSV dengan deteksi otomatis separator ; atau ,"""
    try:
        df = pd.read_csv(file_obj, sep=';', on_bad_lines='skip')
        if len(df.columns) == 1:
            file_obj.seek(0)
            df = pd.read_csv(file_obj, sep=',', on_bad_lines='skip')
    except Exception as e:
        raise e
    return df


def plot_confusion_matrices(y_true, preds_nb, preds_svm, preds_sv, classes):
    """Plot 3 confusion matrix berdampingan sebagai heatmap."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.patch.set_facecolor('#0f172a')

    model_data = [
        ("Naive Bayes",  preds_nb,  "#6366f1"),
        ("SVM",          preds_svm, "#22d3ee"),
        ("Soft Voting",  preds_sv,  "#a78bfa"),
    ]

    for ax, (title, y_pred, color) in zip(axes, model_data):
        cm = confusion_matrix(y_true, y_pred, labels=classes)

        # Custom colormap dari putih ke warna model
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "custom", ["#1e293b", color], N=256
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap=cmap,
            xticklabels=classes,
            yticklabels=classes,
            ax=ax,
            linewidths=0.5,
            linecolor='#334155',
            annot_kws={"size": 14, "weight": "bold", "color": "white"},
            cbar=False,
        )
        ax.set_title(title, color='white', fontsize=13, fontweight='bold', pad=10)
        ax.set_xlabel("Prediksi", color='#94a3b8', fontsize=10)
        ax.set_ylabel("Aktual", color='#94a3b8', fontsize=10)
        ax.tick_params(colors='#cbd5e1', labelsize=10)
        ax.set_facecolor('#0f172a')
        for spine in ax.spines.values():
            spine.set_edgecolor('#334155')

    plt.tight_layout(pad=2.0)
    return fig


def compute_metrics(y_true, y_pred, classes):
    acc  = accuracy_score(y_true, y_pred)
    # Gunakan weighted agar sama dengan Colab
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    # Untuk Specificity tetap hitung manual dari CM
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return round(acc*100, 2), round(prec*100, 2), round(f1*100, 2), round(spec*100, 2)


st.set_page_config(page_title="Analisis Sentimen", layout="wide")
st.title("Analisis Sentimen")
st.caption("Naive Bayes · SVM · Soft Voting")
st.divider()

try:
    vec, nb, svm = load_models()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.info("Pastikan file berikut ada di folder yang sama dengan app.py:\n- tfidf_vectorizer-2.pkl\n- model_nb_best.pkl\n- model_svm_best.pkl")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Prediksi Teks", "Upload CSV", "Evaluasi Model"])


# ── TAB 1: Klasifikasi Teks Tunggal ──────────────────────────────────────────
with tab1:
    txt = st.text_area("Masukkan kalimat:", height=100)
    if st.button("Analisis Sentimen", type="primary"):
        if not txt.strip():
            st.warning("Silahkan masukan teks.")
        else:
            steps, clean = preprocess_single(txt)

            st.subheader("Hasil Klasifikasi")
            r_nb, r_svm, r_sv = predict_one(clean, vec, nb, svm)

            c1, c2, c3 = st.columns(3)
            for col, name, r in [
                (c1, "Naive Bayes", r_nb),
                (c2, "SVM", r_svm),
                (c3, "Soft Voting", r_sv),
            ]:
                col.metric(name, r["label"], f"{r['conf']}%")

            st.subheader("Probabilitas per Kelas")
            st.dataframe(
                pd.DataFrame({
                    "Kelas":          list(r_nb["proba"].keys()),
                    "NB (%)":         list(r_nb["proba"].values()),
                    "SVM (%)":        list(r_svm["proba"].values()),
                    "SoftVoting (%)": list(r_sv["proba"].values()),
                }),
                hide_index=True,
                use_container_width=True,
            )


# ── TAB 2: Upload CSV (tanpa label) ──────────────────────────────────────────
with tab2:
    csv_f = st.file_uploader("Upload file CSV:", type="csv", key="tab2_upload")
    if csv_f:
        try:
            raw = read_csv_auto(csv_f)
        except Exception as e:
            st.error(str(e)); st.stop()

        st.write(f"{len(raw)} baris, {len(raw.columns)} kolom")
        st.caption("Preview 5 baris pertama:")
        st.dataframe(
            raw.head(5).reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )

        auto    = [c for c in raw.columns if c.lower() in ['text','tweet','kalimat','teks','content']]
        col_sel = st.selectbox(
            "Kolom teks:",
            raw.columns,
            index=list(raw.columns).index(auto[0]) if auto else 0,
            key="tab2_col",
        )

        if st.button("Klasifikasi Semua Baris", type="primary", key="tab2_btn"):
            df_valid    = raw.copy()
            df_valid    = df_valid.dropna(subset=[col_sel])
            df_valid[col_sel] = df_valid[col_sel].astype(str)
            df_valid    = df_valid[df_valid[col_sel].str.strip() != ""]
            df_valid    = df_valid[df_valid[col_sel].str.lower() != "nan"]
            df_valid    = df_valid.reset_index(drop=True)

            if df_valid.empty:
                st.error("Tidak ada data valid untuk diklasifikasi.")
                st.stop()

            texts_raw   = df_valid[col_sel].tolist()
            prog        = st.progress(0, text="Preprocessing...")
            clean_texts = []
            for i, t in enumerate(texts_raw):
                _, c = preprocess_single(t)
                clean_texts.append(c)
                prog.progress((i+1)/len(texts_raw), text=f"Preprocessing {i+1}/{len(texts_raw)}")

            prog.progress(1.0, text="Mengklasifikasi...")
            results = predict_many(clean_texts, vec, nb, svm)
            res_df  = pd.DataFrame(results)
            prog.empty()

            out_df = df_valid.copy()
            out_df["Teks Preprocessed"]  = clean_texts
            out_df["Prediksi NB"]        = res_df["Prediksi NB"]
            out_df["Prediksi SVM"]       = res_df["Prediksi SVM"]
            out_df["Prediksi SoftVoting"] = res_df["Prediksi SoftVoting"]

            st.subheader("Distribusi Sentimen")
            d1, d2, d3 = st.columns(3)
            for col, key, title in [
                (d1, "Prediksi NB", "Naive Bayes"),
                (d2, "Prediksi SVM", "SVM"),
                (d3, "Prediksi SoftVoting", "Soft Voting"),
            ]:
                df_dist = res_df[key].value_counts().reset_index()
                df_dist.columns = ["Sentimen", "Jumlah"]
                col.caption(title)
                col.dataframe(df_dist, hide_index=True, use_container_width=True)

            fname = csv_f.name.replace(".csv", "")
            st.subheader("Unduh Hasil")
            st.download_button(
                "Download Hasil Klasifikasi (CSV)",
                to_csv(out_df),
                f"{fname}_hasil_klasifikasi.csv",
                "text/csv",
                use_container_width=True,
            )


# ── TAB 3: Evaluasi Model (CSV Berlabel) ─────────────────────────────────────
with tab3:

    eval_f = st.file_uploader("Upload CSV berlabel:", type="csv", key="tab3_upload")
    if eval_f:
        try:
            eval_raw = read_csv_auto(eval_f)
        except Exception as e:
            st.error(str(e)); st.stop()

        st.write(f"{len(eval_raw)} baris, {len(eval_raw.columns)} kolom")
        st.caption("Preview 5 baris pertama:")
        st.dataframe(
            eval_raw.head(5).reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )

        col_a, col_b = st.columns(2)
        auto_text  = [c for c in eval_raw.columns if c.lower() in ['text','tweet','kalimat','teks','content']]
        auto_label = [c for c in eval_raw.columns if c.lower() in ['label','sentiment','sentimen','kelas']]

        with col_a:
            text_col = st.selectbox(
                "Kolom teks:",
                eval_raw.columns,
                index=list(eval_raw.columns).index(auto_text[0]) if auto_text else 0,
                key="eval_text_col",
            )
        with col_b:
            label_col = st.selectbox(
                "Kolom label:",
                eval_raw.columns,
                index=list(eval_raw.columns).index(auto_label[0]) if auto_label else 0,
                key="eval_label_col",
            )

        if st.button("Evaluasi Model", type="primary", key="eval_btn"):

            # ── Bersihkan data ────────────────────────────────────────────────
            df_eval = eval_raw.copy()
            df_eval = df_eval.dropna(subset=[text_col, label_col])
            df_eval[text_col]  = df_eval[text_col].astype(str)
            df_eval[label_col] = df_eval[label_col].astype(str)
            df_eval = df_eval[df_eval[text_col].str.strip() != ""]
            df_eval = df_eval[df_eval[text_col].str.lower() != "nan"]
            df_eval = df_eval.reset_index(drop=True)

            if df_eval.empty:
                st.error("File tidak memiliki data yang valid.")
                st.stop()

            # ── Normalisasi label asli ────────────────────────────────────────
            df_eval["__label_norm__"] = df_eval[label_col].apply(normalize_label)
            unknown = df_eval[~df_eval["__label_norm__"].isin(CLASSES)]
            if not unknown.empty:
                st.warning(
                    f"⚠️ {len(unknown)} baris memiliki label tidak dikenali dan akan dilewati: "
                    f"{unknown['__label_norm__'].unique().tolist()}"
                )
                df_eval = df_eval[df_eval["__label_norm__"].isin(CLASSES)].reset_index(drop=True)

            if df_eval.empty:
                st.error("Tidak ada baris dengan label yang valid (Negatif/Positif).")
                st.stop()

            # ── Preprocessing ─────────────────────────────────────────────────
            texts_raw  = df_eval[text_col].tolist()
            prog       = st.progress(0, text="Preprocessing...")
            clean_texts = []
            for i, t in enumerate(texts_raw):
                _, c = preprocess_single(t)
                clean_texts.append(c)
                prog.progress((i+1)/len(texts_raw), text=f"Preprocessing {i+1}/{len(texts_raw)}")

            prog.progress(1.0, text="Mengklasifikasi...")
            results = predict_many(clean_texts, vec, nb, svm)
            res_df  = pd.DataFrame(results)
            prog.empty()

            y_true   = df_eval["__label_norm__"].tolist()
            preds_nb  = res_df["Prediksi NB"].tolist()
            preds_svm = res_df["Prediksi SVM"].tolist()
            preds_sv  = res_df["Prediksi SoftVoting"].tolist()

            # ── Metrik Evaluasi ───────────────────────────────────────────────
            st.subheader("Metrik Evaluasi Model")

            metrics_data = []
            for model_name, y_pred in [
                ("Naive Bayes",  preds_nb),
                ("SVM",          preds_svm),
                ("Soft Voting",  preds_sv),
            ]:
                acc, prec, f1, spec = compute_metrics(y_true, y_pred, CLASSES)
                metrics_data.append({
                    "Model":            model_name,
                    "Accuracy (%)":     acc,
                    "Precision (%)":    prec,
                    "Specificity (%)":  spec,
                    "F1-Score (%)":     f1,
                })

            metrics_df = pd.DataFrame(metrics_data)

            # Tampilkan tabel metrik evaluasi
            st.dataframe(
                metrics_df.style
                    .format({
                        "Accuracy (%)":    "{:.2f}",
                        "Precision (%)":   "{:.2f}",
                        "Specificity (%)": "{:.2f}",
                        "F1-Score (%)":    "{:.2f}",
                    })
                    .highlight_max(
                        subset=["Accuracy (%)","Precision (%)","Specificity (%)","F1-Score (%)"],
                        color="#1e3a5f",
                        axis=0,
                    )
                    .set_properties(**{"text-align": "center"}),
                use_container_width=True,
                hide_index=True,
            )

            # ── Confusion Matrix ──────────────────────────────────────────────
            st.subheader("Confusion Matrix")

            fig = plot_confusion_matrices(y_true, preds_nb, preds_svm, preds_sv, CLASSES)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            # ── Distribusi Prediksi vs Aktual ─────────────────────────────────
            st.subheader("Distribusi Prediksi vs Aktual")

            dist_data = {
                "Label": CLASSES,
                "Aktual":       [y_true.count(c) for c in CLASSES],
                "NB":           [preds_nb.count(c) for c in CLASSES],
                "SVM":          [preds_svm.count(c) for c in CLASSES],
                "Soft Voting":  [preds_sv.count(c) for c in CLASSES],
            }
            st.dataframe(
                pd.DataFrame(dist_data),
                hide_index=True,
                use_container_width=True,
            )

            # ── Siapkan CSV Download ──────────────────────────────────────────
            out_eval = df_eval.drop(columns=["__label_norm__"]).copy()
            out_eval["Teks Preprocessed"]   = clean_texts
            out_eval["Label_Asli"]          = y_true
            out_eval["Prediksi_NB"]         = preds_nb
            out_eval["Prediksi_SVM"]        = preds_svm
            out_eval["Prediksi_SoftVoting"] = preds_sv

            # ── Download ──────────────────────────────────────────────────────
            st.subheader("Unduh Hasil")
            fname_eval = eval_f.name.replace(".csv", "")
            st.download_button(
                "Download CSV Hasil Evaluasi (Semua Model)",
                to_csv(out_eval),
                f"{fname_eval}_evaluasi_ketiga_model.csv",
                "text/csv",
                use_container_width=True,
            )

