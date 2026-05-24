import os
import ast
import joblib
import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline

DEFAULT_DATASET_PATH = (
    "/Users/dianmaheru/Desktop/SKRIPSI/File/Sentimen Analisis/dataset/sekunder/preprocessing_project/preprocessing_data.csv"
)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

LABEL_MAP = {
    1.0: "Positif",
    0.0: "Negatif",
    1: "Positif",
    0: "Negatif",
}

SENTIMENT_LABEL_MAP = {
    'positif': 1.0,
    'negatif': 0.0,
}

def _ensure_models_dir():
    os.makedirs(MODELS_DIR, exist_ok=True)

def _parse_tweet_column(text):

    try:
        tokens = ast.literal_eval(str(text))
        if isinstance(tokens, list):
            return " ".join(str(t) for t in tokens)
    except Exception:
        pass
    return str(text)


def load_dataset(dataset_path: str = DEFAULT_DATASET_PATH):
    """
    Memuat dataset dari file CSV (separator ;).
    Dataset harus memiliki kolom tweet/text dan label/sentiment.
    Mendukung format tweet sebagai Python list-string.
    """
    try:
        df = pd.read_csv(dataset_path, sep=';', on_bad_lines='skip')
    except Exception:
        df = pd.read_csv(dataset_path, sep=';', encoding='latin1', on_bad_lines='skip')

    df.columns = df.columns.str.strip()

    # Deteksi kolom teks
    text_col = None
    for col in df.columns:
        if col.lower() in ['text', 'tweet', 'kalimat', 'teks', 'content']:
            text_col = col
            break

    # Jika kolom tweet berisi list-string, parse ke plain text
    if text_col is not None and not df[text_col].dropna().empty:
        sample = str(df[text_col].dropna().iloc[0]).strip()
        if sample.startswith('['):
            df[text_col] = df[text_col].apply(
                lambda x: _parse_tweet_column(x) if pd.notna(x) else ""
            )

    return df


def train_models(dataset_path: str = DEFAULT_DATASET_PATH) -> dict:
    """
    Melatih model NB dan SVM menggunakan dataset yang diberikan.
    Menyimpan vectorizer, model NB, dan model SVM ke folder models/.
    
    Returns:
        dict dengan keys: vectorizer, nb_model, svm_model, label_encoder, classes
    """
    _ensure_models_dir()

    # --- Load data ---
    df = load_dataset(dataset_path)
    # Kolom sudah di-strip di load_dataset, tidak perlu ulang

    # Cari kolom teks dan label
    text_col = None
    label_col = None
    for col in df.columns:
        if col.lower() in ['text', 'tweet', 'kalimat', 'teks', 'content']:
            text_col = col
        if col.lower() in ['label', 'sentiment', 'sentimen']:
            label_col = col

    if text_col is None or label_col is None:
        raise ValueError(
            f"Kolom text/label tidak ditemukan. Kolom tersedia: {list(df.columns)}"
        )

    # Drop baris kosong
    df = df.dropna(subset=[text_col, label_col])
    df[text_col] = df[text_col].astype(str)

    # Konversi label: jika label berupa teks (Positif/Negatif/Netral) -> float
    if df[label_col].dtype == object:
        df[label_col] = (
            df[label_col]
            .str.strip()
            .str.lower()
            .map(SENTIMENT_LABEL_MAP)
        )
    else:
        df[label_col] = df[label_col].astype(float)

    # Drop baris yang labelnya tidak dikenali
    df = df.dropna(subset=[label_col])

    # Filter hanya kelas yang valid
    valid_labels = [0.0, 1.0, 2.0]
    df = df[df[label_col].isin(valid_labels)]

    X = df[text_col].values
    y = df[label_col].values

    # --- TF-IDF Vectorizer ---
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )
    X_tfidf = vectorizer.fit_transform(X)

    # --- Naive Bayes ---
    nb_model = MultinomialNB(alpha=1.0)
    nb_model.fit(X_tfidf, y)

    # --- SVM ---
    svm_model = SVC(
        kernel='linear',
        C=1.0,
        probability=True,   # Aktifkan probabilitas untuk soft voting
        random_state=42,
    )
    svm_model.fit(X_tfidf, y)

    # Simpan ke disk
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "tfidf_vectorizer-2.pkl"))
    joblib.dump(nb_model, os.path.join(MODELS_DIR, "model_nb_best.pkl"))
    joblib.dump(svm_model, os.path.join(MODELS_DIR, "model_svm_best.pkl"))
    joblib.dump(sorted(np.unique(y)), os.path.join(MODELS_DIR, "classes.pkl"))

    return {
        "vectorizer": vectorizer,
        "nb_model": nb_model,
        "svm_model": svm_model,
        "classes": sorted(np.unique(y)),
    }


def load_models() -> dict:
    """
    Memuat model NB, SVM, dan vectorizer dari disk.
    Jika belum ada, melatih ulang dari dataset default.
    
    Returns:
        dict dengan keys: vectorizer, nb_model, svm_model, classes
    """
    nb_path = os.path.join(MODELS_DIR, "model_nb_best.pkl")
    svm_path = os.path.join(MODELS_DIR, "model_svm_best.pkl")
    vec_path = os.path.join(MODELS_DIR, "tfidf_vectorizer-2.pkl")
    cls_path = os.path.join(MODELS_DIR, "classes.pkl")

    if all(os.path.exists(p) for p in [nb_path, svm_path, vec_path, cls_path]):
        return {
            "vectorizer": joblib.load(vec_path),
            "nb_model": joblib.load(nb_path),
            "svm_model": joblib.load(svm_path),
            "classes": joblib.load(cls_path),
        }
    else:
        return train_models()


def _soft_voting(proba_nb: np.ndarray, proba_svm: np.ndarray) -> np.ndarray:
    """Hitung rata-rata probabilitas NB dan SVM (soft voting)."""
    return (proba_nb + proba_svm) / 2.0


def predict_single(text: str, models: dict) -> dict:
    """
    Prediksi label untuk satu teks menggunakan NB, SVM, dan Soft Voting.
    
    Args:
        text: Teks yang sudah dipreprocess (string bersih)
        models: dict dari load_models()
    
    Returns:
        dict berisi hasil prediksi dan probabilitas ketiga model
    """
    vectorizer = models["vectorizer"]
    nb_model = models["nb_model"]
    svm_model = models["svm_model"]
    classes = models["classes"]

    if not text or not text.strip():
        return {
            "error": "Teks kosong setelah preprocessing",
            "nb": None, "svm": None, "soft_voting": None,
        }

    X = vectorizer.transform([text])

    # --- NB ---
    nb_proba = nb_model.predict_proba(X)[0]
    nb_label = classes[int(np.argmax(nb_proba))]
    nb_confidence = float(np.max(nb_proba)) * 100

    # --- SVM ---
    svm_proba = svm_model.predict_proba(X)[0]
    svm_label = classes[int(np.argmax(svm_proba))]
    svm_confidence = float(np.max(svm_proba)) * 100

    # --- Soft Voting ---
    sv_proba = _soft_voting(nb_proba, svm_proba)
    sv_label = classes[int(np.argmax(sv_proba))]
    sv_confidence = float(np.max(sv_proba)) * 100

    return {
        "nb": {
            "label_raw": nb_label,
            "label": LABEL_MAP.get(nb_label, str(nb_label)),
            "confidence": nb_confidence,
            "proba": {LABEL_MAP.get(c, str(c)): round(float(p) * 100, 2)
                      for c, p in zip(classes, nb_proba)},
        },
        "svm": {
            "label_raw": svm_label,
            "label": LABEL_MAP.get(svm_label, str(svm_label)),
            "confidence": svm_confidence,
            "proba": {LABEL_MAP.get(c, str(c)): round(float(p) * 100, 2)
                      for c, p in zip(classes, svm_proba)},
        },
        "soft_voting": {
            "label_raw": sv_label,
            "label": LABEL_MAP.get(sv_label, str(sv_label)),
            "confidence": sv_confidence,
            "proba": {LABEL_MAP.get(c, str(c)): round(float(p) * 100, 2)
                      for c, p in zip(classes, sv_proba)},
        },
    }


def predict_batch(texts: list, models: dict) -> list:
    """
    Prediksi label untuk list teks menggunakan NB, SVM, dan Soft Voting.
    
    Args:
        texts: list of preprocessed strings
        models: dict dari load_models()
    
    Returns:
        list of dicts, masing-masing berisi hasil ketiga model
    """
    vectorizer = models["vectorizer"]
    nb_model = models["nb_model"]
    svm_model = models["svm_model"]
    classes = models["classes"]

    # Filter teks kosong: ganti dengan string kosong
    clean_texts = [t if (isinstance(t, str) and t.strip()) else "" for t in texts]

    # Transform semua sekaligus
    X = vectorizer.transform(clean_texts)

    nb_probas = nb_model.predict_proba(X)
    svm_probas = svm_model.predict_proba(X)
    sv_probas = _soft_voting(nb_probas, svm_probas)

    results = []
    for i in range(len(texts)):
        nb_idx = int(np.argmax(nb_probas[i]))
        svm_idx = int(np.argmax(svm_probas[i]))
        sv_idx = int(np.argmax(sv_probas[i]))

        results.append({
            "nb_label": LABEL_MAP.get(classes[nb_idx], str(classes[nb_idx])),
            "nb_confidence": round(float(nb_probas[i][nb_idx]) * 100, 2),
            "svm_label": LABEL_MAP.get(classes[svm_idx], str(classes[svm_idx])),
            "svm_confidence": round(float(svm_probas[i][svm_idx]) * 100, 2),
            "sv_label": LABEL_MAP.get(classes[sv_idx], str(classes[sv_idx])),
            "sv_confidence": round(float(sv_probas[i][sv_idx]) * 100, 2),
        })

    return results


def get_top_tfidf_features(text: str, vectorizer, top_n: int = 10) -> list:
    """
    Mengambil fitur TF-IDF dengan bobot tertinggi dari sebuah teks.
    
    Returns:
        list of (kata, skor) diurut dari terbesar
    """
    X = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    cx = X.tocoo()

    features = []
    for i, j, v in zip(cx.row, cx.col, cx.data):
        features.append((feature_names[j], round(float(v), 4)))

    features.sort(key=lambda x: x[1], reverse=True)
    return features[:top_n]
