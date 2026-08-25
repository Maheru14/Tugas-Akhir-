import os
import io
import json
import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional

from preprocessing import preprocess_single, preprocess_series
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

app = FastAPI(title="Sentimen Analisis API")

# Setup CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE = os.path.dirname(__file__)

LABEL_MAP = {
    0.0: "Negatif", 1.0: "Positif",
    0:   "Negatif", 1:   "Positif",
}

LABEL_TEXT_MAP = {
    "negatif": "Negatif", "positif": "Positif",
    "negative": "Negatif", "positive": "Positif",
    "0": "Negatif", "1": "Positif",
    "0.0": "Negatif", "1.0": "Positif",
}

CLASSES = ["Negatif", "Positif"]

# Load models
vec = joblib.load(os.path.join(BASE, "models/tfidf_vectorizer-2.pkl"))
nb  = joblib.load(os.path.join(BASE, "models/model_nb_best.pkl"))
svm = joblib.load(os.path.join(BASE, "models/model_svm_best.pkl"))

def normalize_label(val):
    return LABEL_TEXT_MAP.get(str(val).strip().lower(), str(val).strip())

def compute_metrics(y_true, y_pred, classes):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    tn, fp, fn, tp = cm.ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return float(round(acc * 100, 2)), float(round(prec * 100, 2)), float(round(f1 * 100, 2)), float(round(spec * 100, 2))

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
    if not texts:
        return []
    X = vec.transform(texts)
    cls = nb.classes_
    np_prob = nb.predict_proba(X)
    sp_prob = svm.predict_proba(X)
    sv_prob = (np_prob + sp_prob) / 2
    nb_pred_hard = nb.predict(X)
    svm_pred_hard = svm.predict(X)

    def lbl_sv(p, i):
        return LABEL_MAP.get(cls[int(np.argmax(p[i]))], str(cls[int(np.argmax(p[i]))]))

    def lbl_hard(pred_val):
        return LABEL_MAP.get(pred_val, str(pred_val))

    return [
        {
            "Prediksi NB": lbl_hard(nb_pred_hard[i]),
            "Prediksi SVM": lbl_hard(svm_pred_hard[i]),
            "Prediksi SoftVoting": lbl_sv(sv_prob, i),
        }
        for i in range(len(texts))
    ]

def read_csv_auto(file_obj):
    try:
        df = pd.read_csv(file_obj, sep=';', on_bad_lines='skip')
        if len(df.columns) == 1:
            file_obj.seek(0)
            df = pd.read_csv(file_obj, sep=',', on_bad_lines='skip')
    except Exception as e:
        raise e
    return df

class TextRequest(BaseModel):
    text: str

@app.get("/")
@app.get("/health")
def root():
    return {
        "status": "online",
        "message": "Sentimen Analisis API is running",
        "models": ["Multinomial Naive Bayes", "Support Vector Machine (SVM)", "Soft Voting Ensemble"],
        "classes": CLASSES
    }

@app.post("/predict/text")
async def predict_text(req: TextRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Teks kosong")
    steps, clean = preprocess_single(req.text)
    r_nb, r_svm, r_sv = predict_one(clean, vec, nb, svm)
    return {
        "text": req.text,
        "clean_text": clean,
        "steps": {
            "cleaning": steps.get("Cleaning", ""),
            "case_folding": steps.get("Case Folding", ""),
            "normalization": steps.get("Normalisasi", ""),
            "tokenization": steps.get("Tokenisasi", []),
            "negation_handling": steps.get("Negation Handling", []),
            "stopword_removal": steps.get("Stopword Removal", [])
        },
        "results": {
            "nb": r_nb,
            "svm": r_svm,
            "sv": r_sv
        }
    }

@app.post("/columns/csv")
async def get_csv_columns(file: UploadFile = File(...)):
    contents = await file.read()
    df = read_csv_auto(io.BytesIO(contents))
    return {
        "columns": list(df.columns),
        "total_rows": len(df),
        "preview": df.fillna("").head(5).to_dict(orient="records")
    }


@app.post("/predict/csv")
async def predict_csv(file: UploadFile = File(...), text_column: str = Form(...)):
    contents = await file.read()
    df = read_csv_auto(io.BytesIO(contents))
    
    if text_column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Kolom '{text_column}' tidak ditemukan")
        
    df_valid = df.copy()
    df_valid = df_valid.dropna(subset=[text_column])
    df_valid[text_column] = df_valid[text_column].astype(str)
    df_valid = df_valid[df_valid[text_column].str.strip() != ""]
    df_valid = df_valid[df_valid[text_column].str.lower() != "nan"]
    df_valid = df_valid.reset_index(drop=True)
    
    if df_valid.empty:
        raise HTTPException(status_code=400, detail="Tidak ada data valid untuk diproses")
        
    texts_raw = df_valid[text_column].tolist()
    clean_texts = []
    for t in texts_raw:
        _, c = preprocess_single(t)
        clean_texts.append(c)
        
    results = predict_many(clean_texts, vec, nb, svm)
    res_df = pd.DataFrame(results)
    
    out_df = df_valid.copy()
    out_df["Teks Preprocessed"] = clean_texts
    out_df["Prediksi NB"] = res_df["Prediksi NB"]
    out_df["Prediksi SVM"] = res_df["Prediksi SVM"]
    out_df["Prediksi SoftVoting"] = res_df["Prediksi SoftVoting"]
    
    def get_dist(key):
        return out_df[key].value_counts().to_dict()
        
    return {
        "distribution": {
            "nb": get_dist("Prediksi NB"),
            "svm": get_dist("Prediksi SVM"),
            "sv": get_dist("Prediksi SoftVoting")
        },
        "csv_preview": out_df.fillna("").head(100).to_dict(orient="records"),
        "total_rows": len(out_df)
    }

@app.post("/evaluate/csv")
async def evaluate_csv(
    file: UploadFile = File(...),
    text_column: str = Form(...),
    label_column: str = Form(...)
):
    contents = await file.read()
    df = read_csv_auto(io.BytesIO(contents))
    
    if text_column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Kolom teks '{text_column}' tidak ditemukan")
    if label_column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Kolom label '{label_column}' tidak ditemukan")
        
    df_eval = df.copy()
    df_eval = df_eval.dropna(subset=[text_column, label_column])
    df_eval[text_column] = df_eval[text_column].astype(str)
    df_eval[label_column] = df_eval[label_column].astype(str)
    df_eval = df_eval[df_eval[text_column].str.strip() != ""]
    df_eval = df_eval[df_eval[text_column].str.lower() != "nan"]
    df_eval = df_eval.reset_index(drop=True)
    
    if df_eval.empty:
        raise HTTPException(status_code=400, detail="Tidak ada data valid untuk dievaluasi")
        
    df_eval["__label_norm__"] = df_eval[label_column].apply(normalize_label)
    df_eval = df_eval[df_eval["__label_norm__"].isin(CLASSES)].reset_index(drop=True)
    
    if df_eval.empty:
        raise HTTPException(status_code=400, detail="Tidak ada baris dengan label valid (Negatif/Positif)")
        
    texts_raw = df_eval[text_column].tolist()
    clean_texts = []
    for t in texts_raw:
        _, c = preprocess_single(t)
        clean_texts.append(c)
        
    results = predict_many(clean_texts, vec, nb, svm)
    res_df = pd.DataFrame(results)
    
    y_true = df_eval["__label_norm__"].tolist()
    preds_nb = res_df["Prediksi NB"].tolist()
    preds_svm = res_df["Prediksi SVM"].tolist()
    preds_sv = res_df["Prediksi SoftVoting"].tolist()
    
    metrics = []
    cms = {}
    for model_name, y_pred in [
        ("Naive Bayes", preds_nb),
        ("SVM", preds_svm),
        ("Soft Voting", preds_sv)
    ]:
        acc, prec, f1, spec = compute_metrics(y_true, y_pred, CLASSES)
        cm = confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()
        metrics.append({
            "model": model_name,
            "accuracy": acc,
            "precision": prec,
            "specificity": spec,
            "f1_score": f1
        })
        cms[model_name] = cm
        
    out_df = df_eval.drop(columns=["__label_norm__"]).copy()
    out_df["Teks Preprocessed"] = clean_texts
    out_df["Label_Asli"] = y_true
    out_df["Prediksi_NB"] = preds_nb
    out_df["Prediksi_SVM"] = preds_svm
    out_df["Prediksi_SoftVoting"] = preds_sv
    
    dist_data = {
        "classes": CLASSES,
        "actual": [y_true.count(c) for c in CLASSES],
        "nb": [preds_nb.count(c) for c in CLASSES],
        "svm": [preds_svm.count(c) for c in CLASSES],
        "sv": [preds_sv.count(c) for c in CLASSES],
    }
    
    return {
        "metrics": metrics,
        "confusion_matrices": cms,
        "distribution": dist_data,
        "csv_preview": out_df.fillna("").head(100).to_dict(orient="records"),
        "total_rows": len(out_df)
    }


