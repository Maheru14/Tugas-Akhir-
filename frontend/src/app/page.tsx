"use client";
import React, { useState } from "react";

const getApiBase = () => {
  if (process.env.NEXT_PUBLIC_API_URL) return process.env.NEXT_PUBLIC_API_URL;
  if (typeof window !== "undefined" && window.location.hostname) {
    return `http://${window.location.hostname}:8000`;
  }
  return "http://localhost:8000";
};

export default function Home() {
  const API_BASE = getApiBase();
  const [activeTab, setActiveTab] = useState("predict-text");

  // Tab 1: Prediksi Teks Tunggal
  const [textInput, setTextInput] = useState("");
  const [singleResult, setSingleResult] = useState<any>(null);
  const [isLoadingSingle, setIsLoadingSingle] = useState(false);

  // Tab 2: Upload CSV
  const [csvFile, setCsvFile] = useState<File | null>(null);
  const [csvCols, setCsvCols] = useState<string[]>([]);
  const [selectedTextCol, setSelectedTextCol] = useState<string>("");
  const [isLoadingCsvCols, setIsLoadingCsvCols] = useState(false);
  const [isLoadingCsv, setIsLoadingCsv] = useState(false);
  const [csvResult, setCsvResult] = useState<any>(null);

  // Tab 3: Evaluasi Model
  const [evalFile, setEvalFile] = useState<File | null>(null);
  const [evalCols, setEvalCols] = useState<string[]>([]);
  const [selectedEvalTextCol, setSelectedEvalTextCol] = useState<string>("");
  const [selectedEvalLabelCol, setSelectedEvalLabelCol] = useState<string>("");
  const [isLoadingEvalCols, setIsLoadingEvalCols] = useState(false);
  const [isLoadingEval, setIsLoadingEval] = useState(false);
  const [evalResult, setEvalResult] = useState<any>(null);

  // ----------------------------------------------------
  // Handlers Tab 1
  // ----------------------------------------------------
  const handlePredictText = async () => {
    if (!textInput.trim()) return;
    setIsLoadingSingle(true);
    try {
      const res = await fetch(`${API_BASE}/predict/text`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: textInput })
      });
      if (!res.ok) throw new Error("Gagal melakukan prediksi");
      const data = await res.json();
      setSingleResult(data);
    } catch (e: any) {
      alert(e.message || "Gagal menghubungi server API");
    } finally {
      setIsLoadingSingle(false);
    }
  };

  // ----------------------------------------------------
  // Handlers Tab 2
  // ----------------------------------------------------
  const handleCsvFileChange = async (file: File | null) => {
    setCsvFile(file);
    setCsvResult(null);
    setCsvCols([]);
    setSelectedTextCol("");

    if (!file) return;

    setIsLoadingCsvCols(true);
    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch(`${API_BASE}/columns/csv`, {
        method: "POST",
        body: formData
      });

      if (!res.ok) throw new Error("Gagal membaca kolom CSV");
      const data = await res.json();
      setCsvCols(data.columns || []);

      const autoCol = data.columns.find((c: string) =>
        ["text", "teks", "tweet", "kalimat", "content"].includes(c.toLowerCase())
      );
      setSelectedTextCol(autoCol || data.columns[0] || "");
    } catch (e: any) {
      alert(e.message || "Gagal membaca file CSV");
    } finally {
      setIsLoadingCsvCols(false);
    }
  };

  const handleRunBatchCsv = async () => {
    if (!csvFile || !selectedTextCol) return;
    setIsLoadingCsv(true);

    try {
      const formData = new FormData();
      formData.append("file", csvFile);
      formData.append("text_column", selectedTextCol);

      const res = await fetch(`${API_BASE}/predict/csv`, {
        method: "POST",
        body: formData
      });

      if (!res.ok) throw new Error("Gagal memproses klasifikasi CSV");
      const data = await res.json();
      setCsvResult(data);
    } catch (e: any) {
      alert(e.message || "Terjadi kesalahan saat memproses data");
    } finally {
      setIsLoadingCsv(false);
    }
  };

  const downloadCsvResult = () => {
    if (!csvResult?.csv_preview) return;
    const items = csvResult.csv_preview;
    if (items.length === 0) return;

    const headers = Object.keys(items[0]);
    const csvRows = [
      headers.join(";"),
      ...items.map((row: any) =>
        headers
          .map((h) => {
            const val = String(row[h] ?? "").replace(/"/g, '""');
            return `"${val}"`;
          })
          .join(";")
      )
    ];

    const blob = new Blob([csvRows.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${csvFile?.name.replace(".csv", "") || "data"}_hasil_klasifikasi.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // ----------------------------------------------------
  // Handlers Tab 3
  // ----------------------------------------------------
  const handleEvalFileChange = async (file: File | null) => {
    setEvalFile(file);
    setEvalResult(null);
    setEvalCols([]);
    setSelectedEvalTextCol("");
    setSelectedEvalLabelCol("");

    if (!file) return;

    setIsLoadingEvalCols(true);
    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch(`${API_BASE}/columns/csv`, {
        method: "POST",
        body: formData
      });

      if (!res.ok) throw new Error("Gagal membaca kolom CSV");
      const data = await res.json();
      setEvalCols(data.columns || []);

      const autoText = data.columns.find((c: string) =>
        ["text", "teks", "tweet", "kalimat", "content"].includes(c.toLowerCase())
      );
      const autoLabel = data.columns.find((c: string) =>
        ["label", "sentimen", "sentiment", "kelas"].includes(c.toLowerCase())
      );

      setSelectedEvalTextCol(autoText || data.columns[0] || "");
      setSelectedEvalLabelCol(autoLabel || data.columns[1] || data.columns[0] || "");
    } catch (e: any) {
      alert(e.message || "Gagal membaca kolom CSV");
    } finally {
      setIsLoadingEvalCols(false);
    }
  };

  const handleRunEvaluation = async () => {
    if (!evalFile || !selectedEvalTextCol || !selectedEvalLabelCol) return;
    setIsLoadingEval(true);

    try {
      const formData = new FormData();
      formData.append("file", evalFile);
      formData.append("text_column", selectedEvalTextCol);
      formData.append("label_column", selectedEvalLabelCol);

      const res = await fetch(`${API_BASE}/evaluate/csv`, {
        method: "POST",
        body: formData
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || "Gagal mengevaluasi data");
      }

      const data = await res.json();
      setEvalResult(data);
    } catch (e: any) {
      alert(e.message || "Terjadi kesalahan evaluasi");
    } finally {
      setIsLoadingEval(false);
    }
  };

  const downloadEvalResult = () => {
    if (!evalResult?.csv_preview) return;
    const items = evalResult.csv_preview;
    if (items.length === 0) return;

    const headers = Object.keys(items[0]);
    const csvRows = [
      headers.join(";"),
      ...items.map((row: any) =>
        headers
          .map((h) => {
            const val = String(row[h] ?? "").replace(/"/g, '""');
            return `"${val}"`;
          })
          .join(";")
      )
    ];

    const blob = new Blob([csvRows.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${evalFile?.name.replace(".csv", "") || "evaluasi"}_hasil_evaluasi.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="container">
      {/* Header */}
      <header className="header">
        <h1>Sentimen Analisis</h1>
        <p>Naive Bayes &middot; SVM &middot; Soft Voting</p>
      </header>

      {/* Navbar Tabs */}
      <div className="navbar">
        <div className="nav-pill">
          <button
            className={`nav-item ${activeTab === "predict-text" ? "active" : ""}`}
            onClick={() => setActiveTab("predict-text")}
          >
            Prediksi Teks
          </button>
          <button
            className={`nav-item ${activeTab === "predict-csv" ? "active" : ""}`}
            onClick={() => setActiveTab("predict-csv")}
          >
            Upload CSV
          </button>
          <button
            className={`nav-item ${activeTab === "evaluate" ? "active" : ""}`}
            onClick={() => setActiveTab("evaluate")}
          >
            Evaluasi Model
          </button>
        </div>
      </div>

      {/* ── TAB 1: PREDIKSI TEKS ────────────────────────────────────────────── */}
      {activeTab === "predict-text" && (
        <div className="card">
          <h2>Klasifikasi Teks Tunggal</h2>
          <p className="card-desc">
            Masukkan kalimat untuk diprediksi sentimennya menggunakan Naive Bayes, SVM, dan Soft Voting.
          </p>

          <textarea
            rows={4}
            placeholder="Masukkan kalimat di sini..."
            value={textInput}
            onChange={(e) => setTextInput(e.target.value)}
          />

          <button
            className="btn"
            onClick={handlePredictText}
            disabled={isLoadingSingle || !textInput.trim()}
          >
            {isLoadingSingle ? "Memproses..." : "Analisis Sentimen"}
          </button>

          {singleResult && (
            <div style={{ marginTop: "2rem" }}>
              <h3>Hasil Klasifikasi</h3>
              <div className="grid-3">
                <div className="metric-box">
                  <div className="metric-label">Naive Bayes</div>
                  <div className="metric-value">
                    <span className={`badge ${singleResult.results.nb.label === "Positif" ? "badge-pos" : "badge-neg"}`}>
                      {singleResult.results.nb.label}
                    </span>
                  </div>
                  <div className="metric-sub">{singleResult.results.nb.conf}%</div>
                </div>

                <div className="metric-box">
                  <div className="metric-label">SVM</div>
                  <div className="metric-value">
                    <span className={`badge ${singleResult.results.svm.label === "Positif" ? "badge-pos" : "badge-neg"}`}>
                      {singleResult.results.svm.label}
                    </span>
                  </div>
                  <div className="metric-sub">{singleResult.results.svm.conf}%</div>
                </div>

                <div className="metric-box">
                  <div className="metric-label">Soft Voting</div>
                  <div className="metric-value">
                    <span className={`badge ${singleResult.results.sv.label === "Positif" ? "badge-pos" : "badge-neg"}`}>
                      {singleResult.results.sv.label}
                    </span>
                  </div>
                  <div className="metric-sub">{singleResult.results.sv.conf}%</div>
                </div>
              </div>

              <h3>Probabilitas per Kelas</h3>
              <div className="table-container">
                <table>
                  <thead>
                    <tr>
                      <th>Kelas</th>
                      <th style={{ textAlign: "center" }}>NB (%)</th>
                      <th style={{ textAlign: "center" }}>SVM (%)</th>
                      <th style={{ textAlign: "center" }}>Soft Voting (%)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.keys(singleResult.results.nb.proba).map((kelas) => (
                      <tr key={kelas}>
                        <td style={{ fontWeight: 600 }}>{kelas}</td>
                        <td style={{ textAlign: "center" }}>{singleResult.results.nb.proba[kelas]}%</td>
                        <td style={{ textAlign: "center" }}>{singleResult.results.svm.proba[kelas]}%</td>
                        <td style={{ textAlign: "center" }}>{singleResult.results.sv.proba[kelas]}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div style={{ marginTop: "1.25rem", fontSize: "0.9rem", color: "var(--text-muted)" }}>
                <strong>Teks Preprocessed:</strong> &ldquo;{singleResult.clean_text}&rdquo;
              </div>
            </div>
          )}
        </div>
      )}

      {/* ── TAB 2: UPLOAD CSV ────────────────────────────────────────────────── */}
      {activeTab === "predict-csv" && (
        <div className="card">
          <h2>Batch Prediksi via CSV</h2>
          <p className="card-desc">
            Upload file CSV yang berisi kolom teks tanpa label untuk diklasifikasi secara massal.
          </p>

          <div className="file-input-wrapper">
            <input
              type="file"
              accept=".csv"
              onChange={(e) => handleCsvFileChange(e.target.files?.[0] || null)}
            />
          </div>

          {isLoadingCsvCols && <p style={{ fontSize: "0.9rem", color: "var(--text-muted)" }}>Membaca kolom file...</p>}

          {csvCols.length > 0 && (
            <div style={{ marginBottom: "1.25rem" }}>
              <label style={{ display: "block", fontWeight: 600, fontSize: "0.9rem", marginBottom: "0.4rem" }}>
                Pilih Kolom Teks:
              </label>
              <select
                value={selectedTextCol}
                onChange={(e) => setSelectedTextCol(e.target.value)}
              >
                {csvCols.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>

              <button
                className="btn"
                onClick={handleRunBatchCsv}
                disabled={isLoadingCsv || !selectedTextCol}
              >
                {isLoadingCsv ? "Memproses..." : "Klasifikasi Semua Baris"}
              </button>
            </div>
          )}

          {csvResult && (
            <div style={{ marginTop: "2rem" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "1rem" }}>
                <h3>Distribusi Sentimen ({csvResult.total_rows} Baris)</h3>
                <button className="btn" onClick={downloadCsvResult}>
                  Download Hasil (CSV)
                </button>
              </div>

              <div className="grid-3">
                <div className="metric-box">
                  <div className="metric-label">Naive Bayes</div>
                  <div style={{ marginTop: "0.5rem" }}>
                    <span className="badge badge-pos" style={{ marginRight: "0.5rem" }}>
                      Positif: {csvResult.distribution.nb["Positif"] || 0}
                    </span>
                    <span className="badge badge-neg">
                      Negatif: {csvResult.distribution.nb["Negatif"] || 0}
                    </span>
                  </div>
                </div>

                <div className="metric-box">
                  <div className="metric-label">SVM</div>
                  <div style={{ marginTop: "0.5rem" }}>
                    <span className="badge badge-pos" style={{ marginRight: "0.5rem" }}>
                      Positif: {csvResult.distribution.svm["Positif"] || 0}
                    </span>
                    <span className="badge badge-neg">
                      Negatif: {csvResult.distribution.svm["Negatif"] || 0}
                    </span>
                  </div>
                </div>

                <div className="metric-box">
                  <div className="metric-label">Soft Voting</div>
                  <div style={{ marginTop: "0.5rem" }}>
                    <span className="badge badge-pos" style={{ marginRight: "0.5rem" }}>
                      Positif: {csvResult.distribution.sv["Positif"] || 0}
                    </span>
                    <span className="badge badge-neg">
                      Negatif: {csvResult.distribution.sv["Negatif"] || 0}
                    </span>
                  </div>
                </div>
              </div>

              <h3>Preview Hasil Klasifikasi</h3>
              <div className="table-container">
                <table>
                  <thead>
                    <tr>
                      <th style={{ width: "40px" }}>No</th>
                      <th>Teks</th>
                      <th style={{ textAlign: "center" }}>Prediksi NB</th>
                      <th style={{ textAlign: "center" }}>Prediksi SVM</th>
                      <th style={{ textAlign: "center" }}>Soft Voting</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(csvResult.csv_preview || []).slice(0, 10).map((row: any, idx: number) => (
                      <tr key={idx}>
                        <td style={{ color: "var(--text-muted)" }}>{idx + 1}</td>
                        <td style={{ maxWidth: "320px" }}>{row[selectedTextCol]}</td>
                        <td style={{ textAlign: "center" }}>
                          <span className={`badge ${row["Prediksi NB"] === "Positif" ? "badge-pos" : "badge-neg"}`}>
                            {row["Prediksi NB"]}
                          </span>
                        </td>
                        <td style={{ textAlign: "center" }}>
                          <span className={`badge ${row["Prediksi SVM"] === "Positif" ? "badge-pos" : "badge-neg"}`}>
                            {row["Prediksi SVM"]}
                          </span>
                        </td>
                        <td style={{ textAlign: "center" }}>
                          <span className={`badge ${row["Prediksi SoftVoting"] === "Positif" ? "badge-pos" : "badge-neg"}`}>
                            {row["Prediksi SoftVoting"]}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p style={{ fontSize: "0.8rem", color: "var(--text-muted)", marginTop: "0.5rem" }}>
                Menampilkan 10 baris pertama. Unduh file untuk melihat seluruh data.
              </p>
            </div>
          )}
        </div>
      )}

      {/* ── TAB 3: EVALUASI MODEL ────────────────────────────────────────────── */}
      {activeTab === "evaluate" && (
        <div className="card">
          <h2>Evaluasi Model</h2>
          <p className="card-desc">
            Upload file CSV berlabel untuk menguji akurasi, presisi, recall, F1-score, dan confusion matrix model.
          </p>

          <div className="file-input-wrapper">
            <input
              type="file"
              accept=".csv"
              onChange={(e) => handleEvalFileChange(e.target.files?.[0] || null)}
            />
          </div>

          {isLoadingEvalCols && <p style={{ fontSize: "0.9rem", color: "var(--text-muted)" }}>Membaca kolom file...</p>}

          {evalCols.length > 0 && (
            <div style={{ marginBottom: "1.25rem" }}>
              <div className="grid-2">
                <div>
                  <label style={{ display: "block", fontWeight: 600, fontSize: "0.9rem", marginBottom: "0.4rem" }}>
                    Kolom Teks:
                  </label>
                  <select
                    value={selectedEvalTextCol}
                    onChange={(e) => setSelectedEvalTextCol(e.target.value)}
                  >
                    {evalCols.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label style={{ display: "block", fontWeight: 600, fontSize: "0.9rem", marginBottom: "0.4rem" }}>
                    Kolom Label Asli:
                  </label>
                  <select
                    value={selectedEvalLabelCol}
                    onChange={(e) => setSelectedEvalLabelCol(e.target.value)}
                  >
                    {evalCols.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <button
                className="btn"
                onClick={handleRunEvaluation}
                disabled={isLoadingEval || !selectedEvalTextCol || !selectedEvalLabelCol}
                style={{ marginTop: "1rem" }}
              >
                {isLoadingEval ? "Mengevaluasi..." : "Evaluasi Model"}
              </button>
            </div>
          )}

          {evalResult && (
            <div style={{ marginTop: "2rem" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "1rem" }}>
                <h3>Metrik Evaluasi Model ({evalResult.total_rows} Baris)</h3>
                <button className="btn" onClick={downloadEvalResult}>
                  Download Hasil Evaluasi (CSV)
                </button>
              </div>

              {/* Table Metrik */}
              <div className="table-container">
                <table>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th style={{ textAlign: "center" }}>Accuracy (%)</th>
                      <th style={{ textAlign: "center" }}>Precision (%)</th>
                      <th style={{ textAlign: "center" }}>Specificity (%)</th>
                      <th style={{ textAlign: "center" }}>F1-Score (%)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(evalResult.metrics || []).map((m: any, idx: number) => (
                      <tr key={idx}>
                        <td style={{ fontWeight: 600 }}>{m.model}</td>
                        <td style={{ textAlign: "center", fontWeight: 700 }}>{m.accuracy}%</td>
                        <td style={{ textAlign: "center" }}>{m.precision}%</td>
                        <td style={{ textAlign: "center" }}>{m.specificity}%</td>
                        <td style={{ textAlign: "center", fontWeight: 700 }}>{m.f1_score}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Confusion Matrix Section */}
              <h3>Confusion Matrix</h3>
              <div className="grid-3">
                {Object.entries(evalResult.confusion_matrices || {}).map(([modelName, cm]: [string, any]) => {
                  const tn = cm[0][0];
                  const fp = cm[0][1];
                  const fn = cm[1][0];
                  const tp = cm[1][1];

                  return (
                    <div key={modelName} className="cm-container">
                      <div className="cm-title">{modelName}</div>
                      <table className="cm-table">
                        <thead>
                          <tr>
                            <th></th>
                            <th style={{ fontSize: "0.75rem", padding: "2px 6px" }}>Pred Neg</th>
                            <th style={{ fontSize: "0.75rem", padding: "2px 6px" }}>Pred Pos</th>
                          </tr>
                        </thead>
                        <tbody>
                          <tr>
                            <th style={{ fontSize: "0.75rem", padding: "2px 6px" }}>Akt Neg</th>
                            <td>
                              <div className="cm-cell correct">
                                <div className="cm-cell-val">{tn}</div>
                                <div className="cm-cell-lbl">TN</div>
                              </div>
                            </td>
                            <td>
                              <div className="cm-cell incorrect">
                                <div className="cm-cell-val">{fp}</div>
                                <div className="cm-cell-lbl">FP</div>
                              </div>
                            </td>
                          </tr>
                          <tr>
                            <th style={{ fontSize: "0.75rem", padding: "2px 6px" }}>Akt Pos</th>
                            <td>
                              <div className="cm-cell incorrect">
                                <div className="cm-cell-val">{fn}</div>
                                <div className="cm-cell-lbl">FN</div>
                              </div>
                            </td>
                            <td>
                              <div className="cm-cell correct">
                                <div className="cm-cell-val">{tp}</div>
                                <div className="cm-cell-lbl">TP</div>
                              </div>
                            </td>
                          </tr>
                        </tbody>
                      </table>
                    </div>
                  );
                })}
              </div>

              {/* Distribusi Prediksi vs Ground Truth */}
              <h3>Distribusi Prediksi vs Aktual</h3>
              <div className="table-container">
                <table>
                  <thead>
                    <tr>
                      <th>Kelas</th>
                      <th style={{ textAlign: "center" }}>Aktual</th>
                      <th style={{ textAlign: "center" }}>NB</th>
                      <th style={{ textAlign: "center" }}>SVM</th>
                      <th style={{ textAlign: "center" }}>Soft Voting</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(evalResult.distribution?.classes || ["Negatif", "Positif"]).map((cls: string, i: number) => (
                      <tr key={cls}>
                        <td style={{ fontWeight: 600 }}>{cls}</td>
                        <td style={{ textAlign: "center" }}>{evalResult.distribution?.actual[i]}</td>
                        <td style={{ textAlign: "center" }}>{evalResult.distribution?.nb[i]}</td>
                        <td style={{ textAlign: "center" }}>{evalResult.distribution?.svm[i]}</td>
                        <td style={{ textAlign: "center" }}>{evalResult.distribution?.sv[i]}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Footer */}
      <footer>
        <p>&copy; Tugas Akhir &middot; Sentimen Analisis</p>
      </footer>
    </div>
  );
}
