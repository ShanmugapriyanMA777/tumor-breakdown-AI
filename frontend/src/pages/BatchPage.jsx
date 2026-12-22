import React, { useEffect, useRef, useState } from "react";
import { Download, Loader2, Upload } from "lucide-react";
import { api } from "../api";
import { ErrorBanner, KpiStrip, StatusPill } from "../components/UI";

export default function BatchPage({ onOpenXai }) {
  const [models, setModels] = useState([]);
  const [modelId, setModelId] = useState("");
  const [files, setFiles] = useState([]);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState("");
  const [batchResult, setBatchResult] = useState(null);
  const [filter, setFilter] = useState("all");
  const inputRef = useRef(null);

  useEffect(() => {
    api.models()
      .then((res) => {
        setModels(res.models || []);
        setModelId(res.default_model_id || res.models?.[0]?.id || "");
      })
      .catch(() => {});
  }, []);

  const handleRun = async () => {
    if (!files.length) {
      setErr("Choose one or more tissue image patches first.");
      return;
    }
    setLoading(true);
    setErr("");
    try {
      const res = await api.batchAnalyze(files, modelId, true);
      setBatchResult(res);
      setFilter("all");
    } catch (e) {
      setErr(e.message || "Batch analysis failed.");
    } finally {
      setLoading(false);
    }
  };

  const rows = (batchResult?.results || []).filter((r) => {
    if (filter === "tumor") return r.predicted_class === "Tumor";
    if (filter === "normal") return r.predicted_class === "Normal";
    if (filter === "uncertain") return r.is_uncertain;
    return true;
  });

  const s = batchResult?.summary;

  const loadSampleBatch = async () => {
    setErr("");
    try {
      const sampleNames = [
        "pcam_test_tumor_00.png",
        "pcam_test_tumor_06.png",
        "pcam_test_tumor_07.png",
        "pcam_test_normal_12.png",
        "pcam_test_normal_13.png",
        "pcam_test_normal_14.png",
      ];
      const loaded = await Promise.all(
        sampleNames.map(async (name) => {
          const r = await fetch(`/media/samples/${name}`);
          const blob = await r.blob();
          return new File([blob], name, { type: "image/png" });
        })
      );
      setFiles(loaded);
    } catch (e) {
      setErr("Could not load sample PCam patches: " + (e.message || ""));
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-[22px] font-semibold tracking-[-0.015em] text-ink">Batch analysis</h1>
          <p className="text-[14px] text-muted mt-1">
            Process up to 50 histopathological tissue patches with aggregate statistics, uncertainty filtering, and CSV export.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <select aria-label="Model for batch" className="hv-input" value={modelId} onChange={(e) => setModelId(e.target.value)}>
            {models.map((m) => (
              <option key={m.id} value={m.id}>{m.name}</option>
            ))}
          </select>
          <button type="button" onClick={handleRun} disabled={loading || !files.length} className="hv-btn-primary">
            {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null}
            {loading ? "Processing…" : `Run batch (${files.length})`}
          </button>
        </div>
      </div>

      <ErrorBanner message={err} />

      <div
        onClick={() => inputRef.current?.click()}
        className="hv-card border-dashed border-control bg-frame p-6 text-center cursor-pointer hover:border-accent transition-colors"
      >
        <input
          ref={inputRef}
          type="file"
          multiple
          accept="image/png,image/jpeg,image/tiff,image/bmp,image/webp"
          className="hidden"
          onChange={(e) => setFiles(Array.from(e.target.files || []))}
        />
        <Upload className="w-5 h-5 text-muted mx-auto mb-2" />
        <div className="text-[13px] font-medium text-ink">
          {files.length ? `${files.length} files selected` : "Click to select multiple histopathological patch images"}
        </div>
        <div className="text-[12px] text-muted mt-0.5">PNG, JPEG, TIFF, BMP, WebP. Maximum 50 files per run.</div>
      </div>
      <div className="flex items-center justify-center">
        <button type="button" onClick={loadSampleBatch} className="hv-btn-secondary">
          Load 6 sample PCam patches (3 Tumor + 3 Normal)
        </button>
      </div>

      {s && (
        <>
          <KpiStrip
            items={[
              { label: "Processed", value: String(s.processed), sub: `${s.failed} failed` },
              { label: "Tumour-positive", value: String(s.tumor_positive), sub: `${((s.tumor_positive / Math.max(s.processed, 1)) * 100).toFixed(1)}%` },
              { label: "Normal-negative", value: String(s.normal_negative), sub: `${((s.normal_negative / Math.max(s.processed, 1)) * 100).toFixed(1)}%` },
              { label: "Uncertain / review", value: String(s.uncertain_review), sub: `Mean p=${(s.mean_tumour_probability * 100).toFixed(1)}%` },
            ]}
          />

          <div className="hv-card p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-1 border-b border-line">
                {[
                  ["all", `All (${batchResult.results.length})`],
                  ["tumor", `Tumor (${s.tumor_positive})`],
                  ["normal", `Normal (${s.normal_negative})`],
                  ["uncertain", `Review (${s.uncertain_review})`],
                ].map(([key, lbl]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setFilter(key)}
                    className={`px-3 py-2 text-[13px] font-medium border-b-2 -mb-px transition-colors ${
                      filter === key ? "border-accent text-ink" : "border-transparent text-muted hover:text-ink"
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
              <a
                href={`/api/batch/${batchResult.batch_id}/export-csv`}
                className="hv-btn-secondary"
              >
                <Download className="w-3.5 h-3.5" />
                Export CSV
              </a>
            </div>

            <div className="overflow-x-auto">
              <table className="hv-table">
                <thead>
                  <tr>
                    <th>Patch</th>
                    <th>Prediction</th>
                    <th className="num">Tumour prob.</th>
                    <th className="num">Confidence</th>
                    <th className="num">Uncertainty</th>
                    <th>Quality</th>
                    <th>Triage</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.id} className="hover:bg-frame cursor-pointer" onClick={() => onOpenXai(r.id)}>
                      <td>
                        <div className="flex items-center gap-2.5">
                          <img src={r.image_url} alt={r.filename} className="w-7 h-7 rounded object-cover border border-line" />
                          <span className="font-medium text-ink truncate max-w-[180px]">{r.filename}</span>
                        </div>
                      </td>
                      <td><StatusPill predictedClass={r.predicted_class} isUncertain={r.is_uncertain} /></td>
                      <td className="num">{(r.tumour_probability * 100).toFixed(1)}%</td>
                      <td className="num">{(r.calibrated_confidence * 100).toFixed(1)}%</td>
                      <td className="num">{Number(r.uncertainty_score).toFixed(3)}</td>
                      <td><StatusPill label={r.image_quality_status} /></td>
                      <td className="text-[12px] text-muted whitespace-nowrap">{r.review_status}</td>
                    </tr>
                  ))}
                  {rows.length === 0 && (
                    <tr><td colSpan={7} className="text-muted text-center py-6">No patches match the selected filter.</td></tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
