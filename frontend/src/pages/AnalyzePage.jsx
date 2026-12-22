import React, { useEffect, useRef, useState } from "react";
import { Download, Eye, Loader2, Upload } from "lucide-react";
import { api } from "../api";
import { ErrorBanner, ProbabilityTriageStrip, StatusPill } from "../components/UI";

export default function AnalyzePage({ initialSampleId, onClearSample, onOpenXai }) {
  const [models, setModels] = useState([]);
  const [modelId, setModelId] = useState("");
  const [samples, setSamples] = useState([]);
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [selectedSample, setSelectedSample] = useState(null);
  const [showReticle, setShowReticle] = useState(true);
  const [fullXai, setFullXai] = useState(true);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState("");
  const [result, setResult] = useState(null);
  const inputRef = useRef(null);

  useEffect(() => {
    api.models()
      .then((res) => {
        setModels(res.models || []);
        setModelId(res.default_model_id || res.models?.[0]?.id || "");
      })
      .catch(() => {});
    api.datasetOverview()
      .then((res) => {
        const all = res.sample_catalog || [];
        const tumors = all.filter((s) => s.label === 1).slice(0, 4);
        const normals = all.filter((s) => s.label === 0).slice(0, 4);
        setSamples([...tumors, ...normals]);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (initialSampleId) {
      setSelectedSample(initialSampleId);
      setFile(null);
      setPreviewUrl(`/media/samples/${initialSampleId}.png`);
      setResult(null);
      onClearSample?.();
    }
  }, [initialSampleId]);

  const handleFilePick = (picked) => {
    if (!picked) return;
    setFile(picked);
    setSelectedSample(null);
    setResult(null);
    setErr("");
    setPreviewUrl(URL.createObjectURL(picked));
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const f = e.dataTransfer.files?.[0];
    if (f) handleFilePick(f);
  };

  const handleAnalyze = async () => {
    if (!file && !selectedSample) {
      setErr("Upload a histopathological image patch or select a sample patch first.");
      return;
    }
    setLoading(true);
    setErr("");
    try {
      const res = file
        ? await api.analyzeFile(file, modelId, fullXai)
        : await api.analyzeSample(selectedSample, modelId, fullXai);
      setResult(res);
    } catch (e) {
      setErr(e.message || "Analysis failed.");
    } finally {
      setLoading(false);
    }
  };

  const unc = result?.metadata?.uncertainty || {};
  const q = result?.quality_details || {};
  const rs = result?.research_summary || {};
  const xaiFiles = result?.xai?.files || {};

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-[22px] font-semibold tracking-[-0.015em] text-ink">Tissue analysis</h1>
          <p className="text-[14px] text-muted mt-1">
            Upload an H&amp;E lymph node tissue patch for calibrated prediction, uncertainty triage, quality check, and attribution mapping.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <select
            aria-label="Select model"
            className="hv-input"
            value={modelId}
            onChange={(e) => setModelId(e.target.value)}
          >
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name} {m.test_metrics?.roc_auc ? `(AUC ${Number(m.test_metrics.roc_auc).toFixed(3)})` : ""}
              </option>
            ))}
          </select>
          <button type="button" onClick={handleAnalyze} disabled={loading || (!file && !selectedSample)} className="hv-btn-primary">
            {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null}
            {loading ? "Analyzing…" : "Analyze patch"}
          </button>
        </div>
      </div>

      <ErrorBanner message={err} />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-5 space-y-5">
          <div className="hv-card p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-[15px] font-semibold text-ink">Input tissue patch</h2>
              <label className="inline-flex items-center gap-1.5 text-[12px] text-muted cursor-pointer">
                <input type="checkbox" checked={showReticle} onChange={(e) => setShowReticle(e.target.checked)} />
                32×32 reticle
              </label>
            </div>

            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={handleDrop}
              onClick={() => inputRef.current?.click()}
              className="border border-dashed border-control rounded-md bg-frame p-4 cursor-pointer flex flex-col items-center justify-center min-h-[248px] text-center hover:border-accent transition-colors"
            >
              <input
                ref={inputRef}
                type="file"
                accept="image/png,image/jpeg,image/tiff,image/bmp,image/webp"
                className="hidden"
                onChange={(e) => handleFilePick(e.target.files?.[0])}
              />
              {previewUrl ? (
                <div className="relative w-52 h-52 rounded overflow-hidden border border-line bg-white">
                  <img src={previewUrl} alt="Tissue preview" className="w-full h-full object-cover" />
                  {showReticle && (
                    <div
                      className="absolute pointer-events-none"
                      title="PCam central 32×32 target region"
                      style={{
                        top: "33.33%",
                        left: "33.33%",
                        width: "33.33%",
                        height: "33.33%",
                        border: "1.5px dashed rgba(255,255,255,0.92)",
                        boxShadow: "0 0 0 1px rgba(19,20,22,0.55)",
                      }}
                    />
                  )}
                </div>
              ) : (
                <>
                  <Upload className="w-6 h-6 text-muted mb-2" />
                  <div className="text-[13px] font-medium text-ink">Drop an RGB patch or click to browse</div>
                  <div className="text-[12px] text-muted mt-1">PNG, JPEG, TIFF, BMP, WebP (native PCam scale 96×96 px)</div>
                </>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] text-muted">
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={fullXai} onChange={(e) => setFullXai(e.target.checked)} />
                Compute full 4-method XAI (Grad-CAM, ++, IG, Occlusion)
              </label>
            </div>

            {samples.length > 0 && (
              <div className="flex flex-wrap items-center gap-2 pt-1 border-t border-rule">
                <span className="text-[12px] text-muted">Quick-load real PCam patch:</span>
                <button
                  type="button"
                  onClick={() => {
                    const s = samples.find((x) => x.label === 1);
                    if (!s) return;
                    setSelectedSample(s.id); setFile(null); setPreviewUrl(s.url); setResult(null); setErr("");
                  }}
                  className="hv-pill hv-pill-negative cursor-pointer hover:opacity-85"
                >
                  Sample Tumor
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const s = samples.find((x) => x.label === 0);
                    if (!s) return;
                    setSelectedSample(s.id); setFile(null); setPreviewUrl(s.url); setResult(null); setErr("");
                  }}
                  className="hv-pill hv-pill-positive cursor-pointer hover:opacity-85"
                >
                  Sample Normal
                </button>
              </div>
            )}
          </div>

          {samples.length > 0 && (
            <div className="hv-card p-5">
              <h3 className="text-[14px] font-semibold text-ink mb-1">Official PCam test samples</h3>
              <p className="text-[12px] text-muted mb-3">4 Tumor + 4 Normal held-out patches (click to load, ground truth shown)</p>
              <div className="grid grid-cols-4 gap-2.5">
                {samples.map((s) => {
                  const active = selectedSample === s.id;
                  const isTumor = s.label === 1;
                  return (
                    <button
                      type="button"
                      key={s.id}
                      onClick={() => {
                        setSelectedSample(s.id);
                        setFile(null);
                        setPreviewUrl(s.url);
                        setResult(null);
                        setErr("");
                      }}
                      className={`group rounded border p-1 text-left transition-colors ${
                        active ? "border-accent bg-active" : "border-line hover:border-accent"
                      }`}
                    >
                      <img src={s.url} alt={s.id} className="w-full aspect-square object-cover rounded-sm" />
                      <div className={`text-[11px] font-medium mt-1 truncate ${isTumor ? "text-crimson" : "text-accent"}`}>
                        {s.class_name}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        <div className="lg:col-span-7 space-y-5">
          {!result ? (
            <div className="hv-card p-8 text-center">
              <div className="text-[15px] font-semibold text-ink">Awaiting patch inference</div>
              <p className="text-[13px] text-muted mt-1 max-w-md mx-auto">
                Select a model and click Analyze patch to compute calibrated tumour probability, Monte Carlo Dropout and TTA uncertainty, image quality checks, and Grad-CAM attribution maps.
              </p>
            </div>
          ) : (
            <>
              <div className="hv-card p-5 space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <h2 className="text-[18px] font-semibold text-ink">{result.predicted_class}</h2>
                      <StatusPill predictedClass={result.predicted_class} isUncertain={result.is_uncertain} />
                    </div>
                    <div className="text-[12px] text-muted mt-0.5">
                      {result.model_name} · Case <span className="font-mono">{result.id}</span> · {result.inference_time_ms.toFixed(0)} ms
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <button type="button" onClick={() => onOpenXai(result.id)} className="hv-btn-secondary">
                      <Eye className="w-3.5 h-3.5" />
                      Compare XAI
                    </button>
                    <a href={`/api/reports/prediction/${result.id}/pdf`} className="hv-btn-secondary" target="_blank" rel="noreferrer">
                      <Download className="w-3.5 h-3.5" />
                      PDF report
                    </a>
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 border border-line rounded-md overflow-hidden">
                  <div className="p-3">
                    <div className="text-[11px] text-muted">Tumour prob.</div>
                    <div className="text-[20px] font-normal num text-ink">{(result.tumour_probability * 100).toFixed(1)}%</div>
                  </div>
                  <div className="p-3 border-l border-line">
                    <div className="text-[11px] text-muted">Normal prob.</div>
                    <div className="text-[20px] font-normal num text-ink">{(result.normal_probability * 100).toFixed(1)}%</div>
                  </div>
                  <div className="p-3 border-t sm:border-t-0 sm:border-l border-line">
                    <div className="text-[11px] text-muted">Cal. confidence</div>
                    <div className="text-[20px] font-normal num text-ink">{(result.calibrated_confidence * 100).toFixed(1)}%</div>
                  </div>
                  <div className="p-3 border-l border-t sm:border-t-0 border-line">
                    <div className="text-[11px] text-muted">Exp. risk index</div>
                    <div className="text-[20px] font-normal num text-ink">{Number(result.experimental_risk_index).toFixed(1)}<span className="text-[12px] text-muted"> /100</span></div>
                  </div>
                </div>

                <ProbabilityTriageStrip tumourProb={result.tumour_probability} />

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-1">
                  <div className="bg-frame border border-line rounded-md p-3.5 text-[12px] space-y-1.5 min-w-0">
                    <div className="font-semibold text-ink">Uncertainty &amp; review triage</div>
                    <div className="flex justify-between gap-3"><span className="text-muted shrink-0">Status</span><span className="font-medium text-ink text-right">{result.review_status}</span></div>
                    <div className="flex justify-between gap-3"><span className="text-muted shrink-0">MC Dropout σ</span><span className="font-mono num">{Number(unc.mc_std ?? 0).toFixed(4)}</span></div>
                    <div className="flex justify-between gap-3"><span className="text-muted shrink-0">TTA σ (dihedral)</span><span className="font-mono num">{Number(unc.tta_std ?? 0).toFixed(4)}</span></div>
                    <div className="flex justify-between gap-3"><span className="text-muted shrink-0">Normalized entropy</span><span className="font-mono num">{Number(unc.predictive_entropy ?? 0).toFixed(3)}</span></div>
                  </div>

                  <div className="bg-frame border border-line rounded-md p-3.5 text-[12px] space-y-1.5 min-w-0">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-ink">Image quality check</span>
                      <StatusPill label={result.image_quality_status} />
                    </div>
                    <div className="flex justify-between gap-3"><span className="text-muted shrink-0">Dimensions</span><span className="font-mono num">{q.width}×{q.height} px</span></div>
                    <div className="flex justify-between gap-3"><span className="text-muted shrink-0">Blur (Laplacian var.)</span><span className="font-mono num">{q.blur_laplacian_var ?? "—"}</span></div>
                    <div className="flex justify-between gap-3"><span className="text-muted shrink-0">Brightness / Contrast</span><span className="font-mono num">{q.mean_brightness ?? "—"} / {q.contrast_std ?? "—"}</span></div>
                    <div className="flex justify-between gap-3"><span className="text-muted shrink-0">Quality score</span><span className="font-mono num">{Number(result.quality_score).toFixed(2)}</span></div>
                  </div>
                </div>

                {q.warnings?.length > 0 && (
                  <div className="hv-notice">
                    <strong>Quality warnings:</strong> {q.warnings.join(" ")}
                  </div>
                )}

                {xaiFiles.gradcam && (
                  <div>
                    <div className="text-[13px] font-semibold text-ink mb-2">Grad-CAM visual attribution</div>
                    <div className="grid grid-cols-3 gap-3">
                      <figure>
                        <img src={xaiFiles.original} alt="Original" className="w-full aspect-square rounded border border-line object-cover" />
                        <figcaption className="text-[11px] text-muted mt-1">Original patch</figcaption>
                      </figure>
                      <figure>
                        <img src={xaiFiles.gradcam_map} alt="Grad-CAM heatmap" className="w-full aspect-square rounded border border-line object-cover" />
                        <figcaption className="text-[11px] text-muted mt-1">Grad-CAM map</figcaption>
                      </figure>
                      <figure>
                        <img src={xaiFiles.gradcam} alt="Grad-CAM overlay" className="w-full aspect-square rounded border border-line object-cover" />
                        <figcaption className="text-[11px] text-muted mt-1">Overlay</figcaption>
                      </figure>
                    </div>
                  </div>
                )}
              </div>

              <div className="hv-card p-5 space-y-2.5">
                <h3 className="text-[14px] font-semibold text-ink">Grounded AI research summary</h3>
                <p className="text-[13px] text-ink">{rs.prediction_explanation}</p>
                <p className="text-[13px] text-muted">{rs.visual_features_summary}</p>
                <p className="text-[13px] text-muted">{rs.confidence_explanation}</p>
                <p className="text-[13px] text-ink">{rs.review_guidance}</p>
                <div className="hv-notice mt-2">
                  {rs.limitations} Experimental risk index is not a clinical cancer grading or staging system.
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
