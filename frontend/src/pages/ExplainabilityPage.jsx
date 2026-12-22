import React, { useEffect, useState } from "react";
import { Download, Loader2, RefreshCw } from "lucide-react";
import { api } from "../api";
import { ErrorBanner, LoadingRows, StatusPill } from "../components/UI";

export default function ExplainabilityPage({ selectedCaseId, onSelectCase }) {
  const [cases, setCases] = useState([]);
  const [detail, setDetail] = useState(null);
  const [loading, setLoading] = useState(true);
  const [runningFull, setRunningFull] = useState(false);
  const [err, setErr] = useState("");

  const loadList = async () => {
    setLoading(true);
    setErr("");
    try {
      const res = await api.predictions({ limit: 40 });
      const items = res.items || [];
      setCases(items);
      const targetId = selectedCaseId && items.some((c) => c.id === selectedCaseId) ? selectedCaseId : items[0]?.id;
      if (targetId) {
        onSelectCase?.(targetId);
        const det = await api.predictionDetail(targetId);
        setDetail(det);
      }
    } catch (e) {
      setErr(e.message || "Failed to load analyzed cases.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadList();
  }, [selectedCaseId]);

  const handlePickCase = async (id) => {
    onSelectCase?.(id);
    setErr("");
    try {
      setDetail(await api.predictionDetail(id));
    } catch (e) {
      setErr(e.message);
    }
  };

  const handleRunFull = async () => {
    if (!detail) return;
    setRunningFull(true);
    setErr("");
    try {
      const updated = await api.regenerateXai(detail.id);
      setDetail(updated);
    } catch (e) {
      setErr(e.message || "Failed to compute full XAI bundle.");
    } finally {
      setRunningFull(false);
    }
  };

  const files = detail?.xai?.files || {};
  const metrics = detail?.xai?.metrics || {};
  const stats = metrics.stats || {};
  const cmps = metrics.comparisons || {};

  const panels = [
    { key: "original", title: "Original patch", note: "Input RGB H&E tissue (upscaled for display)" },
    { key: "gradcam", title: "Grad-CAM", note: "First-order gradient-weighted CAM" },
    { key: "gradcam_plus", title: "Grad-CAM++", note: "Higher-order gradient CAM weighting" },
    { key: "integrated_gradients", title: "Integrated Gradients", note: "Baseline-to-input Riemann integral" },
    { key: "occlusion", title: "Occlusion sensitivity", note: "Local mask perturbation probability drop" },
  ];

  const METHOD_LABELS = {
    gradcam: "Grad-CAM",
    gradcam_plus: "Grad-CAM++",
    integrated_gradients: "Integrated Gradients",
    occlusion: "Occlusion",
  };
  const PAIR_LABELS = {
    gradcam_vs_gradcam_plus: "Grad-CAM vs ++",
    gradcam_vs_ig: "Grad-CAM vs IG",
    gradcam_vs_occlusion: "Grad-CAM vs Occlusion",
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-[22px] font-semibold tracking-[-0.015em] text-ink">Explainable AI</h1>
          <p className="text-[14px] text-muted mt-1">
            Side-by-side attribution comparison across Grad-CAM, Grad-CAM++, Integrated Gradients, and Occlusion Sensitivity.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {cases.length > 0 && (
            <select
              aria-label="Select analyzed case"
              className="hv-input max-w-[260px]"
              value={detail?.id || ""}
              onChange={(e) => handlePickCase(e.target.value)}
            >
              {cases.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.filename.replace(".png", "")} ({c.predicted_class} {(c.tumour_probability * 100).toFixed(0)}%)
                </option>
              ))}
            </select>
          )}
          {detail && (
            <>
              <button type="button" onClick={handleRunFull} disabled={runningFull} className="hv-btn-secondary">
                {runningFull ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
                Recompute 4 methods
              </button>
              <a href={`/api/reports/prediction/${detail.id}/pdf`} target="_blank" rel="noreferrer" className="hv-btn-primary">
                <Download className="w-3.5 h-3.5" />
                Export PDF
              </a>
            </>
          )}
        </div>
      </div>

      <ErrorBanner message={err} onRetry={loadList} />

      <div className="hv-notice">
        Explainability heatmaps are model-attribution visualizations highlighting pixel regions that influenced the neural network output. They are <strong>not</strong> verified biological tumour segmentation masks or exact lesion boundaries.
      </div>

      {loading ? (
        <LoadingRows count={5} />
      ) : !detail ? (
        <div className="hv-card p-10 text-center text-[13px] text-muted">
          No analyzed patches available yet. Run Tissue Analysis on a patch to inspect multi-method attributions.
        </div>
      ) : (
        <>
          <div className="hv-card p-5 flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-[16px] font-semibold text-ink">{detail.filename}</span>
                  <StatusPill predictedClass={detail.predicted_class} isUncertain={detail.is_uncertain} />
                </div>
                <div className="text-[12px] text-muted mt-0.5">
                  Model: {detail.model_name} · Attribution backbone: {metrics.xai_backbone || detail.model_name} · Case <span className="font-mono">{detail.id}</span>
                </div>
              </div>
            </div>
            <div className="flex items-center gap-6 text-[13px]">
              <div>
                <div className="text-[11px] text-muted">Tumour prob.</div>
                <div className="font-mono font-medium num">{(detail.tumour_probability * 100).toFixed(1)}%</div>
              </div>
              <div>
                <div className="text-[11px] text-muted">Uncertainty</div>
                <div className="font-mono font-medium num">{Number(detail.uncertainty_score).toFixed(3)}</div>
              </div>
              <div>
                <div className="text-[11px] text-muted">Triage</div>
                <div className="font-medium text-ink">{detail.review_status}</div>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
            {panels.map((p) => (
              <div key={p.key} className="hv-card p-3 flex flex-col">
                {files[p.key] ? (
                  <img
                    src={files[p.key]}
                    alt={p.title}
                    className="w-full aspect-square object-cover rounded border border-line"
                  />
                ) : (
                  <div className="w-full aspect-square rounded border border-dashed border-control bg-frame flex items-center justify-center text-[11px] text-muted text-center p-2">
                    Click Recompute 4 methods
                  </div>
                )}
                <div className="text-[13px] font-semibold text-ink mt-2.5">{p.title}</div>
                <div className="text-[11px] text-muted mt-0.5">{p.note}</div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
            <div className="hv-card p-5 xl:col-span-6 min-w-0 flex flex-col">
              <div className="mb-3">
                <h2 className="text-[15px] font-semibold text-ink">Spatial focus metrics</h2>
                <p className="text-[12px] text-muted">Center 32×32 energy, salient area, and peak location</p>
              </div>
              <div className="overflow-x-auto">
                <table className="hv-table">
                  <thead>
                    <tr>
                      <th>Method</th>
                      <th className="num">Center</th>
                      <th className="num">≥0.65</th>
                      <th className="num">Peak (x, y)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {["gradcam", "gradcam_plus", "integrated_gradients", "occlusion"].map((k) => {
                      const s = stats[k];
                      if (!s) return null;
                      return (
                        <tr key={k}>
                          <td className="font-medium text-ink whitespace-nowrap">{METHOD_LABELS[k] || k}</td>
                          <td className="num">{(s.center_32x32_energy_fraction * 100).toFixed(1)}%</td>
                          <td className="num">{(s.high_salience_area_fraction * 100).toFixed(1)}%</td>
                          <td className="num">{s.peak_xy_norm?.[0]?.toFixed(2)}, {s.peak_xy_norm?.[1]?.toFixed(2)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="hv-card p-5 xl:col-span-6 min-w-0 flex flex-col">
              <div className="mb-3">
                <h2 className="text-[15px] font-semibold text-ink">Cross-method agreement</h2>
                <p className="text-[12px] text-muted">Pearson correlation and top-25% IoU overlap</p>
              </div>
              <div className="overflow-x-auto">
                <table className="hv-table">
                  <thead>
                    <tr>
                      <th>Pair</th>
                      <th className="num">Pearson r</th>
                      <th className="num">IoU@25%</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(cmps).map(([k, v]) => (
                      <tr key={k}>
                        <td className="font-medium text-ink whitespace-nowrap">{PAIR_LABELS[k] || k.replace(/_/g, " ")}</td>
                        <td className="num">{Number(v.pearson_correlation).toFixed(3)}</td>
                        <td className="num">{Number(v.top25_iou).toFixed(3)}</td>
                      </tr>
                    ))}
                    {Object.keys(cmps).length === 0 && (
                      <tr><td colSpan={3} className="text-muted">Recompute 4 methods to populate agreement metrics.</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
