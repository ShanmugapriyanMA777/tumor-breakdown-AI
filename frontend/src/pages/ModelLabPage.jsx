import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import { ErrorBanner, LoadingRows } from "../components/UI";

const CURVE_COLORS = ["#be123c", "#6b21a8", "#9333ea", "#e11d48", "#4c1d95", "#7c688a", "#1e1026"];

export default function ModelLabPage() {
  const [data, setData] = useState(null);
  const [selectedTag, setSelectedTag] = useState("");
  const [err, setErr] = useState("");
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    setErr("");
    try {
      const res = await api.modelLab();
      setData(res);
      setSelectedTag(res.models?.[0]?.tag || "");
    } catch (e) {
      setErr(e.message || "Failed to load model laboratory data.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  if (loading) return <LoadingRows count={6} />;
  if (err) return <ErrorBanner message={err} onRetry={load} />;

  const models = data?.models || [];
  const ensemble = data?.ensemble;
  const exps = data?.experiments || {};
  const allRows = [
    ...models.map((m) => ({ ...m, isEnsemble: false })),
    ...(ensemble ? [{ tag: "ensemble", model_name: ensemble.name, test_metrics: ensemble.test_metrics, inference_ms_per_image: null, isEnsemble: true }] : []),
  ].sort((a, b) => (b.test_metrics?.roc_auc ?? 0) - (a.test_metrics?.roc_auc ?? 0));

  const selectedModel = models.find((m) => m.tag === selectedTag) || models[0];
  const cm = selectedModel?.test_metrics?.confusion_matrix;

  // Build aligned ROC plot grid
  const rocSeries = allRows.slice(0, 5).filter((r) => r.test_metrics?.roc_curve?.length);
  const rocGrid = [];
  for (let i = 0; i <= 20; i++) {
    const fpr = i / 20;
    const pt = { fpr: Number(fpr.toFixed(2)), diag: Number(fpr.toFixed(2)) };
    rocSeries.forEach((s) => {
      const curve = s.test_metrics.roc_curve;
      let nearest = curve[0];
      let bestD = Infinity;
      for (const c of curve) {
        const d = Math.abs(c.x - fpr);
        if (d < bestD) { bestD = d; nearest = c; }
      }
      pt[s.tag] = nearest ? nearest.y : fpr;
    });
    rocGrid.push(pt);
  }

  const degRows = (exps.experiment_6_image_degradation?.results || []).map((r) => ({
    label: r.mode === "clean" ? "Clean" : `${r.mode.replace("_", " ")} (${r.severity})`,
    roc_auc: r.roc_auc,
  }));

  const augRows = exps.experiment_4_augmentation_and_hpo?.runs || [];
  const ext = exps.experiment_8_external_pathmnist;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-[22px] font-semibold tracking-[-0.015em] text-ink">Model laboratory</h1>
          <p className="text-[14px] text-muted mt-1">
            Architecture benchmarks, calibration, ROC curves, confusion matrices, and research experiments 1–10 on held-out PCam splits.
          </p>
        </div>
        {models.length > 0 && (
          <select
            aria-label="Inspect model diagnostics"
            className="hv-input"
            value={selectedTag}
            onChange={(e) => setSelectedTag(e.target.value)}
          >
            {models.map((m) => (
              <option key={m.tag} value={m.tag}>{m.model_name}</option>
            ))}
          </select>
        )}
      </div>

      <div className="hv-card p-5">
        <div className="mb-3">
          <h2 className="text-[15px] font-semibold text-ink">Measured model comparison (official PCam test split)</h2>
          <p className="text-[12px] text-muted">All metrics computed from real PyTorch checkpoints. Temperature scaling calibrated on validation logits.</p>
        </div>
        <div className="overflow-x-auto">
        <table className="hv-table">
          <thead>
            <tr>
              <th>Architecture</th>
              <th className="num">Train N</th>
              <th className="num">Accuracy</th>
              <th className="num">Precision</th>
              <th className="num">Recall</th>
              <th className="num">Spec.</th>
              <th className="num">F1</th>
              <th className="num">ROC-AUC</th>
              <th className="num">PR-AUC</th>
              <th className="num">MCC</th>
              <th className="num">Brier</th>
              <th className="num">ms/img</th>
            </tr>
          </thead>
          <tbody>
            {allRows.map((r) => {
              const tm = r.test_metrics || {};
              return (
                <tr key={r.tag} className={r.isEnsemble ? "bg-frame" : ""}>
                  <td className="font-medium text-ink whitespace-nowrap">{r.model_name}</td>
                  <td className="num text-muted">{r.config?.train_samples ?? "—"}</td>
                  <td className="num">{Number(tm.accuracy ?? 0).toFixed(4)}</td>
                  <td className="num">{Number(tm.precision ?? 0).toFixed(4)}</td>
                  <td className="num">{Number(tm.recall ?? 0).toFixed(4)}</td>
                  <td className="num">{Number(tm.specificity ?? 0).toFixed(4)}</td>
                  <td className="num">{Number(tm.f1 ?? 0).toFixed(4)}</td>
                  <td className="num font-medium">{Number(tm.roc_auc ?? 0).toFixed(4)}</td>
                  <td className="num">{Number(tm.pr_auc ?? 0).toFixed(4)}</td>
                  <td className="num">{Number(tm.mcc ?? 0).toFixed(4)}</td>
                  <td className="num">{Number(tm.brier_score ?? 0).toFixed(4)}</td>
                  <td className="num text-muted">{r.inference_ms_per_image ? Number(r.inference_ms_per_image).toFixed(1) : "—"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
        <div className="hv-card p-5 min-w-0">
          <h2 className="text-[15px] font-semibold text-ink mb-1">ROC curves (test split)</h2>
          <p className="text-[12px] text-muted mb-3">True positive rate vs false positive rate</p>
          <div className="w-full min-h-[260px]">
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={rocGrid} margin={{ top: 8, right: 12, left: 4, bottom: 8 }}>
                <CartesianGrid vertical={false} stroke="#e5e8ea" />
                <XAxis dataKey="fpr" type="number" domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tick={{ fontSize: 11, fill: "#585f63" }} tickLine={false} />
                <YAxis width={36} domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tick={{ fontSize: 11, fill: "#585f63" }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={{ border: "1px solid #e4e9eb", borderRadius: 6, fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line isAnimationActive={false} type="linear" dataKey="diag" name="Chance" stroke="#9ca3af" strokeDasharray="4 4" dot={false} strokeWidth={1} />
                {rocSeries.map((s, idx) => (
                  <Line
                    key={s.tag}
                    isAnimationActive={false}
                    type="linear"
                    dataKey={s.tag}
                    name={s.model_name.replace("Weighted Ensemble (Top-3)", "Ensemble")}
                    stroke={CURVE_COLORS[idx % CURVE_COLORS.length]}
                    strokeWidth={s.isEnsemble ? 2.4 : 1.6}
                    dot={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="hv-card p-5">
          <h2 className="text-[15px] font-semibold text-ink mb-1">
            Training history ({selectedModel?.model_name || "Select model"})
          </h2>
          <p className="text-[12px] text-muted mb-3">Train vs validation log-loss across frozen &amp; fine-tuning epochs</p>
          <div className="w-full min-h-[260px]">
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={selectedModel?.history || []} margin={{ top: 8, right: 12, left: 4, bottom: 8 }}>
                <CartesianGrid vertical={false} stroke="#e5e8ea" />
                <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: "#585f63" }} tickLine={false} />
                <YAxis width={38} tick={{ fontSize: 11, fill: "#585f63" }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={{ border: "1px solid #e4e9eb", borderRadius: 6, fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line isAnimationActive={false} type="linear" dataKey="train_loss" name="Train loss" stroke="#6b21a8" strokeWidth={2} />
                <Line isAnimationActive={false} type="linear" dataKey="val_loss" name="Val loss" stroke="#be123c" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-stretch">
        <div className="hv-card p-5 min-w-0">
          <h2 className="text-[15px] font-semibold text-ink mb-1">Confusion matrix</h2>
          <p className="text-[12px] text-muted mb-4">{selectedModel?.model_name} (threshold 0.50)</p>
          {cm ? (
            <div className="grid grid-cols-2 gap-2.5 text-center">
              <div className="border border-line bg-frame rounded p-4">
                <div className="text-[11px] text-muted">True Negative (TN)</div>
                <div className="text-[22px] font-mono num text-ink mt-1">{cm.tn}</div>
              </div>
              <div className="border border-[#fecdd3] bg-[#ffe4e6] rounded p-4">
                <div className="text-[11px] text-[#9f1239]">False Positive (FP)</div>
                <div className="text-[22px] font-mono num text-[#9f1239] mt-1">{cm.fp}</div>
              </div>
              <div className="border border-[#fbcfe8] bg-[#fdf2f8] rounded p-4">
                <div className="text-[11px] text-[#9d174d]">False Negative (FN)</div>
                <div className="text-[22px] font-mono num text-[#9d174d] mt-1">{cm.fn}</div>
              </div>
              <div className="border border-[#e9d5ff] bg-[#f3e8ff] rounded p-4">
                <div className="text-[11px] text-[#581c87]">True Positive (TP)</div>
                <div className="text-[22px] font-mono num text-[#581c87] mt-1">{cm.tp}</div>
              </div>
            </div>
          ) : (
            <div className="text-[13px] text-muted">No confusion matrix available.</div>
          )}
        </div>

        <div className="hv-card p-5 lg:col-span-2 min-w-0">
          <h2 className="text-[15px] font-semibold text-ink mb-1">Experiment 6: Image degradation robustness</h2>
          <p className="text-[12px] text-muted mb-3">Test ROC-AUC under blur, brightness shift, low contrast, noise, and JPEG artifacts</p>
          {degRows.length === 0 ? (
            <div className="text-[13px] text-muted py-6">Degradation experiment results not generated yet.</div>
          ) : (
            <div className="w-full min-h-[220px]">
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={degRows} margin={{ top: 6, right: 12, left: 4, bottom: 42 }}>
                  <CartesianGrid vertical={false} stroke="#e5e8ea" />
                  <XAxis dataKey="label" tick={{ fontSize: 10, fill: "#585f63" }} interval={0} angle={-28} textAnchor="end" tickLine={false} />
                  <YAxis width={36} domain={[0.4, 1.0]} tick={{ fontSize: 11, fill: "#585f63" }} axisLine={false} tickLine={false} />
                  <Tooltip formatter={(v) => [Number(v).toFixed(4), "ROC-AUC"]} contentStyle={{ border: "1px solid #e4e9eb", borderRadius: 6, fontSize: 12 }} />
                  <Bar isAnimationActive={false} dataKey="roc_auc" radius={[3, 3, 0, 0]} maxBarSize={28}>
                    {degRows.map((entry) => (
                      <Cell
                        key={entry.label}
                        fill={
                          entry.label === "Clean"
                            ? "#581c87"
                            : entry.label.includes("(0.7)")
                            ? "#be123c"
                            : "#9333ea"
                        }
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {augRows.length > 0 && (
        <div className="hv-card p-5">
          <h2 className="text-[15px] font-semibold text-ink mb-1">Experiment 4: Augmentation, MixUp/CutMix, and loss ablation</h2>
          <p className="text-[12px] text-muted mb-3">Controlled EfficientNet-B0 ablation on identical splits and seed</p>
          <div className="overflow-x-auto">
          <table className="hv-table">
            <thead>
              <tr>
                <th>Configuration</th>
                <th>Augmentation</th>
                <th>MixUp/CutMix</th>
                <th>Loss</th>
                <th className="num">LR</th>
                <th className="num">Test Acc.</th>
                <th className="num">Test F1</th>
                <th className="num">Test AUC</th>
                <th className="num">Brier</th>
              </tr>
            </thead>
            <tbody>
              {augRows.map((a) => (
                <tr key={a.tag}>
                  <td className="font-medium text-ink">{a.setting}</td>
                  <td className="text-muted">{a.aug_profile}</td>
                  <td className="text-muted">{a.mixup_cutmix ? "Enabled" : "Off"}</td>
                  <td className="text-muted uppercase">{a.loss}</td>
                  <td className="num">{a.lr_head}</td>
                  <td className="num">{Number(a.test_accuracy).toFixed(4)}</td>
                  <td className="num">{Number(a.test_f1).toFixed(4)}</td>
                  <td className="num font-medium">{Number(a.test_roc_auc).toFixed(4)}</td>
                  <td className="num">{Number(a.test_brier).toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          </div>
        </div>
      )}

      {ext && ext.status === "completed" && (
        <div className="hv-card p-5">
          <h2 className="text-[15px] font-semibold text-ink mb-1">Experiment 8: External cross-organ evaluation (PathMNIST)</h2>
          <p className="text-[12px] text-muted mb-3">{ext.domain_shift_interpretation}</p>
          <div className="grid grid-cols-2 sm:grid-cols-4 border border-line rounded-md overflow-hidden">
            <div className="p-3"><div className="text-[11px] text-muted">Samples</div><div className="text-[18px] font-mono num">{ext.metrics?.n_samples}</div></div>
            <div className="p-3 border-l border-line"><div className="text-[11px] text-muted">Accuracy</div><div className="text-[18px] font-mono num">{Number(ext.metrics?.accuracy ?? 0).toFixed(4)}</div></div>
            <div className="p-3 border-t sm:border-t-0 sm:border-l border-line"><div className="text-[11px] text-muted">ROC-AUC</div><div className="text-[18px] font-mono num">{Number(ext.metrics?.roc_auc ?? 0).toFixed(4)}</div></div>
            <div className="p-3 border-l border-t sm:border-t-0 border-line"><div className="text-[11px] text-muted">F1-Score</div><div className="text-[18px] font-mono num">{Number(ext.metrics?.f1 ?? 0).toFixed(4)}</div></div>
          </div>
        </div>
      )}
    </div>
  );
}
