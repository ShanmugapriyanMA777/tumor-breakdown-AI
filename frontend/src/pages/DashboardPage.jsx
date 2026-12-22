import React, { useEffect, useState } from "react";
import { ArrowRight, Upload } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { ErrorBanner, KpiStrip, LoadingRows, StatusPill, formatShortTime } from "../components/UI";

function shortArchName(name) {
  return (name || "")
    .replace("Weighted Ensemble (Top-3)", "Ensemble")
    .replace("Vision Transformer (ViT)", "ViT-Tiny")
    .replace("EfficientNet-B0", "EffNet-B0")
    .replace("EfficientNet-B3", "EffNet-B3")
    .replace("ConvNeXt-Tiny", "ConvNeXt")
    .replace("Baseline CNN", "Baseline");
}

export default function DashboardPage({ onNavigate, onSelectCase }) {
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    setErr("");
    try {
      const res = await api.dashboard();
      setData(res);
    } catch (e) {
      setErr(e.message || "Failed to load dashboard overview.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const counts = data?.counts || { total_analyzed: 0, tumor_positive: 0, normal_negative: 0, uncertain_review: 0 };
  const leaderboard = (data?.leaderboard || []).map((m) => ({
    ...m,
    shortName: shortArchName(m.name),
  }));
  const best = data?.best_model;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-[22px] font-semibold tracking-[-0.015em] text-ink">Overview</h1>
          <p className="text-[14px] text-muted mt-1">
            {best
              ? `Active default model: ${best.name} (PCam test ROC-AUC ${(best.metrics?.roc_auc ?? 0).toFixed(4)}).`
              : "PatchCamelyon lymph node metastasis research and explainability workbench."}
          </p>
        </div>
        <button type="button" onClick={() => onNavigate("analyze")} className="hv-btn-primary">
          <Upload className="w-3.5 h-3.5" />
          Analyze patch
        </button>
      </div>

      <ErrorBanner message={err} onRetry={load} />

      <KpiStrip
        items={[
          { label: "Images analyzed", value: String(counts.total_analyzed), sub: "Workspace DB" },
          {
            label: "Tumour-positive",
            value: String(counts.tumor_positive),
            sub: counts.total_analyzed ? `${((counts.tumor_positive / counts.total_analyzed) * 100).toFixed(1)}% of total` : "No cases yet",
          },
          {
            label: "Normal-negative",
            value: String(counts.normal_negative),
            sub: counts.total_analyzed ? `${((counts.normal_negative / counts.total_analyzed) * 100).toFixed(1)}% of total` : "No cases yet",
          },
          {
            label: "Flagged for review",
            value: String(counts.uncertain_review),
            sub: "High uncertainty",
          },
        ]}
      />

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6 items-stretch">
        <div className="hv-card p-5 xl:col-span-2 flex flex-col">
          <div className="flex items-start justify-between gap-3 mb-4">
            <div className="min-w-0">
              <h2 className="text-[15px] font-semibold text-ink">Model benchmark (ROC-AUC)</h2>
              <p className="text-[13px] text-muted">Measured on held-out official PatchCamelyon test split</p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate("lab")}
              className="text-[13px] font-medium text-accent hover:underline inline-flex items-center gap-1 whitespace-nowrap shrink-0"
            >
              Model lab <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
          {loading ? (
            <LoadingRows count={4} />
          ) : leaderboard.length === 0 ? (
            <div className="border border-dashed border-control rounded-md py-12 text-center text-[13px] text-muted">
              No trained model benchmarks found yet. Complete training to populate comparisons.
            </div>
          ) : (
            <div className="flex-1 min-h-[270px] w-full">
              <ResponsiveContainer width="100%" height={270}>
                <BarChart data={leaderboard} margin={{ top: 8, right: 12, left: 4, bottom: 26 }}>
                  <CartesianGrid vertical={false} stroke="#ece3f1" />
                  <XAxis
                    dataKey="shortName"
                    tick={{ fontSize: 11, fill: "#5f4d6b" }}
                    axisLine={{ stroke: "#d6c8e0" }}
                    tickLine={false}
                    interval={0}
                    angle={-22}
                    textAnchor="end"
                  />
                  <YAxis
                    width={36}
                    domain={[0.5, 1.0]}
                    ticks={[0.5, 0.6, 0.7, 0.8, 0.9, 1.0]}
                    tick={{ fontSize: 11, fill: "#5f4d6b" }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    formatter={(v) => [Number(v).toFixed(4), "ROC-AUC"]}
                    contentStyle={{ border: "1px solid #e5dae9", borderRadius: 6, fontSize: 12 }}
                  />
                  <Bar isAnimationActive={false} dataKey="roc_auc" radius={[3, 3, 0, 0]} maxBarSize={44}>
                    {leaderboard.map((entry, idx) => (
                      <Cell key={entry.id} fill={idx === 0 ? "#be123c" : "#6b21a8"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="hv-card p-5 flex flex-col min-w-0">
          <h2 className="text-[15px] font-semibold text-ink">Leaderboard</h2>
          <p className="text-[13px] text-muted mb-3">Test split F1 and ROC-AUC</p>
          {leaderboard.length === 0 ? (
            <div className="text-[13px] text-muted py-6">Awaiting model checkpoints.</div>
          ) : (
            <div className="overflow-x-auto">
            <table className="hv-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num">F1</th>
                  <th className="num">AUC</th>
                </tr>
              </thead>
              <tbody>
                {leaderboard.slice(0, 6).map((m) => (
                  <tr key={m.id}>
                    <td className="font-medium text-ink whitespace-nowrap" title={m.name}>
                      {m.shortName}
                    </td>
                    <td className="num">{Number(m.f1).toFixed(3)}</td>
                    <td className="num font-medium">{Number(m.roc_auc).toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            </div>
          )}
        </div>
      </div>

      <div className="hv-card p-5">
        <div className="flex items-center justify-between gap-3 mb-3">
          <div>
            <h2 className="text-[15px] font-semibold text-ink">Recent analyses</h2>
            <p className="text-[12px] text-muted">Latest single-patch and batch inferences stored in {data?.database?.backend || "database"}</p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate("batch")}
            className="text-[12px] font-medium text-accent hover:underline"
          >
            Batch analysis
          </button>
        </div>
        {loading ? (
          <LoadingRows count={3} />
        ) : !data?.recent_analyses?.length ? (
          <div className="border border-dashed border-control rounded-md py-8 px-4 text-center text-[13px] text-muted">
            No tissue patches analyzed yet. Upload a patch or run inference on a real PCam test sample in Tissue Analysis.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="hv-table">
              <thead>
                <tr>
                  <th>Case</th>
                  <th>Model</th>
                  <th>Status</th>
                  <th className="num">Tumour prob.</th>
                  <th className="num">Uncertainty</th>
                  <th>Quality</th>
                  <th className="num">Analyzed</th>
                </tr>
              </thead>
              <tbody>
                {data.recent_analyses.map((row) => (
                  <tr
                    key={row.id}
                    className="cursor-pointer hover:bg-frame"
                    onClick={() => {
                      onSelectCase(row.id);
                      onNavigate("xai");
                    }}
                  >
                    <td>
                      <div className="flex items-center gap-2.5">
                        {row.image_url ? (
                          <img src={row.image_url} alt={row.filename} className="w-8 h-8 rounded object-cover border border-line shrink-0" />
                        ) : (
                          <div className="w-8 h-8 rounded bg-raised border border-line shrink-0" />
                        )}
                        <div className="min-w-0">
                          <div className="font-medium text-ink truncate max-w-[200px]">{row.filename}</div>
                          <div className="font-mono text-[11px] text-muted">{row.id.slice(0, 8)}…</div>
                        </div>
                      </div>
                    </td>
                    <td className="text-muted whitespace-nowrap">{row.model_name}</td>
                    <td>
                      <StatusPill predictedClass={row.predicted_class} isUncertain={row.is_uncertain} />
                    </td>
                    <td className="num">{(row.tumour_probability * 100).toFixed(1)}%</td>
                    <td className="num">{Number(row.uncertainty_score).toFixed(3)}</td>
                    <td>
                      <StatusPill label={row.quality_status} />
                    </td>
                    <td className="num text-[12px] text-muted whitespace-nowrap">{formatShortTime(row.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="hv-notice">
        Research and clinical decision-support prototype only. Predictions and calibrated probabilities are not medical diagnoses and must not replace pathologist review.
      </div>
    </div>
  );
}
