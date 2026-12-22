import React, { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { ErrorBanner, KpiStrip, LoadingRows } from "../components/UI";

export default function DatasetExplorerPage({ onAnalyzeSample }) {
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const [loading, setLoading] = useState(true);
  const [clsFilter, setClsFilter] = useState("all");

  const load = async () => {
    setLoading(true);
    setErr("");
    try {
      setData(await api.datasetOverview());
    } catch (e) {
      setErr(e.message || "Failed to load dataset overview.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  if (loading) return <LoadingRows count={6} />;
  if (err) return <ErrorBanner message={err} onRetry={load} />;
  if (!data) return null;

  const off = data.official_splits || {};
  const totalOfficial = Object.values(off).reduce((acc, s) => acc + (s.total_patches || 0), 0);
  const act = data.active_splits || {};
  const part = data.partition_integrity || {};
  const splitChart = ["train", "valid", "test"].filter((s) => off[s]).map((s) => ({
    split: s === "valid" ? "Validation" : s.charAt(0).toUpperCase() + s.slice(1),
    normal: off[s].negative_normal,
    tumor: off[s].positive_tumor,
  }));

  const samples = (data.sample_catalog || []).filter((s) => {
    if (clsFilter === "tumor") return s.label === 1;
    if (clsFilter === "normal") return s.label === 0;
    return true;
  });

  const trainCheck = part.train || {};
  const testCheck = part.test || {};

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-[22px] font-semibold tracking-[-0.015em] text-ink">Dataset explorer</h1>
        <p className="text-[14px] text-muted mt-1">
          Official PatchCamelyon (PCam, Zenodo 2546921) corpus audit, WSI-disjoint leakage verification, RGB statistics, and held-out patch gallery.
        </p>
      </div>

      <KpiStrip
        items={[
          { label: "Official corpus", value: totalOfficial.toLocaleString(), sub: "96×96 RGB H&E patches" },
          { label: "Active train / val / test", value: `${part.train?.count ?? 0} / ${part.val?.count ?? 0} / ${part.test?.count ?? 0}`, sub: "100% Zenodo label parity" },
          { label: "Train↔Test WSI overlap", value: String(act.train_test_wsi_overlap ?? 0), sub: "Verified slide isolation" },
          { label: "Corrupted / dupes", value: `${trainCheck.corrupted_count ?? 0} / ${trainCheck.duplicates?.duplicate_count ?? 0}`, sub: `Test dupes: ${testCheck.duplicates?.duplicate_count ?? 0}` },
        ]}
      />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
        <div className="hv-card p-5">
          <h2 className="text-[15px] font-semibold text-ink mb-1">Official PCam class distribution</h2>
          <p className="text-[12px] text-muted mb-3">Balanced binary metastatic tissue labels across official splits</p>
          <div className="w-full min-h-[240px]">
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={splitChart} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                <CartesianGrid vertical={false} stroke="#e5e8ea" />
                <XAxis dataKey="split" tick={{ fontSize: 11, fill: "#585f63" }} tickLine={false} />
                <YAxis tick={{ fontSize: 11, fill: "#585f63" }} axisLine={false} tickLine={false} tickFormatter={(v) => `${(v / 1000).toFixed(0)}k`} />
                <Tooltip contentStyle={{ border: "1px solid #e4e9eb", borderRadius: 6, fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar isAnimationActive={false} dataKey="normal" name="Normal (0)" fill="#6b21a8" radius={[3, 3, 0, 0]} />
                <Bar isAnimationActive={false} dataKey="tumor" name="Tumor (1)" fill="#be123c" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="hv-card p-5">
          <h2 className="text-[15px] font-semibold text-ink mb-1">RGB channel intensity distribution</h2>
          <p className="text-[12px] text-muted mb-3">Normalized pixel density across H&amp;E-stained training patches</p>
          <div className="w-full min-h-[240px]">
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={data.rgb_histogram_bins || []} margin={{ top: 8, right: 12, left: 4, bottom: 8 }}>
                <CartesianGrid vertical={false} stroke="#e5e8ea" />
                <XAxis dataKey="bin" tick={{ fontSize: 11, fill: "#585f63" }} tickLine={false} />
                <YAxis width={36} tick={{ fontSize: 11, fill: "#585f63" }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={{ border: "1px solid #e4e9eb", borderRadius: 6, fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line isAnimationActive={false} type="linear" dataKey="r" name="Red" stroke="#be123c" dot={false} strokeWidth={1.8} />
                <Line isAnimationActive={false} type="linear" dataKey="g" name="Green" stroke="#15803d" dot={false} strokeWidth={1.8} />
                <Line isAnimationActive={false} type="linear" dataKey="b" name="Blue" stroke="#4338ca" dot={false} strokeWidth={1.8} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="hv-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-[15px] font-semibold text-ink">Sample official test patches</h2>
            <p className="text-[12px] text-muted">Click any patch to inspect its prediction, calibrated probability, and XAI attribution maps</p>
          </div>
          <div className="flex items-center gap-1 border-b border-line">
            {[["all", "All"], ["tumor", "Tumor (1)"], ["normal", "Normal (0)"]].map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setClsFilter(k)}
                className={`px-3 py-1.5 text-[12px] font-medium border-b-2 -mb-px ${
                  clsFilter === k ? "border-accent text-ink" : "border-transparent text-muted hover:text-ink"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-3">
          {samples.map((s) => (
            <button
              type="button"
              key={s.id}
              onClick={() => onAnalyzeSample(s.id)}
              className="group border border-line rounded-md p-2 text-left hover:border-accent transition-colors bg-white"
            >
              <img src={s.url} alt={s.id} className="w-full aspect-square object-cover rounded-sm" />
              <div className="mt-1.5 flex items-center justify-between gap-1">
                <span className="text-[11px] font-medium text-ink">{s.class_name}</span>
                <span className="text-[11px] text-accent opacity-80 group-hover:opacity-100">Analyze</span>
              </div>
              <div className="font-mono text-[11px] text-muted truncate" title={s.wsi}>{s.wsi}</div>
            </button>
          ))}
        </div>
      </div>

      <div className="hv-notice">
        <strong>Metadata &amp; leakage transparency:</strong> {act.split_note}
      </div>
    </div>
  );
}
