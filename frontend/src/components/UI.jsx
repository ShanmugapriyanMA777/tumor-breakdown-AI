import React from "react";

export function BrandMark({ size = 24 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 28 28" fill="none" aria-hidden="true">
      <rect x="2" y="2" width="24" height="24" rx="5" stroke="#6b21a8" strokeWidth="1.8" fill="#ffffff" />
      <rect x="9" y="9" width="10" height="10" rx="1.5" stroke="#6b21a8" strokeWidth="1.5" strokeDasharray="2.5 2" />
      <circle cx="14" cy="14" r="2.8" fill="#be123c" />
    </svg>
  );
}

export function StatusPill({ predictedClass, isUncertain, label }) {
  if (label) {
    const tone =
      label === "pass"
        ? "hv-pill-positive"
        : label === "warning"
        ? "hv-pill-warning"
        : label === "fail"
        ? "hv-pill-negative"
        : "hv-pill-neutral";
    return <span className={`hv-pill ${tone}`}>{label}</span>;
  }
  if (isUncertain) {
    return <span className="hv-pill hv-pill-warning">Review</span>;
  }
  if (predictedClass === "Tumor") {
    return <span className="hv-pill hv-pill-negative">Tumor</span>;
  }
  return <span className="hv-pill hv-pill-positive">Normal</span>;
}

export function KpiStrip({ items }) {
  const cols =
    items.length === 4
      ? "grid-cols-2 lg:grid-cols-4"
      : items.length === 3
      ? "grid-cols-1 md:grid-cols-3"
      : "grid-cols-2 md:grid-cols-5";
  return (
    <div className={`hv-card grid ${cols} overflow-hidden`}>
      {items.map((it, idx) => (
        <div
          key={idx}
          className={`px-5 py-4 flex flex-col justify-between min-w-0 ${
            idx % 2 === 1 ? "border-l border-line" : ""
          } ${idx >= 2 ? "border-t lg:border-t-0 lg:border-l border-line" : ""}`}
        >
          <div className="text-[13px] font-medium text-muted">{it.label}</div>
          <div className="mt-1.5 flex items-baseline gap-1.5">
            <span className="text-[26px] leading-[1.15] font-normal text-ink num tracking-[-0.01em]">
              {it.value}
            </span>
            {it.unit && <span className="text-[13px] text-muted">{it.unit}</span>}
          </div>
          {it.sub && <div className="mt-1 text-[13px] text-muted">{it.sub}</div>}
        </div>
      ))}
    </div>
  );
}

/**
 * Signature domain widget: PCam calibrated probability strip showing the
 * 35%–65% uncertain human-review triage band relative to the model output.
 */
export function ProbabilityTriageStrip({ tumourProb, uncertaintyLow = 0.35, uncertaintyHigh = 0.65 }) {
  const pct = Math.max(0, Math.min(100, (tumourProb || 0) * 100));
  const lo = uncertaintyLow * 100;
  const hi = uncertaintyHigh * 100;
  const markerColor = pct >= hi ? "#be123c" : pct <= lo ? "#6b21a8" : "#9f1239";

  return (
    <div className="w-full">
      <div className="flex justify-between text-[11px] text-muted mb-1">
        <span>0% Normal</span>
        <span>Review band ({lo.toFixed(0)}–{hi.toFixed(0)}%)</span>
        <span>100% Tumor</span>
      </div>
      <div className="relative h-3 rounded-sm bg-raised border border-line overflow-visible">
        <div
          className="absolute top-0 bottom-0"
          style={{
            left: `${lo}%`,
            width: `${hi - lo}%`,
            background: "#ffe4e6",
            borderLeft: "1px dashed #be123c",
            borderRight: "1px dashed #be123c",
          }}
        />
        <div
          className="absolute top-[-3px] bottom-[-3px] w-[3px] rounded-sm"
          style={{ left: `calc(${pct}% - 1.5px)`, background: markerColor }}
          title={`Tumour probability: ${pct.toFixed(1)}%`}
        />
      </div>
      <div className="flex justify-between text-[12px] mt-1.5">
        <span className="text-muted">Calibrated score</span>
        <span className="font-mono font-medium text-ink num">{pct.toFixed(1)}%</span>
      </div>
    </div>
  );
}

export function ErrorBanner({ message, onRetry }) {
  if (!message) return null;
  return (
    <div className="hv-notice flex items-center justify-between gap-4">
      <span>{message}</span>
      {onRetry && (
        <button type="button" onClick={onRetry} className="text-[12px] font-medium underline shrink-0">
          Retry
        </button>
      )}
    </div>
  );
}

export function LoadingRows({ count = 4 }) {
  return (
    <div className="space-y-3 py-2">
      {Array.from({ length: count }).map((_, i) => (
        <div key={i} className="h-9 bg-raised rounded animate-none" />
      ))}
    </div>
  );
}

export function formatShortTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}
