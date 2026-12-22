import React, { useEffect, useState } from "react";
import { Download, FileText } from "lucide-react";
import { api } from "../api";
import { ErrorBanner, LoadingRows, StatusPill, formatShortTime } from "../components/UI";

export default function ReportsPage() {
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    setErr("");
    try {
      setData(await api.reportsList());
    } catch (e) {
      setErr(e.message || "Failed to load reports.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-[22px] font-semibold tracking-[-0.015em] text-ink">Research reports</h1>
          <p className="text-[14px] text-muted mt-1">
            Download publication-ready PDF evaluation summaries, per-case pathology analysis reports, and CSV prediction logs.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <a href="/api/predictions/export-csv" className="hv-btn-secondary">
            <Download className="w-3.5 h-3.5" />
            Export all CSV
          </a>
          {data?.benchmark_available && (
            <a href={data.benchmark_pdf_url} target="_blank" rel="noreferrer" className="hv-btn-primary">
              <FileText className="w-3.5 h-3.5" />
              Benchmark PDF report
            </a>
          )}
        </div>
      </div>

      <ErrorBanner message={err} onRetry={load} />

      <div className="hv-card p-5">
        <div className="mb-3">
          <h2 className="text-[15px] font-semibold text-ink">Per-case analysis PDF reports</h2>
          <p className="text-[12px] text-muted">Each PDF embeds the original patch, multi-method attribution overlays, uncertainty metrics, and model benchmark table.</p>
        </div>
        {loading ? (
          <LoadingRows count={4} />
        ) : !data?.cases?.length ? (
          <div className="border border-dashed border-control rounded-md py-8 text-center text-[13px] text-muted">
            No analyzed cases recorded yet. Analyze a tissue patch to generate a case PDF report.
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
                  <th className="num">Created</th>
                  <th className="num">Report</th>
                </tr>
              </thead>
              <tbody>
                {data.cases.map((c) => (
                  <tr key={c.id}>
                    <td>
                      <div className="font-medium text-ink">{c.filename}</div>
                      <div className="font-mono text-[11px] text-muted">{c.id}</div>
                    </td>
                    <td className="text-muted">{c.model_name}</td>
                    <td><StatusPill predictedClass={c.predicted_class} isUncertain={c.review_status?.includes("Human Review")} /></td>
                    <td className="num">{(c.tumour_probability * 100).toFixed(1)}%</td>
                    <td className="num text-[12px] text-muted whitespace-nowrap">{formatShortTime(c.created_at)}</td>
                    <td className="num">
                      <a
                        href={c.pdf_url}
                        target="_blank"
                        rel="noreferrer"
                        className="text-[12px] font-medium text-accent hover:underline inline-flex items-center gap-1"
                      >
                        <Download className="w-3 h-3" /> PDF
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="hv-notice">
        Generated PDF reports include full provenance metadata and explicit non-diagnostic prototype disclaimers.
      </div>
    </div>
  );
}
