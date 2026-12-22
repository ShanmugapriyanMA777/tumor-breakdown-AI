import React, { useEffect, useState } from "react";
import {
  Database,
  Eye,
  FileBarChart,
  FlaskConical,
  Layers,
  LayoutDashboard,
  LogOut,
  Menu,
  Microscope,
  User,
  X,
} from "lucide-react";
import { api } from "./api";
import { BrandMark } from "./components/UI";
import AnalyzePage from "./pages/AnalyzePage";
import BatchPage from "./pages/BatchPage";
import DashboardPage from "./pages/DashboardPage";
import DatasetExplorerPage from "./pages/DatasetExplorerPage";
import ExplainabilityPage from "./pages/ExplainabilityPage";
import ModelLabPage from "./pages/ModelLabPage";
import ReportsPage from "./pages/ReportsPage";

const NAV_ITEMS = [
  { id: "overview", label: "Dashboard", icon: LayoutDashboard },
  { id: "analyze", label: "Tissue analysis", icon: Microscope },
  { id: "xai", label: "Explainable AI", icon: Eye },
  { id: "lab", label: "Model laboratory", icon: FlaskConical },
  { id: "batch", label: "Batch analysis", icon: Layers },
  { id: "reports", label: "Research reports", icon: FileBarChart },
  { id: "dataset", label: "Dataset explorer", icon: Database },
];

export default function App() {
  const [route, setRoute] = useState("overview");
  const [selectedCaseId, setSelectedCaseId] = useState(null);
  const [initialSampleId, setInitialSampleId] = useState(null);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [health, setHealth] = useState(null);
  const [user, setUser] = useState(null);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authMode, setAuthMode] = useState("login");
  const [authForm, setAuthForm] = useState({ name: "", email: "", password: "" });
  const [authError, setAuthError] = useState("");

  useEffect(() => {
    api.health().then(setHealth).catch(() => {});
    if (localStorage.getItem("hv_token")) {
      api.me().then(setUser).catch(() => localStorage.removeItem("hv_token"));
    }
  }, []);

  const navigate = (id) => {
    setRoute(id);
    setMobileNavOpen(false);
    window.scrollTo({ top: 0, behavior: "instant" });
  };

  const handleOpenXai = (caseId) => {
    setSelectedCaseId(caseId);
    navigate("xai");
  };

  const handleAnalyzeSample = (sampleId) => {
    setInitialSampleId(sampleId);
    navigate("analyze");
  };

  const handleAuthSubmit = async (e) => {
    e.preventDefault();
    setAuthError("");
    try {
      const res =
        authMode === "login"
          ? await api.login(authForm.email, authForm.password)
          : await api.register(authForm.name, authForm.email, authForm.password);
      localStorage.setItem("hv_token", res.access_token);
      setUser(res.user);
      setAuthModalOpen(false);
      setAuthForm({ name: "", email: "", password: "" });
    } catch (err) {
      setAuthError(err.message || "Authentication failed.");
    }
  };

  const handleLogout = () => {
    localStorage.removeItem("hv_token");
    setUser(null);
  };

  const currentLabel = NAV_ITEMS.find((n) => n.id === route)?.label || "Dashboard";

  return (
    <div className="min-h-screen bg-frame flex flex-col lg:flex-row">
      {/* Desktop L-frame sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:sticky lg:top-0 lg:h-screen w-[228px] shrink-0 bg-frame px-3 pt-4 pb-4 justify-between">
        <div>
          <div className="flex items-center gap-2.5 px-2.5 pb-5">
            <BrandMark size={24} />
            <div className="min-w-0">
              <div className="text-[14px] font-semibold text-ink leading-tight">HistoVision AI</div>
              <div className="text-[11px] text-muted leading-tight">PCam research lab</div>
            </div>
          </div>

          <div className="text-[12px] text-muted px-2.5 pb-2">Workspace</div>
          <nav className="space-y-0.5" aria-label="Main navigation">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
              const active = route === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => navigate(id)}
                  className={`w-full flex items-center gap-2.5 h-[34px] px-2.5 rounded-md text-[13.5px] transition-colors ${
                    active
                      ? "bg-active text-accentDark font-semibold border border-[#d8c4e8]"
                      : "text-muted hover:text-ink hover:bg-[#f0e8f5] border border-transparent"
                  }`}
                >
                  <Icon className={`w-4 h-4 shrink-0 ${active ? "text-crimson" : "text-muted"}`} strokeWidth={1.7} />
                  <span className="truncate">{label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="pt-4 border-t border-line space-y-2 px-1.5">
          {health && (
            <div className="text-[11px] text-muted px-1">
              Runtime: <span className="font-mono text-ink">{health.device}</span> · {health.available_models} models
            </div>
          )}
          {user ? (
            <div className="flex items-center justify-between gap-2 px-1 py-1">
              <div className="min-w-0">
                <div className="text-[12px] font-medium text-ink truncate">{user.name}</div>
                <div className="text-[11px] text-muted capitalize">{user.role}</div>
              </div>
              <button type="button" onClick={handleLogout} title="Sign out" className="text-muted hover:text-ink">
                <LogOut className="w-3.5 h-3.5" />
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => {
                setAuthError("");
                setAuthModalOpen(true);
              }}
              className="w-full hv-btn-secondary justify-center"
            >
              <User className="w-3.5 h-3.5" />
              Sign in
            </button>
          )}
        </div>
      </aside>

      {/* Mobile / tablet header bar */}
      <header className="lg:hidden h-12 bg-frame px-4 flex items-center justify-between border-b border-line shrink-0">
        <div className="flex items-center gap-2">
          <BrandMark size={22} />
          <span className="text-[14px] font-semibold text-ink">HistoVision AI</span>
          <span className="text-[12px] text-muted">/ {currentLabel}</span>
        </div>
        <button
          type="button"
          aria-label="Toggle navigation"
          onClick={() => setMobileNavOpen(true)}
          className="h-9 w-9 inline-flex items-center justify-center rounded-md border border-control bg-white text-ink"
        >
          <Menu className="w-4 h-4" />
        </button>
      </header>

      {/* Mobile full-screen nav drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 bg-frame p-4 flex flex-col lg:hidden">
          <div className="flex items-center justify-between pb-4 border-b border-line">
            <div className="flex items-center gap-2">
              <BrandMark size={22} />
              <span className="text-[15px] font-semibold text-ink">HistoVision AI</span>
            </div>
            <button
              type="button"
              aria-label="Close navigation"
              onClick={() => setMobileNavOpen(false)}
              className="h-9 w-9 inline-flex items-center justify-center rounded-md border border-control bg-white"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          <nav className="mt-4 space-y-1">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => navigate(id)}
                className={`w-full flex items-center gap-3 h-11 px-3 rounded-md text-[15px] ${
                  route === id ? "bg-active text-ink font-medium" : "text-muted"
                }`}
              >
                <Icon className="w-4 h-4" />
                {label}
              </button>
            ))}
          </nav>
        </div>
      )}

      {/* Main white sheet inset inside the tinted L-frame */}
      <div className="flex-1 min-w-0 flex flex-col lg:pr-2 lg:pb-2 lg:pt-2">
        <div className="hidden lg:flex h-[40px] items-center justify-between px-4 text-[12px] text-muted">
          <div>
            Lymph node metastasis research workbench · <span className="text-ink font-medium">{currentLabel}</span>
          </div>
          <div className="text-[12px] text-muted">
            Research decision-support prototype · Not for autonomous diagnosis
          </div>
        </div>

        <main className="hv-sheet flex-1 p-5 sm:p-6 lg:p-7 min-w-0">
          {route === "overview" && <DashboardPage onNavigate={navigate} onSelectCase={setSelectedCaseId} />}
          {route === "analyze" && (
            <AnalyzePage
              initialSampleId={initialSampleId}
              onClearSample={() => setInitialSampleId(null)}
              onOpenXai={handleOpenXai}
            />
          )}
          {route === "xai" && <ExplainabilityPage selectedCaseId={selectedCaseId} onSelectCase={setSelectedCaseId} />}
          {route === "lab" && <ModelLabPage />}
          {route === "batch" && <BatchPage onOpenXai={handleOpenXai} />}
          {route === "reports" && <ReportsPage />}
          {route === "dataset" && <DatasetExplorerPage onAnalyzeSample={handleAnalyzeSample} />}
        </main>
      </div>

      {/* Auth Modal */}
      {authModalOpen && (
        <div className="fixed inset-0 z-50 bg-black/30 flex items-center justify-center p-4">
          <div className="hv-card w-full max-w-sm p-6 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-[16px] font-semibold text-ink">
                {authMode === "login" ? "Sign in to workspace" : "Create research account"}
              </h2>
              <button type="button" onClick={() => setAuthModalOpen(false)} className="text-muted hover:text-ink">
                <X className="w-4 h-4" />
              </button>
            </div>
            <form onSubmit={handleAuthSubmit} className="space-y-3">
              {authMode === "register" && (
                <div>
                  <label className="block text-[12px] font-medium text-ink mb-1">Full name</label>
                  <input
                    className="hv-input w-full"
                    required
                    value={authForm.name}
                    onChange={(e) => setAuthForm({ ...authForm, name: e.target.value })}
                  />
                </div>
              )}
              <div>
                <label className="block text-[12px] font-medium text-ink mb-1">Email</label>
                <input
                  type="email"
                  className="hv-input w-full"
                  required
                  value={authForm.email}
                  onChange={(e) => setAuthForm({ ...authForm, email: e.target.value })}
                />
              </div>
              <div>
                <label className="block text-[12px] font-medium text-ink mb-1">Password</label>
                <input
                  type="password"
                  className="hv-input w-full"
                  required
                  minLength={8}
                  value={authForm.password}
                  onChange={(e) => setAuthForm({ ...authForm, password: e.target.value })}
                />
              </div>
              {authError && <div className="text-[12px] text-[#831c1e]">{authError}</div>}
              <button type="submit" className="hv-btn-primary w-full justify-center">
                {authMode === "login" ? "Sign in" : "Create account"}
              </button>
            </form>
            <div className="text-[12px] text-muted text-center">
              {authMode === "login" ? (
                <>
                  Need an account?{" "}
                  <button type="button" onClick={() => setAuthMode("register")} className="text-accent hover:underline">
                    Register
                  </button>
                </>
              ) : (
                <>
                  Already registered?{" "}
                  <button type="button" onClick={() => setAuthMode("login")} className="text-accent hover:underline">
                    Sign in
                  </button>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
