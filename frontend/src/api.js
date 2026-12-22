const API_BASE = "/api";

function authHeaders(extra = {}) {
  const token = localStorage.getItem("hv_token");
  return token ? { Authorization: `Bearer ${token}`, ...extra } : { ...extra };
}

async function handleJson(res) {
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch {
      // ignore non-JSON body
    }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  health: () => fetch(`${API_BASE}/health`).then(handleJson),
  dashboard: () => fetch(`${API_BASE}/dashboard/overview`, { headers: authHeaders() }).then(handleJson),
  models: () => fetch(`${API_BASE}/models`).then(handleJson),
  modelLab: () => fetch(`${API_BASE}/models/laboratory`).then(handleJson),
  datasetOverview: () => fetch(`${API_BASE}/dataset/overview`).then(handleJson),
  predictions: (params = {}) => {
    const q = new URLSearchParams();
    if (params.limit) q.set("limit", String(params.limit));
    if (params.predicted_class) q.set("predicted_class", params.predicted_class);
    if (params.uncertain_only) q.set("uncertain_only", "true");
    if (params.batch_id) q.set("batch_id", params.batch_id);
    return fetch(`${API_BASE}/predictions?${q.toString()}`, { headers: authHeaders() }).then(handleJson);
  },
  predictionDetail: (id) => fetch(`${API_BASE}/predictions/${id}`, { headers: authHeaders() }).then(handleJson),
  analyzeFile: (file, modelId, fullXai = true) => {
    const fd = new FormData();
    fd.append("file", file);
    if (modelId) fd.append("model_id", modelId);
    fd.append("full_xai", String(fullXai));
    return fetch(`${API_BASE}/analyze`, { method: "POST", body: fd, headers: authHeaders() }).then(handleJson);
  },
  analyzeSample: (sampleId, modelId, fullXai = true) => {
    const fd = new FormData();
    if (modelId) fd.append("model_id", modelId);
    fd.append("full_xai", String(fullXai));
    return fetch(`${API_BASE}/analyze/sample/${encodeURIComponent(sampleId)}`, {
      method: "POST",
      body: fd,
      headers: authHeaders(),
    }).then(handleJson);
  },
  regenerateXai: (id) =>
    fetch(`${API_BASE}/predictions/${encodeURIComponent(id)}/explain`, {
      method: "POST",
      headers: authHeaders(),
    }).then(handleJson),
  batchAnalyze: (files, modelId, generateXai = false) => {
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    if (modelId) fd.append("model_id", modelId);
    fd.append("generate_xai", String(generateXai));
    return fetch(`${API_BASE}/batch-analyze`, { method: "POST", body: fd, headers: authHeaders() }).then(handleJson);
  },
  reportsList: () => fetch(`${API_BASE}/reports/list`, { headers: authHeaders() }).then(handleJson),
  login: (email, password) =>
    fetch(`${API_BASE}/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    }).then(handleJson),
  register: (name, email, password, role = "researcher") =>
    fetch(`${API_BASE}/auth/register`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, email, password, role }),
    }).then(handleJson),
  me: () => fetch(`${API_BASE}/auth/me`, { headers: authHeaders() }).then(handleJson),
};
