import express from "express";
import morgan from "morgan";
import cors from "cors";
import helmet from "helmet";
import fetch from "node-fetch";
import dotenv from "dotenv";
import { requireFeatures } from "./middleware/validate.js";
import path from "path";
import { fileURLToPath } from "url";

dotenv.config();

const app = express();
const PORT = process.env.PORT || 3000;
const ML_URL = process.env.ML_SERVICE_URL || "http://localhost:8001";
const REQUEST_TIMEOUT_MS = Number(process.env.REQUEST_TIMEOUT_MS || 10000);

// Helpers
async function forward(path, options = {}) {
  const controller = new AbortController();
  const t = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const res = await fetch(`${ML_URL}${path}`, { signal: controller.signal, ...options });
    const text = await res.text(); // capture raw text in case of non-json errors
    if (!res.ok) {
      // try parse as json for FastAPI error detail
      try {
        const j = JSON.parse(text);
        throw new Error(j.detail || j.error || text || `HTTP ${res.status}`);
      } catch {
        throw new Error(text || `HTTP ${res.status}`);
      }
    }
    return JSON.parse(text);
  } finally {
    clearTimeout(t);
  }
}

// Helpers for __dirname with ES modules
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// absolute paths
const DASHBOARD_DIR = path.resolve(__dirname, "../dashboard");
const VENDOR_DIR    = path.join(DASHBOARD_DIR, "vendor");
const ASSETS_DIR    = path.join(DASHBOARD_DIR, "assets");

app.use(helmet({
  contentSecurityPolicy: {
    useDefaults: true,
    directives: {
      "script-src": ["'self'", "'unsafe-eval'"],     // <- allow Plotly
    }
  },
  crossOriginEmbedderPolicy: false
}));
app.use(cors());
app.use(express.json({ limit: "1mb" }));
app.use(morgan("tiny"));

// Health
app.get("/health", (_req, res) => res.json({ ok: true }));

// Meta (proxy to FastAPI /meta)
app.get("/api/meta", async (_req, res) => {
  try {
    const data = await forward("/meta");
    res.json(data);
  } catch (err) {
    res.status(502).json({ error: "Upstream error (meta)", detail: String(err.message || err) });
  }
});

// Predict (proxy to FastAPI /predict)
app.post("/api/predict", requireFeatures, async (req, res) => {
  try {
    const data = await forward("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req.body)
    });
    res.json(data);
  } catch (err) {
    res.status(502).json({ error: "Upstream error (predict)", detail: String(err.message || err) });
  }
});

// Explain (proxy to FastAPI /explain?top_k=10)
app.post("/api/explain", requireFeatures, async (req, res) => {
  const topK = Number(req.query.top_k || 10);
  const qs = `?top_k=${isFinite(topK) ? topK : 10}`;
  try {
    const data = await forward(`/explain${qs}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req.body)
    });
    res.json(data);
  } catch (err) {
    res.status(502).json({ error: "Upstream error (explain)", detail: String(err.message || err) });
  }
});

// 1) Serve vendor & assets explicitly (no fallthrough)
app.use("/vendor", express.static(VENDOR_DIR,    { fallthrough: false }));
app.use("/assets", express.static(ASSETS_DIR,    { fallthrough: false }));

// 2) Serve the dashboard root
app.use("/",       express.static(DASHBOARD_DIR, { fallthrough: true }));

// 3) Catch-all for SPA routes — keep this LAST
app.get("*", (req, res) => {
  res.sendFile(path.join(DASHBOARD_DIR, "index.html"));
});

app.listen(PORT, () => {
  console.log(`Express running on http://localhost:${PORT}`);
  console.log(`Proxying to ML service at ${ML_URL}`);
});
