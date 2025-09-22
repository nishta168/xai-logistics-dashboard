// assets/js/app.js
const API_BASE = window.API_BASE || ""; // same origin: proxy via Express

const el = (id) => document.getElementById(id);
const fmt = (n) => (typeof n === "number" ? n.toFixed(2) : n);

let globalImportanceCache = null;
let lastExplainPayload = null;
let surveyModal;
let currentSurvey = null;


document.addEventListener("DOMContentLoaded", async () => {
  surveyModal = new bootstrap.Modal(el("surveyModal"));
  // cleanup survey on modal close so we can re-open cleanly
  el("surveyModal").addEventListener("hidden.bs.modal", () => {
    try { if (currentSurvey?.dispose) currentSurvey.dispose(); } catch {}
    try { if (window.Survey?.SurveyNG?.unmount) window.Survey.SurveyNG.unmount(el("surveyContainer")); } catch {}
    el("surveyContainer").innerHTML = "";
    currentSurvey = null;
  });
  bindForm();
  bindTrafficRange();
  await loadMeta();
  // ensure no cached global chart on initial load
  try { if (window.Plotly?.purge) window.Plotly.purge("globalChart"); } catch {}
  // Optional: auto-run once with default values
  // el("predictForm").dispatchEvent(new Event("submit"));
  el("btnFeedback").addEventListener("click", () => {
      console.log("Feedback button clicked");

    showSurvey();
  });
});

function bindTrafficRange() {
  const range = el("traffic_index");
  const out = el("traffic_index_val");
  const update = () => (out.textContent = Number(range.value).toFixed(2));
  range.addEventListener("input", update);
  update();
}



function bindForm() {
  el("predictForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = currentPayload();
    lastExplainPayload = payload;

    toggleSpinner(true);
    try {
      const pred = await postJSON("/api/predict", payload);
      el("predictionValue").textContent = fmt(pred.prediction);
      el("predictionUnit").textContent = pred.unit || "minutes";

      const expl = await postJSON(`/api/explain?top_k=10`, payload);
      drawLocal(expl.local_explanation || []);
      if (expl.global_importance) {
        globalImportanceCache = expl.global_importance;
        drawGlobal(globalImportanceCache);
      }
      addHistoryRow(payload.features, pred.prediction);

      document.getElementById("btnFeedback").classList.remove("d-none");

    } catch (err) {
      console.error(err);
      alert("Prediction failed:\n" + (err.message || err));
    } finally {
      toggleSpinner(false);
    }
  });
}

function currentPayload() {
  return {
    features: {
      distance_km: Number(el("distance_km").value),
      traffic_index: Number(el("traffic_index").value),
      weather_severity: Number(el("weather_severity").value),
      pickup_hour: Number(el("pickup_hour").value),
      weekday: Number(el("weekday").value),
      is_holiday: el("is_holiday").checked ? 1 : 0,
    },
  };
}

async function loadMeta() {
  try {
    const meta = await getJSON("/api/meta");
    el("modelMeta").textContent = `Model: ${meta.model} · ${meta.transformed_feature_names?.length || "?"} features`;
    // Do not render global importance from meta on initial load
    globalImportanceCache = null;
  } catch (e) {
    el("modelMeta").textContent = "model meta unavailable";
  }
}

async function getJSON(path) {
  const res = await fetch(API_BASE + path);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}
async function postJSON(path, body) {
  const res = await fetch(API_BASE + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function toggleSpinner(on) {
  el("spinner").classList.toggle("d-none", !on);
}

function drawLocal(items) {
  // items: [{feature, shap}]
  const features = items.map((d) => d.feature);
  const values = items.map((d) => d.shap);

  // soft blue for positive, soft red for negative
  const colors = values.map((v) => (v >= 0 ? "#60a5fa" : "#f87171"));
  const trace = {
    x: values,
    y: features,
    orientation: "h",
    type: "bar",
    marker: {
      color: colors,
      opacity: 0.9,
      line: { color: "rgba(2,6,23,0.06)", width: 1.5 }
    },
    hovertemplate: "%{y}<br>SHAP: %{x:.2f} min<extra></extra>",
  };


  const layout = {
    margin: { l: 160, r: 24, t: 10, b: 40 },
    xaxis: { title: "SHAP contribution (minutes)", zeroline: false, gridcolor: "rgba(2,6,23,0.06)" },
    yaxis: { automargin: true },
    height: 360,
    bargap: 0.25,
    plot_bgcolor: "rgba(255,255,255,0)",
    paper_bgcolor: "rgba(255,255,255,0)",
  };
  Plotly.newPlot("localChart", [trace], layout, { displayModeBar: false, responsive: true });
}

function drawGlobal(items) {
  // items: [{feature, mean_abs_shap}]
  const top = items.slice(0, 12);
  const features = top.map((d) => d.feature);
  const values = top.map((d) => d.mean_abs_shap);

  const trace = {
    x: features,
    y: values,
    type: "bar",
    marker: {
      color: "#34d399",
      opacity: 0.9,
      line: { color: "rgba(2,6,23,0.06)", width: 1.5 }
    },
    hovertemplate: "%{x}<br>Mean |SHAP|: %{y:.2f}<extra></extra>",
  };

 
  const layout = {
    margin: { l: 40, r: 24, t: 10, b: 100 },
    xaxis: { tickangle: -45, gridcolor: "rgba(2,6,23,0.06)" },
    yaxis: { title: "Mean |SHAP|", zeroline: false, gridcolor: "rgba(2,6,23,0.06)" },
    height: 360,
    bargap: 0.3,
    plot_bgcolor: "rgba(255,255,255,0)",
    paper_bgcolor: "rgba(255,255,255,0)",
  };
  Plotly.newPlot("globalChart", [trace], layout, { displayModeBar: false, responsive: true });
}

function addHistoryRow(features, pred) {
  const tb = el("historyTable").querySelector("tbody");
  const tr = document.createElement("tr");
  const now = new Date().toLocaleTimeString();
  tr.innerHTML = `
    <td class="text-nowrap">${now}</td>
    <td>${fmt(pred)}</td>
    <td>${fmt(features.distance_km)}</td>
    <td>${fmt(features.traffic_index)}</td>
    <td>${fmt(features.weather_severity)}</td>
  `;
  tr.style.cursor = "pointer";
  tr.addEventListener("click", async () => {
    try {
      toggleSpinner(true);
      const expl = await postJSON(`/api/explain?top_k=10`, { features });
      drawLocal(expl.local_explanation || []);
    } catch (e) {
      console.error(e);
    } finally {
      toggleSpinner(false);
    }
  });
  tb.prepend(tr);
}

/* -------- SurveyJS (simple post-run feedback) ---------- */
function showSurvey() {
  const surveyJSON = {
    title: "How useful was this explanation?",
    pages: [{
      elements: [
        { type: "rating", name: "trust",  title: "I trust this prediction",  rateMax: 5, minRateDescription: "Don't trust", maxRateDescription: "Trust it" },
        { type: "rating", name: "clarity", title: "The explanation was clear", rateMax: 5, minRateDescription: "Unclear", maxRateDescription: "Very clear" },
        { type: "comment", name: "comment", title: "Any feedback?", placeholder: "Share what worked well or what could be improved" }
      ]
    }]
  };

  const container = document.getElementById("surveyContainer");

  // dispose previous instance if any (even if modal wasn't closed)
  try { if (currentSurvey?.dispose) currentSurvey.dispose(); } catch {}
  try { if (window.Survey?.SurveyNG?.unmount) window.Survey.SurveyNG.unmount(container); } catch {}
  container.innerHTML = "";

  // clear any stuck bootstrap backdrops/state
  try { document.querySelectorAll('.modal-backdrop').forEach(b => b.remove()); document.body.classList.remove('modal-open'); document.body.style.removeProperty('padding-right'); } catch {}

  // theme is optional if defaultV2 CSS is loaded
  if (window.Survey?.StylesManager?.applyTheme) {
    window.Survey.StylesManager.applyTheme("defaultV2");
  }

  // create model now, render after modal is visible
  currentSurvey = new window.Survey.Model(surveyJSON);
  currentSurvey.onComplete.add(sender => {
    console.log("Survey result", sender.data);
    // TODO: POST to /api/feedback
  });

  // on shown, render once
  const onShown = () => {
    let rendered = false;
    if (window.Survey?.SurveyNG?.render) {
      window.Survey.SurveyNG.render(container, { model: currentSurvey });
      rendered = true;
    } else if (typeof currentSurvey.render === "function") {
      currentSurvey.render(container);
      rendered = true;
    }
    if (!rendered) {
      console.error("Survey UI runtime not found. Ensure /vendor/survey-js-ui.min.js loads BEFORE app.js");
      // do not keep modal open if nothing rendered
      try { surveyModal.hide(); } catch {}
    }
    el("surveyModal").removeEventListener("shown.bs.modal", onShown);
  };
  el("surveyModal").addEventListener("shown.bs.modal", onShown);

  // recreate modal instance to avoid stale state and show
  try { surveyModal.hide(); } catch {}
  try { surveyModal = new bootstrap.Modal(el("surveyModal")); } catch {}
  surveyModal.show();
}
