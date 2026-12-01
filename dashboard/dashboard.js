"use strict";

const data = window.liwaDashboard;
const element = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("en", { maximumFractionDigits: 1 });
const formatNumber = (value) => number.format(value);
const models = { rf: "Random Forest", unet: "U‑Net" };
const labels = {
  1: ["Low", "#30d7a1"], 2: ["Moderate", "#ffc348"], 3: ["High", "#fe5b60"],
  4: ["No mapped label", "#cad4cd"], 5: ["Overlapping labels", "#ac74e6"],
  6: ["No usable imagery", "#5eadfb"],
};

function fillStatistics() {
  element("stat-pixels").textContent = formatNumber(data.coverage.agricultural_pixels);
  element("stat-coverage").textContent = `${formatNumber(data.coverage.label_coverage_pct_of_agricultural_pixels)}%`;
  element("stat-scenes").textContent = data.source_scenes ?? "—";
  element("stat-holdout").textContent = formatNumber(data.holdout_pixels);
  element("resolution").textContent = `Each square is ${formatNumber(data.resolution)} m wide`;
  element("source-ead").href = data.soil_source;
}

function setLayer(layer) {
  const isCoverage = layer === "coverage";
  const displayName = isCoverage ? "EAD soil map" : models[layer];
  const month = new Intl.DateTimeFormat("en", { month: "long", year: "numeric", timeZone: "UTC" })
    .format(new Date(data.start));
  for (const button of document.querySelectorAll("[data-layer]")) {
    button.setAttribute("aria-pressed", String(button.dataset.layer === layer));
  }
  const overlay = element("overlay");
  overlay.src = `generated/${layer}.png`;
  overlay.alt = `${displayName} over the Liwa agricultural mask`;
  const modelPeriod = data.training ? `Trained on ${data.training.first_year}–${data.training.last_year} composites`
    : `January–March ${data.start.slice(0, 4)} model run`;
  element("map-period").textContent = isCoverage ? `${month} Sentinel‑2 composite` : modelPeriod;
  element("map-note").textContent = isCoverage ? "Historical soil survey over satellite imagery" : `Predicted soil risk over the ${month} basemap`;
  element("legend-title").textContent = isCoverage ? "Historical soil levels" : `${displayName} predictions`;
  element("legend-caption").textContent = isCoverage ? "Counts of map squares in each EAD category." : "Counts of map squares in each predicted risk level.";

  const legend = element("legend");
  legend.replaceChildren();
  for (const [code, count] of Object.entries(data.layers[layer])) {
    if (!count && Number(code) > 3) continue;
    if (!isCoverage && Number(code) === 2 && !count) continue;
    const [name, color] = labels[code];
    const row = document.createElement("li");
    const key = document.createElement("div");
    key.className = "legend-key";
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = color;
    swatch.setAttribute("aria-hidden", "true");
    key.append(swatch, document.createTextNode(name));
    const support = isCoverage && data.support[name.toLowerCase()];
    if (support) {
      const detail = document.createElement("small");
      detail.textContent = `${support.polygons} EAD map area${support.polygons === 1 ? "" : "s"}`;
      key.append(detail);
    }
    const value = document.createElement("span");
    value.className = "legend-value";
    value.textContent = formatNumber(count);
    row.append(key, value);
    legend.append(row);
  }
}

function fillComparison() {
  element("test-note").textContent = `Both models were tested on ${data.holdout_pixels} map squares from ${data.holdout_polygons} EAD areas set aside during training.`;
  for (const [key, model] of Object.entries(data.comparison)) {
    const card = document.createElement("article");
    const name = document.createElement("h3");
    name.textContent = models[key];
    const metrics = model.metrics;
    const correct = metrics.confusion_matrix.reduce((total, values, i) => total + values[i], 0);
    const results = [`Matched ${correct} of ${data.holdout_pixels} EAD labels (${formatNumber(metrics.accuracy * 100)}%).`];
    const high = metrics.confusion_matrix_order.indexOf("high");
    if (high >= 0) {
      const highRow = metrics.confusion_matrix[high];
      const total = highRow.reduce((sum, count) => sum + count, 0);
      results.push(`Found ${highRow[high]} of ${total} squares labeled high by EAD.`);
    }
    results.push(`Macro F1 ${metrics.macro_f1.toFixed(3)} · Macro IoU ${metrics.macro_iou.toFixed(3)}`);
    if (key === data.selected) results.push("Selected for the exported soil risk map.");
    const list = document.createElement("ul");
    list.className = "plain-list";
    for (const text of results) {
      const item = document.createElement("li");
      item.textContent = text;
      list.append(item);
    }
    card.append(name, list);
    element("model-results").append(card);
  }
}

function fillVerification() {
  if (!data.verification) return;
  const { plots, source_records, well_readings } = data.verification;
  element("verification-summary").textContent = `${plots} plots had both high modeled soil risk and a high salt band on the historical EAD groundwater map.`;
  element("verification-status").textContent = `The screen has ${source_records} irrigation source records and ${well_readings} linked well TDS readings for those plots. Soil lab results are collected in the worksheet.`;
  element("verification").hidden = false;
  element("verification-link").hidden = false;
}

function fillDiagnostics() {
  if (!data.training) return;
  const { locations, observations, seasons, scenes, last_year: evaluationYear } = data.training;
  const imagery = scenes ? `${seasons} composites from ${scenes} source scenes` : `${seasons} composites`;
  element("training-summary").textContent = `Training used ${formatNumber(observations)} observations at ${formatNumber(locations)} locations across ${imagery}. Each run used the same test locations in ${evaluationYear}.`;
  element("diagnostics").hidden = false;
  element("diagnostics-link").hidden = false;
}

function setupMap() {
  const viewport = element("viewport");
  const plane = element("plane");
  const zoomIn = element("zoom-in");
  const zoomOut = element("zoom-out");
  let zoom = 1;
  let x = 0;
  let y = 0;
  let drag;

  function draw() {
    const fittedWidth = Math.min(viewport.clientWidth, viewport.clientHeight * data.map.aspect);
    const scaleWidth = fittedWidth * zoom;
    const scaleHeight = scaleWidth / data.map.aspect;
    const maxX = Math.max(0, (scaleWidth - viewport.clientWidth) / 2);
    const maxY = Math.max(0, (scaleHeight - viewport.clientHeight) / 2);
    x = Math.max(-maxX, Math.min(maxX, x));
    y = Math.max(-maxY, Math.min(maxY, y));
    plane.style.width = `${fittedWidth}px`;
    plane.style.aspectRatio = data.map.aspect;
    plane.style.transform = `translate(calc(-50% + ${x}px), calc(-50% + ${y}px)) scale(${zoom})`;
    viewport.classList.toggle("zoomed", zoom > 1);
    zoomOut.disabled = zoom === 1;
    zoomIn.disabled = zoom === 6;
    const kmPerPixel = data.map.width_km / scaleWidth;
    const distance = [20, 10, 5, 2, 1, 0.5].find((km) => km / kmPerPixel <= 85) ?? 0.5;
    element("scale-label").textContent = distance < 1 ? `${distance * 1000} m` : `${distance} km`;
    element("scale-bar").style.width = `${distance / kmPerPixel}px`;
  }

  function changeZoom(next) {
    next = Math.max(1, Math.min(6, next));
    x *= next / zoom;
    y *= next / zoom;
    zoom = next;
    draw();
  }

  zoomIn.addEventListener("click", () => changeZoom(zoom * 1.5));
  zoomOut.addEventListener("click", () => changeZoom(zoom / 1.5));
  element("reset").addEventListener("click", () => { x = 0; y = 0; changeZoom(1); });
  viewport.addEventListener("keydown", (event) => {
    if (event.target !== viewport) return;
    const offsets = { ArrowLeft: [48, 0], ArrowRight: [-48, 0], ArrowUp: [0, 48], ArrowDown: [0, -48] };
    if (offsets[event.key] && zoom > 1) {
      event.preventDefault();
      x += offsets[event.key][0];
      y += offsets[event.key][1];
      draw();
    }
  });
  viewport.addEventListener("pointerdown", (event) => {
    if (zoom === 1 || !event.isPrimary || event.button !== 0 || event.target.closest("button")) return;
    drag = { id: event.pointerId, left: event.clientX - x, top: event.clientY - y };
    viewport.setPointerCapture(event.pointerId);
    viewport.classList.add("dragging");
  });
  viewport.addEventListener("pointermove", (event) => {
    if (drag?.id !== event.pointerId) return;
    x = event.clientX - drag.left;
    y = event.clientY - drag.top;
    draw();
  });
  viewport.addEventListener("lostpointercapture", () => { drag = undefined; viewport.classList.remove("dragging"); });
  new ResizeObserver(draw).observe(viewport);
  draw();
}

if (data) {
  fillStatistics();
  setLayer("coverage");
  fillComparison();
  fillVerification();
  fillDiagnostics();
  element("unavailable").hidden = true;
  element("dashboard").hidden = false;
  setupMap();
  for (const button of document.querySelectorAll("[data-layer]")) {
    button.addEventListener("click", () => setLayer(button.dataset.layer));
  }
} else {
  element("unavailable").textContent = "Dashboard data is missing. Run python -m sabkhaguard.dashboard from the repository to prepare it.";
}
