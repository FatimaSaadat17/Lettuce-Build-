"use strict";

const data = window.liwaDashboard;
const element = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("en", { maximumFractionDigits: 1 });
const formatNumber = (value) => number.format(value);
const layerNames = { coverage: "EAD soil map", unet: "U‑Net", ndvi: "Satellite greenness" };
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
  const isNdvi = layer === "ndvi";
  const displayName = layerNames[layer];
  const month = new Intl.DateTimeFormat("en", { month: "long", year: "numeric", timeZone: "UTC" })
    .format(new Date(data.start));
  for (const button of document.querySelectorAll("[data-layer]")) {
    button.setAttribute("aria-pressed", String(button.dataset.layer === layer));
  }
  const overlay = element("overlay");
  overlay.src = `generated/${layer}.png`;
  overlay.alt = `${displayName} over likely farmland in Liwa`;
  const modelPeriod = data.training ? `Trained on ${data.training.first_year}–${data.training.last_year} composites`
    : `January–March ${data.start.slice(0, 4)} model run`;
  element("map-period").textContent = isNdvi ? `January–March ${data.ndvi_year}` : isCoverage ? `${month} Sentinel‑2 composite` : modelPeriod;
  const notes = {
    coverage: "Historical soil survey over satellite imagery",
    unet: "Low and high risk predicted by U‑Net",
    ndvi: "Greenness in areas mapped as likely farmland",
  };
  element("map-note").textContent = notes[layer];
  element("legend-title").textContent = isCoverage ? "Historical soil levels" : isNdvi ? "Vegetation greenness" : "U‑Net risk levels";
  element("legend-caption").textContent = isNdvi ? "Lower to higher greenness on the NDVI scale." : "Counts of map squares in each category.";

  const legend = element("legend");
  legend.replaceChildren();
  if (isNdvi) {
    const ramp = document.createElement("li");
    ramp.className = "ndvi-legend";
    for (const value of ["−1", "+1"]) {
      const endpoint = document.createElement("span");
      endpoint.textContent = value;
      ramp.append(endpoint);
    }
    legend.append(ramp);
    return;
  }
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

function fillImagery() {
  const years = data.imagery_years ?? [data.start.slice(0, 4)];
  const range = years.length > 1 ? `${years[0]}–${years.at(-1)}` : years[0];
  const source = data.imagery_source ?? "Earth Search";
  element("imagery-summary").textContent = `Sentinel‑2 imagery for January to March, ${range}, came through ${source}.`;
  if (data.ndvi_year) document.querySelector('[data-layer="ndvi"]').hidden = false;
  if (data.climate) {
    const { first_year, last_year, min_temperature, max_temperature, min_humidity, max_humidity } = data.climate;
    const item = element("climate-summary");
    item.textContent = `At three Liwa locations, January–March ERA5‑Land monthly averages for ${first_year}–${last_year} ranged from ${formatNumber(min_temperature)}–${formatNumber(max_temperature)} °C and ${formatNumber(min_humidity)}–${formatNumber(max_humidity)}% relative humidity.`;
    item.hidden = false;
  }
}

function fillVerification() {
  if (!data.verification) return;
  const { plots, source_records, well_readings } = data.verification;
  element("verification-summary").textContent = `${plots} plots had both high modeled soil risk and a high salt band on the historical EAD groundwater map.`;
  const realCompleted = data.blending?.field_records_complete ?? 0;
  element("verification-status").textContent = `Real-data status: ${realCompleted} of ${plots} plots have all three field checks. The screen currently has ${source_records} confirmed irrigation sources and ${wellReadingsText(well_readings)}.`;
  if (data.mock) {
    const mock = element("verification-mock-status");
    mock.textContent = `Mock prototype status: ${data.mock.field_records_complete} of ${plots} plots have synthetic irrigation, well and soil records.`;
    mock.hidden = false;
  }
  element("verification").hidden = false;
  element("verification-link").hidden = false;
}

function wellReadingsText(count) {
  return `${count} linked well reading${count === 1 ? "" : "s"}`;
}

function fillBlending() {
  if (!data.blending && !data.mock) return;
  const real = data.blending ?? { plots: data.mock.plots, estimates: 0 };
  element("blending-summary").textContent = `Real-data status: freshwater estimates are available for ${real.estimates} of ${real.plots} plots.`;
  if (data.mock) {
    const status = element("blending-mock-status");
    status.textContent = `Mock prototype status: freshwater estimates are available for ${data.mock.estimates} of ${data.mock.plots} plots.`;
    status.hidden = false;
    const inputs = element("blending-mock-inputs");
    inputs.textContent = `Mock assumptions: supplying-well ECw ranges from ${formatNumber(data.mock.groundwater_ecw_min_ds_m)} to ${formatNumber(data.mock.groundwater_ecw_max_ds_m)} dS/m, target ECw is ${formatNumber(data.mock.target_ecw_min_ds_m)} dS/m, Ma Hawa ECw is ${formatNumber(data.mock.awg_ecw_min_ds_m)} dS/m, and daily demand ranges from ${formatNumber(data.mock.irrigation_l_per_day_min)} to ${formatNumber(data.mock.irrigation_l_per_day_max)} litres.`;
    inputs.hidden = false;
    const range = element("blending-mock-range");
    range.textContent = `Across the mock estimates, the freshwater share ranges from ${formatNumber(data.mock.freshwater_share_min_pct)}% to ${formatNumber(data.mock.freshwater_share_max_pct)}%. The combined mock requirement is ${formatNumber(data.mock.freshwater_l_per_day_total)} litres per day.`;
    range.hidden = false;
  }
  element("blending").hidden = false;
  element("blending-link").hidden = false;
}

function fillPrototypeNotice() {
  if (!data.mock) return;
  element("prototype-notice").hidden = false;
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
  fillImagery();
  fillPrototypeNotice();
  fillVerification();
  fillBlending();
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
