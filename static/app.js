const stateSelect = document.getElementById("state-select");
const dateInput = document.getElementById("date-input");
const prevRainInput = document.getElementById("prev-rain");
const roll3Input = document.getElementById("roll3-rain");
const roll7Input = document.getElementById("roll7-rain");

const prevRainVal = document.getElementById("prev-rain-val");
const roll3Val = document.getElementById("roll3-rain-val");
const roll7Val = document.getElementById("roll7-rain-val");

const map = L.map("map", { scrollWheelZoom: false }).setView([23.5, 84.5], 5);
const basemap = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}", {
  attribution: 'Powered by <a href="https://www.esri.com/">Esri</a> | Sources: Esri, HERE, Garmin, USGS, Intermap, INCREMENT P, NRCan, Esri Japan, METI, Esri China (Hong Kong), Esri Korea, Esri (Thailand), NGCC, &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>, GIS User Community',
  maxZoom: 18,
}).addTo(map);
basemap.on("tileerror", () => {
  document.getElementById("map-status").textContent = "Map tiles unavailable. Check your internet connection.";
});
basemap.on("tileload", () => {
  document.getElementById("map-status").textContent = "Map data © Esri and contributors";
});

let markers = {};

function bindSlider(slider, labelEl) {
  slider.addEventListener("input", () => {
    labelEl.textContent = parseFloat(slider.value).toFixed(1);
  });
}

bindSlider(prevRainInput, prevRainVal);
bindSlider(roll3Input, roll3Val);
bindSlider(roll7Input, roll7Val);

async function loadStates() {
  const res = await fetch("/api/states");
  const data = await res.json();

  data.states.forEach((st) => {
    const opt = document.createElement("option");
    opt.value = st.state_name;
    opt.textContent = `${st.state_name} (${st.capital})`;
    if (st.state_name === "Assam") opt.selected = true;
    stateSelect.appendChild(opt);

    const marker = L.circleMarker([st.lat, st.lon], {
      radius: st.state_name === "Assam" ? 11 : 7,
      fillColor: st.state_name === "Assam" ? "#c75b3b" : "#777a73",
      color: "#fffefa",
      weight: 1.5,
      fillOpacity: 0.85,
    }).addTo(map);

    marker.bindTooltip(`${st.state_name} — Normal: ${st.annual_normal_mm} mm/yr`);
    marker.on("click", () => {
      stateSelect.value = st.state_name;
      runPrediction();
    });

    markers[st.state_name] = marker;
  });
}

async function runPrediction() {
  const payload = {
    state_name: stateSelect.value,
    target_date: dateInput.value,
    prev_day_rain_mm: parseFloat(prevRainInput.value),
    rolling_3d_mean_mm: parseFloat(roll3Input.value),
    rolling_7d_mean_mm: parseFloat(roll7Input.value),
  };

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!res.ok) return;
  const data = await res.json();

  document.getElementById("kpi-prob").textContent = `${data.rain_probability_pct}%`;
  document.getElementById("kpi-mm").textContent = `${data.predicted_rainfall_mm} mm`;
  document.getElementById("selected-coords").textContent =
    `${data.state_name} (${data.lat.toFixed(2)}° N, ${data.lon.toFixed(2)}° E)`;

  const banner = document.getElementById("severity-banner");
  banner.textContent = data.severity_level;
  document.getElementById("adv-agri").textContent = data.advisories.agriculture;
  document.getElementById("adv-drain").textContent = data.advisories.urban_drainage;
  document.getElementById("adv-commute").textContent = data.advisories.commute_logistics;

  Object.entries(markers).forEach(([name, m]) => {
    const isSelected = name === data.state_name;
    m.setStyle({
      radius: isSelected ? 12 : 7,
      fillColor: isSelected ? "#c75b3b" : "#777a73",
    });
  });

  map.flyTo([data.lat, data.lon], 6, { duration: 0.6 });
}

document.getElementById("predict-form").addEventListener("submit", (e) => {
  e.preventDefault();
  runPrediction();
});

stateSelect.addEventListener("change", runPrediction);
dateInput.addEventListener("change", runPrediction);

(async () => {
  await loadStates();
  await runPrediction();
})();
