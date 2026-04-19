// static/js/app.js
// FINAL — NO AUTO TRIGGERS — NO POPUPS — FULLY STABLE

console.log("%cXSS Dashboard Loaded", "color:#7c3aed;font-size:16px");

// ------------ ELEMENTS ------------
const analyzeBtn = document.getElementById("analyzeBtn");
const clearBtn = document.getElementById("clearBtn");
const payloadInput = document.getElementById("payloadInput");

const resultCard = document.getElementById("resultCard");
const predictionLabel = document.getElementById("predictionLabel");
const modelTag = document.getElementById("modelTag");
const confidenceText = document.getElementById("confidenceText");
const probBars = document.getElementById("probBars");
const topFeatures = document.getElementById("topFeatures");

const historyList = document.getElementById("historyList");
const totalQueries = document.getElementById("totalQueries");
const benignPercent = document.getElementById("benignPercent");
const attackPercent = document.getElementById("attackPercent");

const trendCtx = document.getElementById("trendChart").getContext("2d");

// ------------ CHART ------------
const trendChart = new Chart(trendCtx, {
  type: "line",
  data: {
    labels: [],
    datasets: [
      {
        label: "Attacks (count)",
        data: [],
        borderColor: "rgba(124,58,237,0.9)",
        backgroundColor: "rgba(124,58,237,0.12)",
        tension: 0.3,
        pointRadius: 2,
        fill: true,
      },
    ],
  },
  options: {
    responsive: true,
    scales: {
      x: { ticks: { color: "#9aa4b2" } },
      y: { ticks: { color: "#9aa4b2" } },
    },
  },
});

// ------------ UTILITIES ------------
function clearResult() {
  resultCard.classList.add("hidden");
  predictionLabel.innerText = "";
  modelTag.innerText = "";
  confidenceText.innerText = "Confidence: --";
  probBars.innerHTML = "";
  topFeatures.innerHTML = "";
}

// ------------ UI UPDATE ------------
function setPredictionUI(label, probs, top_features, model_used) {
  let safeLabel = label;
  if (typeof safeLabel === "object") safeLabel = JSON.stringify(safeLabel);
  safeLabel = String(safeLabel);

  resultCard.classList.remove("hidden");

  predictionLabel.innerText = safeLabel;
  modelTag.innerText = model_used;

  const lower = safeLabel.toLowerCase();

  if (lower.includes("benign")) {
    predictionLabel.style.background = "#10B981";
    predictionLabel.style.color = "#001817";
  } else {
    predictionLabel.style.background = "linear-gradient(90deg,#7c3aed,#14b8a6)";
    predictionLabel.style.color = "#ffffff";
  }

  // Probabilities
  probBars.innerHTML = "";
  let maxp = 0;

  if (probs) {
    Object.keys(probs).forEach((k) => {
      const val = Number(probs[k]) || 0;
      if (val > maxp) maxp = val;

      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <div class="prob-name">${k}</div>
        <div class="prob-bar">
          <div class="prob-fill" style="width:${Math.round(val * 100)}%">
            ${Math.round(val * 100)}%
          </div>
        </div>
      `;
      probBars.appendChild(row);
    });
    confidenceText.innerText = `Confidence: ${Math.round(maxp * 100)}%`;
  }

  // Top features
  topFeatures.innerHTML = "";
  if (top_features) {
    top_features.forEach((item) => {
      const li = document.createElement("li");
      li.innerText = `${item.name}: ${item.value} (imp ${item.importance.toFixed(
        3
      )})`;
      topFeatures.appendChild(li);
    });
  }
}

// ------------ PREDICT REQUEST (ONLY FIRES ON BUTTON CLICK) ------------
async function callPredict(text) {
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ payload: text }),
    });

    const j = await res.json();
    if (!res.ok) return console.error(j.error);

    setPredictionUI(
      j.prediction,
      j.probabilities || j.probs,
      j.top_features,
      j.model_used
    );

    await refreshHistory();
    updateTrend(j.prediction);
  } catch (e) {
    console.error("Predict Error:", e);
  }
}

// ------------ HISTORY ------------
async function refreshHistory() {
  try {
    const res = await fetch("/api/history?page=1&per_page=10");
    const j = await res.json();

    historyList.innerHTML = "";
    let total = 0,
      benign = 0;

    (j.items || j).forEach((it) => {
      const el = document.createElement("div");
      el.className = "p-2 rounded hover:bg-gray-900";
      el.innerHTML = `
        <div class="text-xs text-gray-400">${new Date(
          it.timestamp
        ).toLocaleString()}</div>
        <div class="text-sm font-medium">${it.prediction}</div>
        <div class="text-xs text-gray-500 truncate">${it.url || ""}</div>
      `;
      historyList.appendChild(el);

      total++;
      if ((it.prediction || "").toLowerCase().includes("benign")) benign++;
    });

    totalQueries.innerText = total;
    benignPercent.innerText =
      total > 0 ? Math.round((benign / total) * 100) + "%" : "0%";
    attackPercent.innerText =
      total > 0 ? Math.round(((total - benign) / total) * 100) + "%" : "0%";
  } catch (e) {
    console.error("History Error:", e);
  }
}

// ------------ TREND CHART ------------
function updateTrend(prediction) {
  const time = new Date().toLocaleTimeString();
  const isAttack = !prediction.toLowerCase().includes("benign");

  trendChart.data.labels.push(time);
  trendChart.data.datasets[0].data.push(isAttack ? 1 : 0);

  if (trendChart.data.labels.length > 20) {
    trendChart.data.labels.shift();
    trendChart.data.datasets[0].data.shift();
  }

  trendChart.update();
}

// ------------ EVENTS ------------
analyzeBtn.addEventListener("click", async () => {
  const txt = payloadInput.value.trim();
  if (!txt) return;

  analyzeBtn.disabled = true;
  analyzeBtn.innerText = "Analyzing...";
  await callPredict(txt);
  analyzeBtn.disabled = false;
  analyzeBtn.innerText = "Analyze";
});

clearBtn.addEventListener("click", () => {
  payloadInput.value = "";
  clearResult();
});

// ------------ INIT (NO AUTO PREDICT) ------------
(async function init() {
  clearResult();
  await refreshHistory();
})();
