const $ = (id) => document.getElementById(id);

const validSample = {
  request_id: "demo001",
  input: [0.1, 0.2, 0.3, 0.4],
};

const invalidSample = {
  request_id: "bad001",
  input: [],
};

const flowStepIds = [
  "stepInput",
  "stepRequest",
  "stepPredictor",
  "stepModel",
  "stepResponse",
];

function pretty(value) {
  return JSON.stringify(value, null, 2);
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const text = await response.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { raw_text: text };
  }
  return {
    ok: response.ok,
    status: response.status,
    data,
  };
}

function setBadge(id, label, status) {
  const badge = $(id);
  badge.textContent = `${label} ${status}`;
  badge.classList.remove("ok", "bad", "warn");
  if (status >= 200 && status < 300) {
    badge.classList.add("ok");
  } else if (status >= 400) {
    badge.classList.add("bad");
  } else {
    badge.classList.add("warn");
  }
}

function updateMetrics(metrics) {
  $("mTotal").textContent = metrics.total_requests ?? 0;
  $("mSuccess").textContent = metrics.success_requests ?? 0;
  $("mFailed").textContent = metrics.failed_requests ?? 0;
  $("mAvg").textContent = metrics.avg_latency_ms ?? 0;
  $("mMax").textContent = metrics.max_latency_ms ?? 0;
}

async function refreshStatus() {
  const [ping, health, metrics] = await Promise.all([
    requestJson("/ping"),
    requestJson("/health"),
    requestJson("/metrics"),
  ]);

  setBadge("pingBadge", "/ping", ping.status);
  setBadge("healthBadge", "/health", health.status);
  $("healthJson").textContent = pretty(health.data);
  updateMetrics(metrics.data);
}

function clearFlow() {
  for (const id of flowStepIds) {
    $(id).classList.remove("active");
  }
}

function animateFlow() {
  clearFlow();
  flowStepIds.forEach((id, index) => {
    window.setTimeout(() => {
      $(id).classList.add("active");
    }, index * 130);
  });
  window.setTimeout(clearFlow, flowStepIds.length * 130 + 700);
}

function resetResult() {
  $("predictionValue").textContent = "-";
  $("labelValue").textContent = "-";
  $("timeValue").textContent = "-";
  $("errorBox").hidden = true;
  $("errorBox").textContent = "";
}

async function runPredict() {
  resetResult();

  let payload;
  try {
    payload = JSON.parse($("inputJson").value);
  } catch (error) {
    $("errorBox").hidden = false;
    $("errorBox").textContent = `本地 JSON 解析错误: ${error.message}`;
    return;
  }

  $("requestJson").textContent = pretty({
    method: "POST",
    url: "/predict",
    headers: {
      "Content-Type": "application/json",
    },
    body: payload,
  });

  animateFlow();

  const result = await requestJson("/predict", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });

  setBadge("lastHttpBadge", "HTTP", result.status);
  $("responseJson").textContent = pretty(result.data);

  if (result.ok && result.data.code === 0) {
    $("predictionValue").textContent = pretty(result.data.prediction);
    $("labelValue").textContent = result.data.label ?? "-";
    $("timeValue").textContent = result.data.time_ms ?? "-";
  } else {
    $("errorBox").hidden = false;
    $("errorBox").textContent = `${result.data.code ?? "错误"}: ${result.data.message ?? "未知错误"}`;
  }

  await refreshStatus();
}

window.addEventListener("DOMContentLoaded", async () => {
  $("loadValidBtn").addEventListener("click", () => {
    $("inputJson").value = pretty(validSample);
    resetResult();
  });
  $("loadInvalidBtn").addEventListener("click", () => {
    $("inputJson").value = pretty(invalidSample);
    resetResult();
  });
  $("clearBtn").addEventListener("click", () => {
    $("inputJson").value = "";
    resetResult();
  });
  $("predictBtn").addEventListener("click", runPredict);
  $("refreshBtn").addEventListener("click", refreshStatus);

  $("inputJson").value = pretty(validSample);
  $("requestJson").textContent = pretty({
    method: "POST",
    url: "/predict",
    headers: {
      "Content-Type": "application/json",
    },
    body: validSample,
  });
  $("responseJson").textContent = "{}";
  await refreshStatus();
  window.setInterval(refreshStatus, 3000);
});
