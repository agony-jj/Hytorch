'use strict';

/* ══════════════════════════════════════════════════════════════
   State
══════════════════════════════════════════════════════════════ */
var state = {
  runs: [],
  selectedRun: null,
  selectedRuns: new Set(),
  selectedMetric: null,
  recordType: 'epoch',
  liveTimer: null
};

var COLORS = ['#2563eb', '#dc2626', '#059669', '#d97706', '#7c3aed', '#0891b2'];

/* ══════════════════════════════════════════════════════════════
   Init
══════════════════════════════════════════════════════════════ */
document.addEventListener('DOMContentLoaded', function () {
  byId('refreshBtn').addEventListener('click', loadRuns);
  byId('metricSelect').addEventListener('change', function (e) {
    state.selectedMetric = e.target.value;
    loadRunMetric();
  });
  byId('recordTypeSelect').addEventListener('change', function (e) {
    state.recordType = e.target.value;
    refreshSelectedRun();
  });
  byId('compareBtn').addEventListener('click', compareSelectedRuns);
  byId('exportBtn').addEventListener('click', exportReport);

  /* Show initial overlay messages before first API call */
  showOverlay('lossOverlay',       emptyHtml('waveform', '请选择左侧 Run'));
  showOverlay('accuracyOverlay',   emptyHtml('waveform', '请选择左侧 Run'));
  showOverlay('gradNormOverlay',   emptyHtml('waveform', '请选择左侧 Run'));
  showOverlay('weightOverlay',     emptyHtml('bars',     '暂无权重分布数据'));
  showOverlay('gradientOverlay',   emptyHtml('bars',     '暂无梯度分布数据'));
  showOverlay('heatmapOverlay',    emptyHtml('grid',     '暂无热图数据'));
  showOverlay('metricOverlay',     emptyHtml('waveform', '请选择上方指标'));
  showOverlay('compareOverlay',    emptyHtml('compare',  '勾选多个 Run 后点击"多 Run 对比"'));

  loadRuns();
  state.liveTimer = window.setInterval(refreshSelectedRun, 2000);
});

/* ══════════════════════════════════════════════════════════════
   Utilities
══════════════════════════════════════════════════════════════ */
function byId(id) { return document.getElementById(id); }

function fmt(value, digits) {
  if (digits === undefined) { digits = 4; }
  if (value === null || value === undefined || Number.isNaN(Number(value))) { return '—'; }
  var n = Number(value);
  if (Math.abs(n) >= 1e6)  { return (n / 1e6).toFixed(1) + 'M'; }
  if (Math.abs(n) >= 1000) { return n.toFixed(0); }
  if (Math.abs(n) >= 10)   { return n.toFixed(2); }
  return n.toFixed(digits);
}

function setMeta(id, text) {
  var el = byId(id);
  if (el) { el.textContent = text || ''; }
}

async function apiFetch(url, options) {
  var res = await fetch(url, options);
  var data = await res.json();
  if (!res.ok || data.code !== 0) {
    throw new Error(data.message || ('request failed: ' + url));
  }
  return data;
}

function showToast(msg) {
  var t = byId('toast');
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(function () { t.hidden = true; }, 4500);
}

/* ══════════════════════════════════════════════════════════════
   Overlay helpers
══════════════════════════════════════════════════════════════ */
var SVG_ICONS = {
  waveform: '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
  bars: '<rect x="3" y="6" width="4" height="15" rx="1"/><rect x="10" y="10" width="4" height="11" rx="1"/><rect x="17" y="3" width="4" height="18" rx="1"/>',
  grid: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  compare: '<path d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z"/>'
};

function emptyHtml(icon, msg) {
  var path = SVG_ICONS[icon] || SVG_ICONS.waveform;
  return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">' +
    path + '</svg><span>' + msg + '</span>';
}

function showOverlay(overlayId, html) {
  var el = byId(overlayId);
  if (!el) { return; }
  el.innerHTML = html;
  el.classList.add('active');
}

function hideOverlay(overlayId) {
  var el = byId(overlayId);
  if (el) { el.classList.remove('active'); }
}

function plotUrl(kind, params) {
  var query = new URLSearchParams({
    kind: kind,
    type: state.recordType,
    t: String(Date.now())
  });
  if (params) {
    Object.keys(params).forEach(function (key) {
      if (params[key] !== null && params[key] !== undefined) {
        query.set(key, params[key]);
      }
    });
  }
  return '/api/runs/' + encodeURIComponent(state.selectedRun) + '/plot?' + query.toString();
}

function setPlotImage(imgId, overlayId, kind, params) {
  var img = byId(imgId);
  if (!img || !state.selectedRun) { return; }
  img.onload = function () { hideOverlay(overlayId); };
  img.onerror = function () {
    showOverlay(overlayId, emptyHtml('waveform', '图像生成失败'));
  };
  img.src = plotUrl(kind, params);
}

function clearPlotImage(imgId) {
  var img = byId(imgId);
  if (img) { img.removeAttribute('src'); }
}

function hasHistogram(histogram) {
  return !!(histogram && histogram.counts && histogram.counts.length);
}

function hasHeatmap(matrix) {
  return Array.isArray(matrix) && matrix.length && Array.isArray(matrix[0]);
}

/* ══════════════════════════════════════════════════════════════
   Run list
══════════════════════════════════════════════════════════════ */
async function loadRuns() {
  try {
    var data = await apiFetch('/api/runs');
    state.runs = data.runs || [];
    renderRunList();
    var countEl = byId('runCount');
    if (countEl) { countEl.textContent = state.runs.length; }
    if (!state.selectedRun && state.runs.length) {
      selectRun(state.runs[0].run_id);
    }
    if (!state.runs.length) {
      byId('runSummary').textContent = '暂无训练数据。请先运行训练脚本。';
    }
  } catch (e) {
    showToast('加载 runs 失败：' + e.message);
  }
}

function renderRunList() {
  var list = byId('runList');
  list.innerHTML = '';
  state.runs.forEach(function (run, index) {
    var item = document.createElement('button');
    item.className = 'run-item' + (run.run_id === state.selectedRun ? ' active' : '');
    item.type = 'button';

    var row = document.createElement('div');
    row.className = 'run-row';

    var cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = state.selectedRuns.has(run.run_id);
    cb.setAttribute('aria-label', '选择 ' + run.run_id + ' 用于对比');
    cb.addEventListener('click', function (e) {
      e.stopPropagation();
      if (e.target.checked) { state.selectedRuns.add(run.run_id); }
      else { state.selectedRuns.delete(run.run_id); }
    });

    var dot = document.createElement('span');
    dot.className = 'run-dot';
    dot.style.background = COLORS[index % COLORS.length];

    var name = document.createElement('div');
    name.className = 'run-name';
    name.textContent = run.run_id;

    row.appendChild(cb);
    row.appendChild(dot);
    row.appendChild(name);

    var meta = document.createElement('div');
    meta.className = 'run-meta';
    meta.textContent = run.num_records + ' records · ' +
      (run.metrics.slice(0, 3).join(', ') || '—');

    item.appendChild(row);
    item.appendChild(meta);
    item.addEventListener('click', function () { selectRun(run.run_id); });
    list.appendChild(item);
  });
}

async function selectRun(runId) {
  state.selectedRun = runId;
  state.selectedRuns.add(runId);
  renderRunList();
  await refreshSelectedRun();
}

async function refreshSelectedRun() {
  if (!state.selectedRun) { return; }
  try {
    var runData = await apiFetch('/api/runs/' + encodeURIComponent(state.selectedRun));
    renderRunSummary(runData.run);
    populateMetricSelect(runData.run.metrics || []);
    await Promise.all([loadCoreCharts(), loadRunMetric(), loadDiagnostics()]);
    var latest = await apiFetch('/api/runs/' + encodeURIComponent(state.selectedRun) +
      '/latest?type=' + encodeURIComponent(state.recordType));
    renderLatest(latest.latest || {});
    updateLiveBadge();
  } catch (e) {
    showToast(e.message);
  }
}

function updateLiveBadge() {
  var badge = byId('liveBadge');
  if (badge) {
    var t = new Date().toLocaleTimeString('zh-CN',
      { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    badge.title = '最后更新: ' + t;
  }
}

function populateMetricSelect(metrics) {
  var sel = byId('metricSelect');
  var prev = sel.value;
  sel.innerHTML = '';
  metrics.forEach(function (m) {
    var opt = document.createElement('option');
    opt.value = m;
    opt.textContent = m;
    sel.appendChild(opt);
  });
  if (metrics.indexOf(state.selectedMetric) !== -1) {
    sel.value = state.selectedMetric;
  } else if (metrics.indexOf(prev) !== -1) {
    state.selectedMetric = prev;
    sel.value = prev;
  } else {
    state.selectedMetric = metrics[0] || null;
    sel.value = state.selectedMetric || '';
  }
}

function renderRunSummary(run) {
  byId('runSummary').textContent = JSON.stringify({
    run_id:      run.run_id,
    num_records: run.num_records,
    metrics:     run.metrics,
    config:      run.config,
    summary:     run.summary,
    last_record: run.last_record
  }, null, 2);
}

function renderLatest(latest) {
  animateKpi('kpiEpoch',    latest.epoch != null ? latest.epoch : (latest.step != null ? latest.step : '—'));
  animateKpi('kpiLoss',     fmt(latest.loss != null ? latest.loss : latest.train_loss));
  animateKpi('kpiAccuracy', fmt(latest.accuracy != null ? latest.accuracy :
                                 latest.acc != null ? latest.acc :
                                 latest.val_accuracy != null ? latest.val_accuracy : latest.val_acc));
  animateKpi('kpiSpeed',    latest.samples_per_sec != null ? fmt(latest.samples_per_sec, 0) : '—');
}

function animateKpi(id, value) {
  var el = byId(id);
  if (!el) { return; }
  var str = String(value);
  if (el.textContent === str) { return; }
  el.textContent = str;
  if (typeof el.animate === 'function') {
    el.animate(
      [{ opacity: .4, transform: 'translateY(-4px)' },
       { opacity: 1,  transform: 'translateY(0)' }],
      { duration: 220, easing: 'ease-out' }
    );
  }
}

/* ══════════════════════════════════════════════════════════════
   Chart data loaders
══════════════════════════════════════════════════════════════ */
async function loadCoreCharts() {
  if (!state.selectedRun) { return; }
  var metrics = ['loss', 'train_loss', 'val_loss', 'accuracy', 'acc', 'val_accuracy', 'val_acc'];
  var url = '/api/runs/' + encodeURIComponent(state.selectedRun) +
    '/metrics?metrics=' + encodeURIComponent(metrics.join(',')) +
    '&type=' + encodeURIComponent(state.recordType);
  var data = await apiFetch(url);
  var s = data.series;

  var lossSeries = [];
  var trLoss = (s.loss && s.loss.length) ? s.loss : s.train_loss;
  if (trLoss && trLoss.length)         { lossSeries.push({ name: 'train loss', values: trLoss,     color: COLORS[0] }); }
  if (s.val_loss && s.val_loss.length) { lossSeries.push({ name: 'val loss',   values: s.val_loss, color: COLORS[1] }); }
  if (lossSeries.length) {
    setPlotImage('lossPlot', 'lossOverlay', 'loss');
  } else {
    clearPlotImage('lossPlot');
    showOverlay('lossOverlay', emptyHtml('waveform', '暂无损失数据'));
  }
  setMeta('lossMeta', lossSeries.length ? lossSeries[0].values.length + ' pts' : '');

  var accSeries = [];
  var trAcc = (s.accuracy && s.accuracy.length) ? s.accuracy : s.acc;
  var vaAcc = (s.val_accuracy && s.val_accuracy.length) ? s.val_accuracy : s.val_acc;
  if (trAcc && trAcc.length) { accSeries.push({ name: 'accuracy',     values: trAcc, color: COLORS[2] }); }
  if (vaAcc && vaAcc.length) { accSeries.push({ name: 'val accuracy', values: vaAcc, color: COLORS[3] }); }
  if (accSeries.length) {
    setPlotImage('accuracyPlot', 'accuracyOverlay', 'accuracy');
  } else {
    clearPlotImage('accuracyPlot');
    showOverlay('accuracyOverlay', emptyHtml('waveform', '暂无准确率数据'));
  }
  setMeta('accuracyMeta', accSeries.length ? accSeries[0].values.length + ' pts' : '');
}

async function loadRunMetric() {
  if (!state.selectedRun || !state.selectedMetric) {
    showOverlay('metricOverlay', emptyHtml('waveform', '请选择上方指标'));
    return;
  }
  var url = '/api/runs/' + encodeURIComponent(state.selectedRun) +
    '/metrics?metrics=' + encodeURIComponent(state.selectedMetric) +
    '&type=' + encodeURIComponent(state.recordType);
  var data = await apiFetch(url);
  var series = data.series[state.selectedMetric] || [];
  byId('chartTitle').textContent = state.selectedMetric;
  setMeta('chartMeta', state.recordType + ' · ' + series.length + ' pts');
  if (series.length) {
    setPlotImage('metricPlot', 'metricOverlay', 'metric', { metric: state.selectedMetric });
  } else {
    clearPlotImage('metricPlot');
    showOverlay('metricOverlay', emptyHtml('waveform', '暂无指标数据'));
  }
}

async function loadDiagnostics() {
  if (!state.selectedRun) { return; }
  var data = await apiFetch('/api/runs/' + encodeURIComponent(state.selectedRun) +
    '/diagnostics?type=' + encodeURIComponent(state.recordType));
  var d = data.diagnostics || {};

  if (hasHistogram(d.weight_histogram)) {
    setPlotImage('weightHistogramPlot', 'weightOverlay', 'weight_histogram');
  } else {
    clearPlotImage('weightHistogramPlot');
    showOverlay('weightOverlay', emptyHtml('bars', '暂无权重分布数据'));
  }

  if (hasHistogram(d.gradient_histogram)) {
    setPlotImage('gradientHistogramPlot', 'gradientOverlay', 'gradient_histogram');
  } else {
    clearPlotImage('gradientHistogramPlot');
    showOverlay('gradientOverlay', emptyHtml('bars', '暂无梯度分布数据'));
  }

  if (d.global_grad_norm_series && d.global_grad_norm_series.length) {
    setPlotImage('gradNormPlot', 'gradNormOverlay', 'grad_norm');
  } else {
    clearPlotImage('gradNormPlot');
    showOverlay('gradNormOverlay', emptyHtml('waveform', '暂无梯度范数数据'));
  }

  if (hasHeatmap(d.weight_heatmap)) {
    setPlotImage('heatmapPlot', 'heatmapOverlay', 'weight_heatmap');
  } else {
    clearPlotImage('heatmapPlot');
    showOverlay('heatmapOverlay', emptyHtml('grid', '暂无热图数据'));
  }

  setMeta('weightMeta',   d.weight_std   !== undefined ? 'std ' + fmt(d.weight_std)   : '');
  setMeta('gradientMeta', d.grad_std     !== undefined ? 'std ' + fmt(d.grad_std)     : '');
  setMeta('gradNormMeta', d.global_grad_norm !== undefined ? 'latest ' + fmt(d.global_grad_norm) : '');

  var rows = Array.isArray(d.weight_heatmap) ? d.weight_heatmap.length : 0;
  var cols = (rows && Array.isArray(d.weight_heatmap[0])) ? d.weight_heatmap[0].length : 0;
  setMeta('heatmapMeta', (rows && cols) ? rows + '×' + cols : '');
}

/* ══════════════════════════════════════════════════════════════
   Compare & Export
══════════════════════════════════════════════════════════════ */
async function compareSelectedRuns() {
  var runs = Array.from(state.selectedRuns);
  if (!runs.length || !state.selectedMetric) {
    showToast('请先勾选 Run（复选框）并选择一个指标。');
    return;
  }
  var q = new URLSearchParams({ runs: runs.join(','), metrics: state.selectedMetric });
  try {
    var data = await apiFetch('/api/compare?' + q.toString());
    var series = data.comparison.runs.map(function (run, i) {
      return { name: run.run_id, values: run.series[state.selectedMetric] || [], color: COLORS[i % COLORS.length] };
    });
    setMeta('compareMeta', runs.length + ' runs · ' + state.selectedMetric);
    drawLineChart('compareChart', 'compareOverlay', series);
  } catch (e) {
    showToast('对比失败：' + e.message);
  }
}

async function exportReport() {
  var runs = Array.from(state.selectedRuns);
  if (!runs.length) { showToast('请先勾选至少一个 Run。'); return; }
  try {
    var data = await apiFetch('/api/report', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ runs: runs, metrics: state.selectedMetric ? [state.selectedMetric] : null })
    });
    showToast('报告已导出：' + data.report_path);
  } catch (e) {
    showToast('导出失败：' + e.message);
  }
}

/* ══════════════════════════════════════════════════════════════
   Canvas — HiDPI context
══════════════════════════════════════════════════════════════ */
/**
 * Returns a HiDPI-scaled context and logical pixel dimensions.
 * Must be called at the start of every draw call so the buffer
 * stays in sync with the element's CSS layout size.
 */
function getCtx(canvasId) {
  var canvas = (typeof canvasId === 'string') ? byId(canvasId) : canvasId;
  if (!canvas) { return null; }
  var dpr = Math.min(window.devicePixelRatio || 1, 2);
  var wrap = canvas.parentElement;
  var logW = (wrap && wrap.clientWidth > 8) ? wrap.clientWidth : (canvas.offsetWidth || 600);
  /* ~2.2:1 aspect ratio, min 160 */
  var logH = Math.max(Math.round(logW * 0.45), 160);
  var bufW = Math.round(logW * dpr);
  var bufH = Math.round(logH * dpr);
  if (canvas.width !== bufW || canvas.height !== bufH) {
    canvas.width  = bufW;
    canvas.height = bufH;
  }
  canvas.style.height = logH + 'px';
  var ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx: ctx, w: logW, h: logH };
}

/* ══════════════════════════════════════════════════════════════
   Line chart  (loss / accuracy / grad-norm / metric / compare)
══════════════════════════════════════════════════════════════ */
function drawLineChart(canvasId, overlayId, seriesList) {
  var c = getCtx(canvasId);
  if (!c) { return; }
  var ctx = c.ctx, w = c.w, h = c.h;

  /* background */
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, w, h);

  var allPts = [];
  seriesList.forEach(function (s) { allPts = allPts.concat(s.values); });

  if (!allPts.length) {
    showOverlay(overlayId, emptyHtml('waveform', '暂无数据'));
    return;
  }
  hideOverlay(overlayId);

  var PAD = { left: 54, right: 18, top: 14, bottom: 46 };
  var PW = w - PAD.left - PAD.right;
  var PH = h - PAD.top  - PAD.bottom;

  var xs = allPts.map(function (p) { return Number(p.x); });
  var ys = allPts.map(function (p) { return Number(p.y); });
  var minX = Math.min.apply(null, xs), maxX = Math.max.apply(null, xs);
  var minY = Math.min.apply(null, ys), maxY = Math.max.apply(null, ys);
  var xRange = maxX - minX || 1;
  var yPad = (maxY - minY) * 0.1 || 0.05;
  var yMin = minY - yPad, yMax = maxY + yPad;
  var yRange = yMax - yMin || 1;

  function xScale(x) { return PAD.left + ((x - minX) / xRange) * PW; }
  function yScale(y) { return PAD.top + PH - ((y - yMin) / yRange) * PH; }

  drawGrid(ctx, PAD, PW, PH, minX, maxX, yMin, yMax);

  /* draw each series */
  seriesList.forEach(function (series) {
    var pts = series.values.map(function (p) {
      return { x: xScale(Number(p.x)), y: yScale(Number(p.y)) };
    });
    if (!pts.length) { return; }

    /* area fill */
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(pts[0].x, PAD.top + PH);
    pts.forEach(function (p) { ctx.lineTo(p.x, p.y); });
    ctx.lineTo(pts[pts.length - 1].x, PAD.top + PH);
    ctx.closePath();
    ctx.fillStyle = series.color + '1a';
    ctx.fill();
    ctx.restore();

    /* smooth line via bezier control points */
    ctx.save();
    ctx.beginPath();
    ctx.strokeStyle = series.color;
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    ctx.lineCap  = 'round';
    ctx.moveTo(pts[0].x, pts[0].y);
    for (var i = 1; i < pts.length; i++) {
      var cpX = (pts[i - 1].x + pts[i].x) / 2;
      ctx.bezierCurveTo(cpX, pts[i - 1].y, cpX, pts[i].y, pts[i].x, pts[i].y);
    }
    ctx.stroke();
    ctx.restore();

    /* dots — only when few points so they don't crowd */
    if (pts.length <= 40) {
      pts.forEach(function (p) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
        ctx.fillStyle = series.color;
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();
      });
    }
  });

  drawLegend(ctx, seriesList, PAD, w, h);
}

/* ══════════════════════════════════════════════════════════════
   Histogram  (weight / gradient distributions)
══════════════════════════════════════════════════════════════ */
function drawHistogram(canvasId, overlayId, histogram, color) {
  var c = getCtx(canvasId);
  if (!c) { return; }
  var ctx = c.ctx, w = c.w, h = c.h;

  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, w, h);

  if (!histogram || !histogram.counts || !histogram.counts.length) {
    showOverlay(overlayId, emptyHtml('bars', '暂无分布数据'));
    return;
  }
  hideOverlay(overlayId);

  var counts = histogram.counts.map(Number);
  var maxC = Math.max.apply(null, counts) || 1;
  var PAD = { left: 42, right: 14, top: 14, bottom: 30 };
  var PW = w - PAD.left - PAD.right;
  var PH = h - PAD.top  - PAD.bottom;

  /* subtle grid */
  ctx.fillStyle = '#fafbfc';
  ctx.fillRect(PAD.left, PAD.top, PW, PH);
  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 1;
  ctx.font = '10px monospace';
  ctx.fillStyle = '#94a3b8';
  ctx.textAlign = 'right';
  for (var i = 0; i <= 4; i++) {
    var y = PAD.top + (PH / 4) * i;
    ctx.beginPath();
    ctx.moveTo(PAD.left, y);
    ctx.lineTo(PAD.left + PW, y);
    ctx.stroke();
    ctx.fillText((maxC - (maxC / 4) * i).toFixed(0), PAD.left - 5, y + 4);
  }

  var barW = PW / counts.length;
  counts.forEach(function (count, idx) {
    var bh = (count / maxC) * PH;
    var bx = PAD.left + idx * barW + 1;
    var bw = Math.max(1, barW - 2);

    /* ghost bar shows full height */
    ctx.fillStyle = color + '20';
    ctx.fillRect(bx, PAD.top, bw, PH);

    /* actual bar */
    ctx.fillStyle = color;
    ctx.fillRect(bx, PAD.top + PH - bh, bw, bh);
  });

  /* border */
  ctx.strokeStyle = '#cbd5e1';
  ctx.lineWidth = 1;
  ctx.strokeRect(PAD.left, PAD.top, PW, PH);
}

/* ══════════════════════════════════════════════════════════════
   Heatmap  (weight matrix)
══════════════════════════════════════════════════════════════ */
function drawHeatmap(canvasId, overlayId, matrix) {
  var c = getCtx(canvasId);
  if (!c) { return; }
  var ctx = c.ctx, w = c.w, h = c.h;

  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, w, h);

  if (!Array.isArray(matrix) || !matrix.length || !Array.isArray(matrix[0])) {
    showOverlay(overlayId, emptyHtml('grid', '暂无热图数据'));
    return;
  }
  hideOverlay(overlayId);

  var rows = matrix.length;
  var cols = matrix[0].length;
  var flat = [];
  matrix.forEach(function (row) {
    row.forEach(function (v) { flat.push(Number(v)); });
  });
  var minV = Math.min.apply(null, flat);
  var maxV = Math.max.apply(null, flat);
  var range = maxV - minV || 1;

  /* leave room for color bar on the right */
  var CB_W = 12;  /* color bar width */
  var CB_GAP = 28;
  var PAD = 16;
  var cellW = (w - PAD * 2 - CB_W - CB_GAP) / cols;
  var cellH = (h - PAD * 2) / rows;

  matrix.forEach(function (row, r) {
    row.forEach(function (val, ci) {
      var t = (Number(val) - minV) / range;
      ctx.fillStyle = heatColor(t);
      ctx.fillRect(PAD + ci * cellW, PAD + r * cellH, Math.ceil(cellW), Math.ceil(cellH));
    });
  });

  /* color bar */
  var barX = w - PAD - CB_W + 4;
  var barY = PAD;
  var barH = h - PAD * 2;
  for (var px = 0; px < barH; px++) {
    ctx.fillStyle = heatColor(1 - px / barH);
    ctx.fillRect(barX, barY + px, CB_W, 1);
  }
  ctx.strokeStyle = '#cbd5e1';
  ctx.lineWidth = 1;
  ctx.strokeRect(barX, barY, CB_W, barH);

  ctx.fillStyle = '#64748b';
  ctx.font = '9px monospace';
  ctx.textAlign = 'left';
  ctx.fillText(maxV.toFixed(2), barX + CB_W + 2, barY + 10);
  ctx.fillText(minV.toFixed(2), barX + CB_W + 2, barY + barH - 2);
}

function heatColor(t) {
  /* Blue → off-white → Amber */
  var stops = [[35, 86, 200], [246, 248, 252], [211, 122, 26]];
  var seg = t < 0.5 ? 0 : 1;
  var u   = t < 0.5 ? t * 2 : (t - 0.5) * 2;
  var from = stops[seg], to = stops[seg + 1];
  var rgb = from.map(function (v, i) { return Math.round(v + (to[i] - v) * u); });
  return 'rgb(' + rgb[0] + ',' + rgb[1] + ',' + rgb[2] + ')';
}

/* ══════════════════════════════════════════════════════════════
   Grid & legend helpers
══════════════════════════════════════════════════════════════ */
function niceStep(range, targetTicks) {
  if (!targetTicks) { targetTicks = 5; }
  if (!range || !isFinite(range)) { return 1; }
  var raw  = range / targetTicks;
  var mag  = Math.pow(10, Math.floor(Math.log10(Math.abs(raw))));
  var norm = raw / mag;
  var step = norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10;
  return step * mag;
}

function fmtAxis(v) {
  if (Math.abs(v) >= 10000) { return (v / 1000).toFixed(0) + 'k'; }
  if (Math.abs(v) >= 1000)  { return (v / 1000).toFixed(1) + 'k'; }
  if (Math.abs(v) >= 1)     { return v.toFixed(1); }
  if (Math.abs(v) >= 0.01)  { return v.toFixed(3); }
  if (v === 0)               { return '0'; }
  return v.toExponential(1);
}

function drawGrid(ctx, PAD, PW, PH, minX, maxX, minY, maxY) {
  /* plot area background */
  ctx.fillStyle = '#fafbfc';
  ctx.fillRect(PAD.left, PAD.top, PW, PH);

  ctx.save();

  /* ── Y axis ── */
  var yStep  = niceStep(maxY - minY, 4);
  var yStart = Math.ceil(minY / yStep) * yStep;
  ctx.font = '10px monospace';
  ctx.textAlign = 'right';

  for (var yv = yStart; yv <= maxY + yStep * 0.01; yv += yStep) {
    yv = Math.round(yv * 1e10) / 1e10;
    var yPx = PAD.top + PH - ((yv - minY) / (maxY - minY)) * PH;
    if (yPx < PAD.top - 2 || yPx > PAD.top + PH + 2) { continue; }

    ctx.strokeStyle = '#e8edf3';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(PAD.left, yPx);
    ctx.lineTo(PAD.left + PW, yPx);
    ctx.stroke();

    ctx.fillStyle = '#94a3b8';
    ctx.fillText(fmtAxis(yv), PAD.left - 5, yPx + 4);
  }

  /* ── X axis ── */
  var xRange = maxX - minX;
  var xStep  = niceStep(xRange, 5);
  var xStart = Math.ceil(minX / xStep) * xStep;
  ctx.textAlign = 'center';

  for (var xv = xStart; xv <= maxX + xStep * 0.01; xv += xStep) {
    xv = Math.round(xv * 1e10) / 1e10;
    var xPx = PAD.left + ((xv - minX) / xRange) * PW;
    if (xPx < PAD.left - 2 || xPx > PAD.left + PW + 2) { continue; }

    ctx.strokeStyle = '#e8edf3';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(xPx, PAD.top);
    ctx.lineTo(xPx, PAD.top + PH);
    ctx.stroke();

    ctx.fillStyle = '#94a3b8';
    ctx.fillText(fmtAxis(xv), xPx, PAD.top + PH + 16);
  }

  /* border */
  ctx.strokeStyle = '#cbd5e1';
  ctx.lineWidth = 1;
  ctx.strokeRect(PAD.left, PAD.top, PW, PH);

  ctx.restore();
}

function drawLegend(ctx, seriesList, PAD, w, h) {
  if (!seriesList.length) { return; }
  ctx.save();
  ctx.font = '11px Inter, Arial, sans-serif';
  ctx.textAlign = 'left';
  var y = h - 8;
  var x = PAD.left;
  seriesList.forEach(function (series) {
    /* colored line segment */
    ctx.strokeStyle = series.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, y - 5);
    ctx.lineTo(x + 16, y - 5);
    ctx.stroke();

    ctx.fillStyle = '#334155';
    ctx.fillText(series.name, x + 20, y);

    var tw = ctx.measureText(series.name).width;
    x += 44 + tw;
    if (x > w - 60) { x = PAD.left; }
  });
  ctx.restore();
}
