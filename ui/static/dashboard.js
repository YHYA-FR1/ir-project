/**
 * Evaluation Analysis Dashboard — read-only visualization of saved metrics.
 */

let dashboardPayload = null;

const MODEL_BADGE_COLORS = {
  tfidf: '#2563eb',
  bm25: '#16a34a',
  embedding: '#ea580c',
  hybrid: '#9333ea',
};

function plotlyLayoutPatch() {
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  if (!dark) return {};
  return {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { color: '#f1f5f9' },
    xaxis: { gridcolor: '#334155', zerolinecolor: '#334155' },
    yaxis: { gridcolor: '#334155', zerolinecolor: '#334155' },
  };
}

function renderPlot(hostId, figure) {
  const host = document.getElementById(hostId);
  if (!host) return;
  host.innerHTML = '';
  if (!figure || typeof Plotly === 'undefined') {
    host.innerHTML = '<p class="panel-hint">No chart data available.</p>';
    return;
  }
  const layout = { ...figure.layout, ...plotlyLayoutPatch(), autosize: true };
  Plotly.newPlot(host, figure.data, layout, {
    responsive: true,
    displayModeBar: true,
    displaylogo: false,
  });
}

function formatMetric(value) {
  if (value == null || Number.isNaN(value)) return '—';
  return Number(value).toFixed(4);
}

function renderOverviewCards(overview) {
  const grid = document.getElementById('overviewCards');
  if (!grid) return;
  const best = overview?.best_ndcg;
  const cards = [
    {
      label: 'Runs loaded',
      value: overview?.run_count ?? 0,
      sub: 'Latest per model configuration',
    },
    {
      label: 'Best NDCG@10',
      value: best ? best.ndcg_at_10.toFixed(4) : '—',
      sub: best ? best.model : 'No data',
    },
    {
      label: 'BM25 baseline NDCG@10',
      value: overview?.bm25_baseline_ndcg != null
        ? overview.bm25_baseline_ndcg.toFixed(4)
        : '—',
      sub: 'Non-PRF BM25 reference',
    },
    {
      label: 'Dataset',
      value: overview?.dataset_name || '—',
      sub: 'From latest artifact metadata',
    },
  ];
  grid.innerHTML = cards.map((c) => `
    <article class="overview-card">
      <span class="overview-label">${c.label}</span>
      <span class="overview-value">${c.value}</span>
      <span class="overview-sub">${c.sub}</span>
    </article>
  `).join('');
}

function renderComparisonTable(rows) {
  const tbody = document.querySelector('#comparisonTable tbody');
  if (!tbody) return;
  tbody.innerHTML = '';
  rows.forEach((row) => {
    const tr = document.createElement('tr');
    const color = MODEL_BADGE_COLORS[row.model_key] || '#64748b';
    tr.innerHTML = `
      <td><span class="model-badge" style="--badge-color:${color}">${row.model}</span></td>
      <td>${formatMetric(row.map_at_10)}</td>
      <td><strong>${formatMetric(row.ndcg_at_10)}</strong></td>
      <td>${formatMetric(row.precision_at_10)}</td>
      <td>${formatMetric(row.recall_at_10)}</td>
      <td>${row.query_latency_avg_ms != null ? row.query_latency_avg_ms.toFixed(2) : '—'}</td>
    `;
    tbody.appendChild(tr);
  });
}

function updateDashboardMeta(payload) {
  const countEl = document.getElementById('dashboardRunCount');
  const dsEl = document.getElementById('dashboardDataset');
  if (countEl) countEl.textContent = `${payload.overview?.run_count ?? 0} runs`;
  if (dsEl) dsEl.textContent = payload.overview?.dataset_name || 'Dataset unknown';
}

function renderTradeoffChart() {
  const select = document.getElementById('tradeoffMetric');
  const key = select?.value || 'tradeoff_ndcg';
  const chart = dashboardPayload?.charts?.[key];
  const hint = document.getElementById('tradeoffEmptyHint');
  if (!chart) {
    renderPlot('chartTradeoff', null);
    hint?.classList.remove('hidden');
    return;
  }
  hint?.classList.add('hidden');
  renderPlot('chartTradeoff', chart);
}

function renderDashboard(payload) {
  dashboardPayload = payload;
  const empty = document.getElementById('dashboardEmpty');
  const hasData = (payload.overview?.run_count ?? 0) > 0;

  if (empty) empty.classList.toggle('hidden', hasData);
  updateDashboardMeta(payload);

  if (!hasData) return;

  renderOverviewCards(payload.overview);
  renderComparisonTable(payload.table || []);

  const charts = payload.charts || {};
  renderPlot('chartOverviewMap', charts.map_bar);
  renderPlot('chartOverviewNdcg', charts.ndcg_bar);
  renderPlot('chartMapBar', charts.map_bar);
  renderPlot('chartNdcgBar', charts.ndcg_bar);

  const prfHint = document.getElementById('prfEmptyHint');
  if (charts.prf_impact) {
    prfHint?.classList.add('hidden');
    renderPlot('chartPrfImpact', charts.prf_impact);
  } else {
    prfHint?.classList.remove('hidden');
    renderPlot('chartPrfImpact', null);
  }

  const hybridHint = document.getElementById('hybridEmptyHint');
  if (charts.hybrid_ablation) {
    hybridHint?.classList.add('hidden');
    renderPlot('chartHybridAblation', charts.hybrid_ablation);
  } else {
    hybridHint?.classList.remove('hidden');
    renderPlot('chartHybridAblation', null);
  }

  renderTradeoffChart();
}

async function loadDashboardData() {
  const res = await fetch('/api/evaluation/dashboard');
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || res.statusText);
  return data;
}

async function refreshDashboard(showToast = false) {
  try {
    const payload = await loadDashboardData();
    renderDashboard(payload);
    if (showToast && typeof toast === 'function') {
      toast('Evaluation dashboard refreshed', 'success');
    }
  } catch (err) {
    if (typeof toast === 'function') toast(err.message, 'error');
    renderDashboard({
      overview: { run_count: 0 },
      table: [],
      charts: {},
    });
  }
}

function setDashboardTab(tabId) {
  document.querySelectorAll('.dashboard-tab').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tab === tabId);
  });
  document.querySelectorAll('.dashboard-panel').forEach((panel) => {
    panel.classList.toggle('active', panel.id === `panel-${tabId}`);
  });
  window.dispatchEvent(new Event('resize'));
}

function bindDashboardEvents() {
  document.querySelectorAll('.dashboard-tab').forEach((btn) => {
    btn.addEventListener('click', () => setDashboardTab(btn.dataset.tab));
  });

  document.getElementById('refreshDashboardBtn')?.addEventListener('click', () => {
    refreshDashboard(true);
  });

  document.getElementById('backToSearchBtn')?.addEventListener('click', () => {
    if (typeof setAppView === 'function') setAppView('search');
  });

  document.getElementById('tradeoffMetric')?.addEventListener('change', renderTradeoffChart);

  document.querySelectorAll('.app-nav-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (typeof setAppView === 'function') setAppView(btn.dataset.view);
    });
  });

  document.querySelectorAll('.sidebar-view-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (typeof setAppView === 'function') setAppView(btn.dataset.view);
    });
  });
}

function onDashboardViewShown() {
  if (!dashboardPayload) {
    refreshDashboard(false);
  } else {
    window.dispatchEvent(new Event('resize'));
  }
}

document.addEventListener('DOMContentLoaded', () => {
  bindDashboardEvents();
});

window.EvaluationDashboard = {
  refresh: refreshDashboard,
  onViewShown: onDashboardViewShown,
};
