/**
 * Information Retrieval System — Web Dashboard
 */

const API = '';

const state = {
  config: null,
  selectedModel: 'tfidf',
  searchMode: 'basic',
  indexed: false,
  dataset: 'beir/nq',
  currentDoc: null,
};

const MODEL_ICONS = {
  layers: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5M2 12l10 5 10-5"/></svg>',
  'bar-chart': '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 20V10M12 20V4M6 20v-6"/></svg>',
  cpu: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="2"/><path d="M9 9h6v6H9z"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
  'git-merge': '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="18" cy="18" r="3"/><circle cx="6" cy="6" r="3"/><path d="M6 21V9a9 9 0 009 9"/></svg>',
  'arrow-right-circle': '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 16l4-4-4-4M8 12h8"/></svg>',
};

// ── DOM Helpers ──

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

function show(el) { el?.classList.remove('hidden'); }
function hide(el) { el?.classList.add('hidden'); }

function showLoading(text = 'Processing...') {
  $('#loadingText').textContent = text;
  show($('#loadingOverlay'));
}

function hideLoading() {
  hide($('#loadingOverlay'));
}

function toast(message, type = 'info') {
  const el = $('#toast');
  el.textContent = message;
  el.className = `toast ${type}`;
  show(el);
  setTimeout(() => hide(el), 3200);
}

async function api(path, options = {}) {
  const res = await fetch(`${API}${path}`, {
    headers: { 'Content-Type': 'application/json', ...options.headers },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || res.statusText);
  return data;
}

// ── Init ──

async function init() {
  initTheme();
  bindEvents();

  try {
    state.config = await api('/api/config');
    populateDatasets();
    populateModels();
    await refreshDatasetStats();
    await refreshStatus();
  } catch (err) {
    toast(`Failed to load configuration: ${err.message}`, 'error');
  }
}

function initTheme() {
  const saved = localStorage.getItem('ir-theme') || 'light';
  document.documentElement.setAttribute('data-theme', saved);
}

function populateDatasets() {
  const select = $('#datasetSelect');
  select.innerHTML = '';
  state.config.datasets.forEach((ds, i) => {
    const opt = document.createElement('option');
    opt.value = ds.id;
    opt.textContent = ds.label;
    if (i === 0) state.dataset = ds.id;
    select.appendChild(opt);
  });
}

function populateModels() {
  const grid = $('#modelGrid');
  grid.innerHTML = '';
  state.config.models.forEach((model, i) => {
    const card = document.createElement('div');
    card.className = `model-card${i === 0 ? ' selected' : ''}`;
    card.dataset.model = model.id;
    card.innerHTML = `
      <div class="model-icon">${MODEL_ICONS[model.icon] || MODEL_ICONS.layers}</div>
      <div class="model-info">
        <h4>${model.label}</h4>
        <p>${model.description}</p>
      </div>`;
    card.addEventListener('click', () => selectModel(model.id));
    grid.appendChild(card);
  });
}

function usesBm25Params(modelId) {
  return modelId === 'bm25' || modelId.startsWith('hybrid');
}

function selectModel(modelId) {
  state.selectedModel = modelId;
  $$('.model-card').forEach((c) => {
    c.classList.toggle('selected', c.dataset.model === modelId);
  });
  $('#navModel').textContent = formatModelLabel(modelId);
  toggleBm25Card(usesBm25Params(modelId));
  markIndexStale('Model changed — rebuild index to apply');
}

function formatModelLabel(id) {
  const m = state.config?.models.find((x) => x.id === id);
  return m ? m.label : id;
}

function formatDatasetLabel(id) {
  const d = state.config?.datasets.find((x) => x.id === id);
  return d ? d.label.split('(')[0].trim() : id;
}

// ── Events ──

function bindEvents() {
  $('#themeToggle').addEventListener('click', toggleTheme);
  $('#profileBtn').addEventListener('click', () => {
    $('.profile-menu').classList.toggle('open');
  });
  document.addEventListener('click', (e) => {
    if (!e.target.closest('.profile-menu')) {
      $('.profile-menu')?.classList.remove('open');
    }
  });

  $('#sidebarToggle').addEventListener('click', () => {
    $('#sidebar').classList.toggle('open');
  });

  $('#datasetSelect').addEventListener('change', async (e) => {
    state.dataset = e.target.value;
    $('#navDataset').textContent = formatDatasetLabel(state.dataset);
    markIndexStale('Dataset changed — rebuild index to apply');
    await refreshDatasetStats();
  });

  $('#useStub').addEventListener('change', () => {
    const demo = $('#useStub').checked;
    $('#demoHint').hidden = !demo;
    markIndexStale(demo ? 'Demo mode enabled — rebuild index' : 'Real dataset mode — rebuild index');
  });

  $('#docLimit').addEventListener('change', () => {
    markIndexStale('Document limit changed — rebuild index');
  });

  $$('#searchModeControl .segment').forEach((btn) => {
    btn.addEventListener('click', () => setSearchMode(btn.dataset.mode));
  });

  $('#bm25Toggle').addEventListener('click', () => {
    $('#bm25Card').classList.toggle('expanded');
  });

  $('#bm25K1').addEventListener('input', (e) => {
    $('#bm25K1Value').textContent = parseFloat(e.target.value).toFixed(1);
    if (usesBm25Params(state.selectedModel)) markIndexStale('BM25 k1 changed — rebuild index');
  });
  $('#bm25B').addEventListener('input', (e) => {
    $('#bm25BValue').textContent = parseFloat(e.target.value).toFixed(2);
    if (usesBm25Params(state.selectedModel)) markIndexStale('BM25 b changed — rebuild index');
  });

  $('#buildIndexBtn').addEventListener('click', buildIndex);
  $('#searchBtn').addEventListener('click', performSearch);
  $('#searchInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') performSearch();
    if (state.searchMode === 'enhanced') debouncedPreview();
  });
  $('#searchInput').addEventListener('input', () => {
    if (state.searchMode === 'enhanced') debouncedPreview();
  });

  $$('.chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      $('#searchInput').value = chip.dataset.query;
      performSearch();
    });
  });

  ['optSpell', 'optSynonym', 'optReformulation'].forEach((id) => {
    $(`#${id}`)?.addEventListener('change', () => {
      if (state.searchMode === 'enhanced' && $('#searchInput').value.trim()) {
        debouncedPreview();
      }
    });
  });

  $('#closeModal').addEventListener('click', closeModal);
  $('#closeModalBtn').addEventListener('click', closeModal);
  $('#docModal').addEventListener('click', (e) => {
    if (e.target === $('#docModal')) closeModal();
  });
  $('#copyDocBtn').addEventListener('click', copyDocument);
}

function toggleTheme() {
  const html = document.documentElement;
  const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  html.setAttribute('data-theme', next);
  localStorage.setItem('ir-theme', next);
}

function setSearchMode(mode) {
  state.searchMode = mode;
  $$('#searchModeControl .segment').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.mode === mode);
  });
  const desc = mode === 'basic'
    ? 'Uses only the selected retrieval model.'
    : 'Uses retrieval model plus advanced query refinement techniques.';
  $('#modeDesc').textContent = desc;
  if (mode === 'enhanced') {
    show($('#advancedCard'));
    if ($('#searchInput').value.trim()) previewRefinement();
  } else {
    hide($('#advancedCard'));
    hide($('#refinementPreview'));
  }
}

function toggleBm25Card(showCard) {
  if (showCard) show($('#bm25Card'));
  else hide($('#bm25Card'));
}

function getRefinementOptions() {
  return {
    spell_correction: $('#optSpell').checked,
    synonym_expansion: $('#optSynonym').checked,
    query_suggestions: $('#optSuggestions').checked,
    query_reformulation: $('#optReformulation').checked,
  };
}

// ── API Actions ──

async function refreshDatasetStats() {
  const limit = parseInt($('#docLimit').value, 10) || 1000;
  try {
    const stats = await api(`/api/datasets/${encodeURIComponent(state.dataset)}/stats?doc_limit=${limit}`);
    $('#statDocs').textContent = stats.available ? stats.doc_count.toLocaleString() : '—';
    $('#statQueries').textContent = stats.available ? stats.query_count.toLocaleString() : '—';
    $('#navDataset').textContent = formatDatasetLabel(state.dataset);
  } catch {
    $('#statDocs').textContent = '—';
    $('#statQueries').textContent = '—';
  }
}

function formatBm25Params(status) {
  if (!usesBm25Params(status.model) || status.bm25_k1 == null) return '';
  return ` · k1=${status.bm25_k1} b=${status.bm25_b}`;
}

async function refreshStatus() {
  try {
    const status = await api('/api/status');
    if (status.indexed && indexSettingsMatch(status)) {
      state.indexed = true;
      const label = status.use_stub
        ? `Demo · ${formatModelLabel(status.model)} · 3 sample docs`
        : `Index ready · ${formatModelLabel(status.model)} · ${status.doc_count.toLocaleString()} docs · ${status.preprocessing_profile}${formatBm25Params(status)}`;
      setIndexStatus(label, true);
      $('#navDataset').textContent = formatDatasetLabel(status.dataset);
      $('#navModel').textContent = formatModelLabel(status.model);
      if (status.model !== state.selectedModel) {
        selectModelCard(status.model);
      }
      if (usesBm25Params(status.model) && status.bm25_k1 != null) {
        $('#bm25K1').value = status.bm25_k1;
        $('#bm25K1Value').textContent = Number(status.bm25_k1).toFixed(1);
        $('#bm25B').value = status.bm25_b;
        $('#bm25BValue').textContent = Number(status.bm25_b).toFixed(2);
      }
    } else if (status.indexed) {
      state.indexed = false;
      setIndexStatus('Sidebar settings changed — click Build Index', false, true);
    } else {
      state.indexed = false;
      setIndexStatus('No index loaded — click Build Index', false);
    }
  } catch {
    state.indexed = false;
  }
}

function selectModelCard(modelId) {
  state.selectedModel = modelId;
  $$('.model-card').forEach((c) => {
    c.classList.toggle('selected', c.dataset.model === modelId);
  });
  toggleBm25Card(usesBm25Params(modelId));
}

function currentIndexSettings() {
  return {
    dataset: $('#datasetSelect').value,
    model: state.selectedModel,
    doc_limit: parseInt($('#docLimit').value, 10),
    use_stub: $('#useStub').checked,
    bm25_k1: parseFloat($('#bm25K1').value),
    bm25_b: parseFloat($('#bm25B').value),
  };
}

function indexSettingsMatch(status) {
  const cur = currentIndexSettings();
  if (cur.dataset !== status.dataset) return false;
  if (cur.model !== status.model) return false;
  if (cur.use_stub !== status.use_stub) return false;
  if (cur.doc_limit !== status.doc_limit) return false;
  if (usesBm25Params(cur.model)) {
    if (Math.abs(cur.bm25_k1 - (status.bm25_k1 ?? 1.5)) > 0.01) return false;
    if (Math.abs(cur.bm25_b - (status.bm25_b ?? 0.75)) > 0.01) return false;
  }
  return true;
}

function markIndexStale(message) {
  state.indexed = false;
  setIndexStatus(message, false, true);
}

async function ensureIndexed(autoBuild = false) {
  try {
    const status = await api('/api/status');
    if (status.indexed && indexSettingsMatch(status)) {
      state.indexed = true;
      return true;
    }
    if (status.indexed && autoBuild) {
      toast('Settings changed — rebuilding index...', 'info');
      return buildIndexInternal();
    }
  } catch { /* fall through */ }

  state.indexed = false;
  if (autoBuild) {
    toast('Building index before search...', 'info');
    return buildIndexInternal();
  }

  setIndexStatus('No index on server — click Build Index', false, true);
  return false;
}

function indexPayload() {
  return {
    dataset: $('#datasetSelect').value,
    model: state.selectedModel,
    doc_limit: parseInt($('#docLimit').value, 10),
    bm25_k1: parseFloat($('#bm25K1').value),
    bm25_b: parseFloat($('#bm25B').value),
    use_stub: $('#useStub').checked,
  };
}

async function buildIndexInternal() {
  try {
    const result = await api('/api/index', {
      method: 'POST',
      body: JSON.stringify(indexPayload()),
    });
    state.indexed = true;
    const label = result.use_stub
      ? `Demo · ${formatModelLabel(result.model)} · 3 sample docs`
      : `Index ready · ${formatModelLabel(result.model)} · ${result.doc_count.toLocaleString()} docs · ${result.preprocessing_profile}`;
    setIndexStatus(label, true);
    $('#navDataset').textContent = formatDatasetLabel(result.dataset);
    $('#navModel').textContent = formatModelLabel(result.model);
    return true;
  } catch (err) {
    setIndexStatus(`Build failed: ${err.message}`, false, true);
    toast(err.message, 'error');
    return false;
  }
}

async function buildIndex() {
  showLoading('Building index...');
  const payload = indexPayload();

  try {
    const ok = await buildIndexInternal();
    if (ok) {
      toast('Index built successfully', 'success');
      $('#sidebar').classList.remove('open');
    }
  } finally {
    hideLoading();
  }
}

function setIndexStatus(text, ready = false, error = false) {
  const el = $('#indexStatus');
  el.className = 'index-status';
  if (ready) el.classList.add('ready');
  if (error) el.classList.add('error');
  el.querySelector('span:last-child').textContent = text;
}

let previewTimer;
function debouncedPreview() {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(previewRefinement, 400);
}

async function previewRefinement() {
  const query = $('#searchInput').value.trim();
  if (!query || state.searchMode !== 'enhanced') {
    hide($('#refinementPreview'));
    return;
  }
  try {
    const data = await api('/api/refine', {
      method: 'POST',
      body: JSON.stringify({
        query,
        search_mode: 'enhanced',
        refinement: getRefinementOptions(),
      }),
    });
    $('#originalQuery').textContent = data.original;
    $('#refinedQuery').textContent = data.refined;
    show($('#refinementPreview'));
  } catch { /* silent */ }
}

async function performSearch() {
  const query = $('#searchInput').value.trim();
  if (!query) {
    toast('Please enter a search query', 'error');
    return;
  }

  if (!(await ensureIndexed(true))) {
    toast('Could not build index. Enable Demo mode for a quick test.', 'error');
    return;
  }

  showLoading('Searching...');
  hide($('#emptyState'));
  hide($('#noResults'));
  hide($('#resultsSection'));

  try {
    const data = await api('/api/search', {
      method: 'POST',
      body: JSON.stringify({
        query,
        top_k: 10,
        search_mode: state.searchMode,
        refinement: getRefinementOptions(),
      }),
    });

    if (data.refinement && state.searchMode === 'enhanced') {
      $('#originalQuery').textContent = data.refinement.original;
      $('#refinedQuery').textContent = data.refinement.refined;
      show($('#refinementPreview'));
    }

    if (data.total === 0) {
      show($('#noResults'));
      return;
    }

    renderResults(data);
    show($('#resultsSection'));
  } catch (err) {
    if (err.message.includes('Index not built')) {
      state.indexed = false;
      setIndexStatus('Index lost (server restarted?) — rebuild required', false, true);
      toast('Server has no index. Click Build Index again.', 'error');
    } else {
      toast(err.message, 'error');
    }
    show($('#emptyState'));
  } finally {
    hideLoading();
  }
}

function renderResults(data) {
  const modelLabel = formatModelLabel(data.model);
  const sourceNote = data.use_stub
    ? ' · Demo data (not real dataset)'
    : ` · ${formatDatasetLabel(data.dataset)}`;
  $('#resultsCount').textContent =
    `${data.total} result${data.total !== 1 ? 's' : ''} · ${modelLabel}${sourceNote}`;
  const list = $('#resultsList');
  list.innerHTML = '';

  data.results.forEach((r) => {
    const card = document.createElement('article');
    card.className = 'result-card';
    card.innerHTML = `
      <div class="result-top">
        <div class="result-left">
          <span class="rank-badge">Rank #${r.rank}</span>
          <div class="result-meta">
            <span>ID: <strong>${r.doc_id}</strong></span>
            <span>Score: <strong>${r.score}</strong></span>
            <span>Model: <strong>${formatModelLabel(r.model)}</strong></span>
          </div>
        </div>
        <span class="relevance-badge ${r.relevance_level}">${formatRelevance(r.relevance_level)}</span>
      </div>
      <div class="score-bar-wrap">
        <div class="score-bar-header">
          <span>Relevance Score</span>
          <span>${r.score_percentage}%</span>
        </div>
        <div class="score-bar">
          <div class="score-bar-fill" style="width: ${r.score_percentage}%"></div>
        </div>
      </div>
      <div class="result-snippet">${r.snippet}</div>
      <div class="result-actions">
        <button class="btn-secondary view-doc-btn">View Full Document</button>
        <button class="btn-secondary copy-snippet-btn">Copy Text</button>
      </div>`;

    card.querySelector('.view-doc-btn').addEventListener('click', () => openModal(r));
    card.querySelector('.copy-snippet-btn').addEventListener('click', () => {
      navigator.clipboard.writeText(r.snippet_plain).then(() => toast('Snippet copied', 'success'));
    });

    list.appendChild(card);
  });
}

function formatRelevance(level) {
  const labels = { high: 'High Relevance', medium: 'Medium Relevance', low: 'Low Relevance' };
  return labels[level] || level;
}

function openModal(result) {
  state.currentDoc = result;
  $('#modalTitle').textContent = result.title || result.doc_id;
  $('#modalMeta').innerHTML = `
    <span>Rank #${result.rank}</span>
    <span>Score: ${result.score}</span>
    <span>Model: ${result.model}</span>
    <span>${formatRelevance(result.relevance_level)}</span>`;
  $('#modalBody').textContent = result.full_text || result.snippet_plain;
  show($('#docModal'));
}

function closeModal() {
  hide($('#docModal'));
  state.currentDoc = null;
}

function copyDocument() {
  if (!state.currentDoc) return;
  const text = state.currentDoc.full_text || state.currentDoc.snippet_plain;
  navigator.clipboard.writeText(text).then(() => toast('Document copied', 'success'));
}

document.addEventListener('DOMContentLoaded', init);
