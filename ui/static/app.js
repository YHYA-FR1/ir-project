/**
 * Information Retrieval System — Web Dashboard
 */

const API = '';

const state = {
  config: null,
  selectedModel: 'tfidf',
  searchMode: 'enhanced',
  indexed: false,
  dataset: 'beir/webis-touche2020/v2',
  currentDoc: null,
  activeView: 'search',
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
    setSearchMode('enhanced');
    show($('#advancedCard'));
    if (state.config && state.config.spell_lexicon_ready === false) {
      toast('Spell correction needs the NLTK word list (first run may download it).', 'error');
    }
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
  toggleBm25Card(usesBm25Params(state.selectedModel));
  toggleHybridCard(usesHybridParams(state.selectedModel));
  syncPrfAvailability(state.selectedModel);
  if (state.config?.hybrid_options?.defaults) {
    const d = state.config.hybrid_options.defaults;
    setHybridMode(d.mode || 'parallel');
    setHybridFusion(d.fusion_strategy || 'rrf');
    if (d.candidate_factor != null) {
      $('#hybridCandidateFactor').value = d.candidate_factor;
      $('#hybridCandidateValue').textContent = String(d.candidate_factor);
    }
  }
}

function usesBm25Params(modelId) {
  return modelId === 'bm25' || modelId === 'hybrid' || modelId.startsWith('hybrid');
}

function usesHybridParams(modelId) {
  return modelId === 'hybrid' || modelId.startsWith('hybrid');
}

function getHybridMode() {
  const active = $('#hybridModeControl .segment.active');
  return active?.dataset.mode || 'parallel';
}

function getHybridFusion() {
  const active = $('#hybridFusionControl .segment.active');
  return active?.dataset.fusion || 'rrf';
}

function usesPrfModel(modelId) {
  const supported = state.config?.prf_supported_models || ['tfidf', 'bm25'];
  return supported.includes(modelId);
}

function syncPrfAvailability(modelId) {
  const row = $('#optPrfRow');
  const hint = $('#prfHint');
  const enabled = usesPrfModel(modelId);
  if (row) row.style.opacity = enabled ? '1' : '0.45';
  if ($('#optPrf')) $('#optPrf').disabled = !enabled;
  if (hint) {
    hint.textContent = enabled
      ? 'PRF runs after initial retrieval on TF-IDF, BM25, and Hybrid models.'
      : 'PRF is available for TF-IDF, BM25, and Hybrid models only.';
  }
  if (!enabled) $('#optPrf').checked = false;
}

function toggleHybridCard(showCard) {
  const card = $('#hybridCard');
  if (showCard) show(card);
  else hide(card);
  syncHybridFieldVisibility();
}

function syncHybridFieldVisibility() {
  const mode = getHybridMode();
  const fusionField = $('#hybridFusionField');
  const candidateField = $('#hybridCandidateField');
  const modeHint = $('#hybridModeHint');

  if (mode === 'serial') {
    hide(fusionField);
    show(candidateField);
    modeHint.textContent =
      'BM25 narrows candidates, then embeddings rerank the pool (no score fusion).';
  } else {
    show(fusionField);
    hide(candidateField);
    modeHint.textContent = 'BM25 + embeddings run independently, then fused.';
  }
}

function setHybridMode(mode) {
  $$('#hybridModeControl .segment').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.mode === mode);
  });
  syncHybridFieldVisibility();
  if (usesHybridParams(state.selectedModel)) {
    markIndexStale('Hybrid mode changed — rebuild index to apply');
  }
}

function setHybridFusion(fusion) {
  $$('#hybridFusionControl .segment').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.fusion === fusion);
  });
  if (usesHybridParams(state.selectedModel) && getHybridMode() === 'parallel') {
    markIndexStale('Fusion strategy changed — rebuild index to apply');
  }
}

function selectModel(modelId) {
  state.selectedModel = modelId;
  $$('.model-card').forEach((c) => {
    c.classList.toggle('selected', c.dataset.model === modelId);
  });
  $('#navModel').textContent = formatModelLabel(modelId);
  toggleBm25Card(usesBm25Params(modelId));
  toggleHybridCard(usesHybridParams(modelId));
  syncPrfAvailability(modelId);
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

function setAppView(view) {
  state.activeView = view;
  const searchView = $('#searchView');
  const dashboardView = $('#dashboardView');
  const sidebar = $('#sidebar');

  document.querySelectorAll('.app-nav-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.view === view);
  });
  document.querySelectorAll('.sidebar-view-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.view === view);
  });

  if (view === 'evaluation') {
    hide(searchView);
    show(dashboardView);
    sidebar?.classList.add('collapsed-for-dashboard');
    window.EvaluationDashboard?.onViewShown?.();
  } else {
    show(searchView);
    hide(dashboardView);
    sidebar?.classList.remove('collapsed-for-dashboard');
  }
}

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

  $$('#hybridModeControl .segment').forEach((btn) => {
    btn.addEventListener('click', () => setHybridMode(btn.dataset.mode));
  });
  $$('#hybridFusionControl .segment').forEach((btn) => {
    btn.addEventListener('click', () => setHybridFusion(btn.dataset.fusion));
  });
  $('#hybridCandidateFactor').addEventListener('input', (e) => {
    $('#hybridCandidateValue').textContent = e.target.value;
    if (usesHybridParams(state.selectedModel)) {
      markIndexStale('Hybrid candidate factor changed — rebuild index');
    }
  });
  $('#hybridDocsBtn').addEventListener('click', openHybridDocs);
  $('#closeHybridDocs').addEventListener('click', closeHybridDocs);
  $('#closeHybridDocsBtn').addEventListener('click', closeHybridDocs);
  $('#hybridDocsModal').addEventListener('click', (e) => {
    if (e.target.id === 'hybridDocsModal') closeHybridDocs();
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

  ['optSpell', 'optWordNet', 'optEmbedding', 'optPrf'].forEach((id) => {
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
    if ($('#searchInput').value.trim()) debouncedPreview();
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
    enable_wordnet: $('#optWordNet').checked,
    enable_embedding: $('#optEmbedding').checked,
    enable_prf: $('#optPrf').checked && usesPrfModel(state.selectedModel),
  };
}

function shouldShowRefinement(refinement) {
  if (!refinement) return false;
  if (refinement.changed) return true;
  return (refinement.trace?.expansion_stages?.length ?? 0) > 0;
}

function renderRefinementTrace(trace) {
  const container = $('#refinementTrace');
  const list = $('#refinementTraceList');
  if (!trace || !container || !list) return;

  const stages = trace.expansion_stages || [];
  if (!stages.length) {
    hide(container);
    return;
  }

  list.innerHTML = stages
    .map((stage) => {
      const query = stage.query || stage.after || '—';
      const unchanged = stage.changed === false ? ' <span class="trace-unchanged">(no change)</span>' : '';
      return `<li><strong>${escapeHtml(stage.label)}:</strong> ${escapeHtml(query)}${unchanged}</li>`;
    })
    .join('');
  const warning = trace.spell_lexicon_warning;
  if (warning) {
    list.innerHTML += `<li class="trace-warning">${escapeHtml(warning)}</li>`;
  }
  show(container);
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// ── API Actions ──

function fullDocLimit() {
  return state.config?.full_doc_count ?? 382545;
}

async function refreshDatasetStats() {
  try {
    const stats = await api(
      `/api/datasets/${encodeURIComponent(state.dataset)}/stats?doc_limit=${fullDocLimit()}`,
    );
    $('#statDocs').textContent = stats.available ? stats.doc_count.toLocaleString() : '—';
    $('#navDataset').textContent = formatDatasetLabel(state.dataset);
  } catch {
    $('#statDocs').textContent = '—';
  }
}

function formatBm25Params(status) {
  if (!usesBm25Params(status.model) || status.bm25_k1 == null) return '';
  return ` · k1=${status.bm25_k1} b=${status.bm25_b}`;
}

function formatHybridParams(status) {
  if (!usesHybridParams(status.model) || !status.hybrid_mode) return '';
  const parts = [status.hybrid_mode];
  if (status.hybrid_mode === 'parallel' && status.fusion_strategy) {
    parts.push(status.fusion_strategy);
  }
  if (status.hybrid_mode === 'serial' && status.hybrid_candidate_factor) {
    parts.push(`×${status.hybrid_candidate_factor}`);
  }
  return ` · ${parts.join(' · ')}`;
}

function applyHybridStatus(status) {
  if (!usesHybridParams(status.model)) return;
  if (status.hybrid_mode) setHybridMode(status.hybrid_mode);
  if (status.fusion_strategy) setHybridFusion(status.fusion_strategy);
  if (status.hybrid_candidate_factor != null) {
    $('#hybridCandidateFactor').value = status.hybrid_candidate_factor;
    $('#hybridCandidateValue').textContent = String(status.hybrid_candidate_factor);
  }
}

async function openHybridDocs() {
  const modal = $('#hybridDocsModal');
  const body = $('#hybridDocsBody');
  show(modal);
  body.textContent = 'Loading…';
  try {
    const data = await api('/api/docs/hybrid');
    body.textContent = data.markdown;
  } catch (err) {
    body.textContent = `Could not load documentation: ${err.message}`;
  }
}

function closeHybridDocs() {
  hide($('#hybridDocsModal'));
}

async function refreshStatus() {
  try {
    const status = await api('/api/status');
    if (status.indexed && indexSettingsMatch(status)) {
      state.indexed = true;
      const label = `Index ready · ${formatModelLabel(status.model)} · ${status.doc_count.toLocaleString()} docs · ${status.preprocessing_profile}${formatBm25Params(status)}${formatHybridParams(status)}`;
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
      applyHybridStatus(status);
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
  toggleHybridCard(usesHybridParams(modelId));
  syncPrfAvailability(modelId);
}

function currentIndexSettings() {
  return {
    dataset: $('#datasetSelect').value,
    model: state.selectedModel,
    doc_limit: fullDocLimit(),
    bm25_k1: parseFloat($('#bm25K1').value),
    bm25_b: parseFloat($('#bm25B').value),
    hybrid_mode: getHybridMode(),
    fusion_strategy: getHybridFusion(),
    hybrid_candidate_factor: parseInt($('#hybridCandidateFactor').value, 10),
  };
}

function indexSettingsMatch(status) {
  const cur = currentIndexSettings();
  if (cur.dataset !== status.dataset) return false;
  if (cur.model !== status.model) return false;
  if (cur.doc_limit !== status.doc_limit) return false;
  if (usesBm25Params(cur.model)) {
    if (Math.abs(cur.bm25_k1 - (status.bm25_k1 ?? 1.5)) > 0.01) return false;
    if (Math.abs(cur.bm25_b - (status.bm25_b ?? 0.75)) > 0.01) return false;
  }
  if (usesHybridParams(cur.model)) {
    if (cur.hybrid_mode !== (status.hybrid_mode ?? 'parallel')) return false;
    if (cur.hybrid_mode === 'parallel' && cur.fusion_strategy !== (status.fusion_strategy ?? 'rrf')) {
      return false;
    }
    if (
      cur.hybrid_mode === 'serial'
      && cur.hybrid_candidate_factor !== (status.hybrid_candidate_factor ?? 3)
    ) {
      return false;
    }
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
    doc_limit: fullDocLimit(),
    bm25_k1: parseFloat($('#bm25K1').value),
    bm25_b: parseFloat($('#bm25B').value),
    hybrid_mode: getHybridMode(),
    fusion_strategy: getHybridFusion(),
    hybrid_candidate_factor: parseInt($('#hybridCandidateFactor').value, 10),
    rrf_k: state.config?.hybrid_options?.defaults?.rrf_k ?? 60,
  };
}

async function buildIndexInternal() {
  try {
    const result = await api('/api/index', {
      method: 'POST',
      body: JSON.stringify(indexPayload()),
    });
    state.indexed = true;
    const label = `Index ready · ${formatModelLabel(result.model)} · ${result.doc_count.toLocaleString()} docs · ${result.preprocessing_profile}${formatBm25Params(result)}${formatHybridParams(result)}`;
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
  if (!query) {
    hide($('#refinementPreview'));
    return;
  }
  const options = getRefinementOptions();
  const hasPreviewOption =
    options.spell_correction ||
    options.enable_wordnet ||
    options.enable_embedding ||
    options.enable_prf;
  if (state.searchMode !== 'enhanced' && !hasPreviewOption) {
    hide($('#refinementPreview'));
    return;
  }
  try {
    const data = await api('/api/refine', {
      method: 'POST',
      body: JSON.stringify({
        query,
        search_mode: state.searchMode,
        refinement: getRefinementOptions(),
      }),
    });
    $('#originalQuery').textContent = data.original;
    $('#refinedQuery').textContent = data.refined || data.trace?.final || data.original;
    if (data.trace) renderRefinementTrace(data.trace);
    else hide($('#refinementTrace'));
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
    toast('Could not build index. Click Build Index and try again.', 'error');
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

    if (shouldShowRefinement(data.refinement)) {
      $('#originalQuery').textContent = data.refinement.original;
      $('#refinedQuery').textContent = data.refinement.refined;
      if (data.refinement.trace) renderRefinementTrace(data.refinement.trace);
      else hide($('#refinementTrace'));
      show($('#refinementPreview'));
    } else {
      hide($('#refinementPreview'));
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
  const hybridNote = data.hybrid
    ? ` · ${data.hybrid.mode}${data.hybrid.mode === 'parallel' ? ` · ${data.hybrid.fusion_strategy}` : ` · pool×${data.hybrid.candidate_factor}`}`
    : '';
  const sourceNote = ` · ${formatDatasetLabel(data.dataset)}`;
  $('#resultsCount').textContent =
    `${data.total} result${data.total !== 1 ? 's' : ''} · ${modelLabel}${hybridNote}${sourceNote}`;
  const list = $('#resultsList');
  list.innerHTML = '';

  data.results.forEach((r) => {
    const card = document.createElement('article');
    card.className = 'result-card';
    card.innerHTML = `
      <div class="result-top">
        <div class="result-left">
          <span class="rank-badge">Rank #${r.rank}</span>
          <h3 class="result-title">${escapeHtml(r.title || r.doc_label || r.doc_id)}</h3>
          <div class="result-meta">
            <span>Doc: <strong>${escapeHtml(r.doc_label || (r.doc_number != null ? 'Doc #' + r.doc_number : r.doc_id))}</strong></span>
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
  $('#modalTitle').textContent = result.title || result.doc_label || result.doc_id;
  $('#modalMeta').innerHTML = `
    <span>Rank #${result.rank}</span>
    <span>Doc: ${escapeHtml(result.doc_label || (result.doc_number != null ? 'Doc #' + result.doc_number : result.doc_id))}</span>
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
