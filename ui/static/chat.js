const $ = (sel) => document.querySelector(sel);

const state = {
  sessionId: null,
  sending: false,
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  const text = await response.text();
  let data;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!response.ok) {
    throw new Error(data.detail || data.message || `Request failed (${response.status})`);
  }
  return data;
}

function toast(message, type = 'info') {
  const container = $('#toastContainer');
  const el = document.createElement('div');
  el.className = `toast toast-${type}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

function toggleTheme() {
  const html = document.documentElement;
  const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  html.setAttribute('data-theme', next);
  localStorage.setItem('theme', next);
}

function appendMessage(role, content) {
  const welcome = $('.chat-welcome');
  if (welcome) welcome.remove();

  const history = $('#chatHistory');
  const node = document.createElement('div');
  node.className = `chat-message ${role}`;
  node.innerHTML = `
    <div class="chat-message-role">${role === 'user' ? 'You' : 'Assistant'}</div>
    <div class="chat-message-body"></div>
  `;
  node.querySelector('.chat-message-body').textContent = content;
  history.appendChild(node);
  history.scrollTop = history.scrollHeight;
  return node.querySelector('.chat-message-body');
}

const LOADER_LABELS = [
  'Searching documents',
  'Building context',
  'Generating answer',
];

function setComposerLoading(active) {
  const sendBtn = $('#sendBtn');
  const input = $('#chatInput');
  if (!sendBtn) return;
  sendBtn.disabled = active;
  sendBtn.classList.toggle('is-loading', active);
  if (input) input.disabled = active;
}

function showSourcesLoading() {
  const panel = $('#sourcesPanel');
  if (!panel) return;
  panel.innerHTML = `
    <div class="sources-loading" aria-live="polite">
      <div class="sources-loading-bar"></div>
      <p>Retrieving sources…</p>
    </div>
  `;
}

function showAssistantLoading() {
  const welcome = $('.chat-welcome');
  if (welcome) welcome.remove();

  const history = $('#chatHistory');
  const node = document.createElement('div');
  node.className = 'chat-message assistant chat-message-loading';
  node.id = 'assistantLoading';
  node.innerHTML = `
    <div class="chat-message-role">Assistant</div>
    <div class="chat-message-body">
      <div class="assistant-loader" aria-live="polite" aria-busy="true">
        <div class="assistant-loader-orbit" aria-hidden="true">
          <span class="assistant-loader-ring"></span>
          <span class="assistant-loader-dot"></span>
          <span class="assistant-loader-dot"></span>
          <span class="assistant-loader-dot"></span>
        </div>
        <div class="assistant-loader-copy">
          <span class="assistant-loader-label">Searching documents</span>
          <span class="assistant-loader-hint">This may take a moment while the retriever and LLM run</span>
        </div>
      </div>
    </div>
  `;
  history.appendChild(node);
  history.scrollTop = history.scrollHeight;

  const labelEl = node.querySelector('.assistant-loader-label');
  let step = 0;
  node._loaderInterval = window.setInterval(() => {
    if (!document.getElementById('assistantLoading')) return;
    step = (step + 1) % LOADER_LABELS.length;
    labelEl.textContent = LOADER_LABELS[step];
  }, 2400);

  return node;
}

function clearAssistantLoadingTimer(node) {
  if (node?._loaderInterval) {
    window.clearInterval(node._loaderInterval);
    node._loaderInterval = null;
  }
}

function promoteLoadingToAssistant(loadingNode) {
  if (!loadingNode) return appendMessage('assistant', '');

  clearAssistantLoadingTimer(loadingNode);
  loadingNode.classList.remove('chat-message-loading');
  loadingNode.removeAttribute('id');

  const body = loadingNode.querySelector('.chat-message-body');
  body.innerHTML = '';
  body.classList.add('chat-message-streaming');
  $('#chatHistory').scrollTop = $('#chatHistory').scrollHeight;
  return body;
}

function removeAssistantLoading() {
  const node = document.getElementById('assistantLoading');
  if (!node) return;
  clearAssistantLoadingTimer(node);
  node.remove();
}

function scrollChatToBottom() {
  const history = $('#chatHistory');
  if (history) history.scrollTop = history.scrollHeight;
}

function renderSources(data) {
  const panel = $('#sourcesPanel');
  const sources = data.sources || [];
  const docs = data.retrieved_documents || [];

  if (!sources.length && !docs.length) {
    panel.innerHTML = '<p class="muted">No sources for this turn.</p>';
    return;
  }

  let html = '';
  if (sources.length) {
    html += '<h3>Citations</h3>';
    html += sources.map((s) => `
      <div class="source-card">
        <strong>${escapeHtml(s.title || s.doc_label || s.doc_id)}</strong>
        <div class="source-meta">${escapeHtml(s.doc_label || (s.doc_number != null ? 'Doc #' + s.doc_number : s.doc_id))} · score=${Number(s.score).toFixed(4)} · rank=${s.rank || '—'}</div>
        <div>${escapeHtml(s.snippet || '')}</div>
      </div>
    `).join('');
  }

  if (docs.length) {
    html += '<h3>Retrieved Documents</h3>';
    html += docs.map((d) => `
      <div class="retrieved-card">
        <strong>${escapeHtml(d.title || d.doc_label || d.doc_id)}</strong>
        <div class="source-meta">${escapeHtml(d.doc_label || (d.doc_number != null ? 'Doc #' + d.doc_number : d.doc_id))} · score=${Number(d.score).toFixed(4)} · rank=${d.rank}</div>
        <div>${escapeHtml(d.snippet || d.snippet_plain || '')}</div>
      </div>
    `).join('');
  }

  panel.innerHTML = html;
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

async function ensureSession() {
  if (state.sessionId) return state.sessionId;
  const data = await api('/api/rag/sessions', {
    method: 'POST',
    body: JSON.stringify({
      retriever_model: $('#ragRetriever').value,
    }),
  });
  state.sessionId = data.session_id;
  return state.sessionId;
}

function syncRetrievalModeUi() {
  const mode = $('#ragRetrievalMode')?.value || 'chunk';
  const docGroup = $('#documentRetrieverGroup');
  if (docGroup) docGroup.hidden = mode !== 'document';
  const label = $('#ragModelLabel');
  if (label) {
    label.textContent = mode === 'chunk'
      ? 'Chunk'
      : ($('#ragRetriever')?.value || 'tfidf').toUpperCase();
  }
}

async function buildRagChunkIndex() {
  const btn = $('#buildRagIndexBtn');
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Building…';
  }
  try {
    const data = await api('/api/rag/index', {
      method: 'POST',
      body: JSON.stringify({ force_rebuild: false }),
    });
    toast(`RAG chunk index ready (${data.chunk_count} chunks)`, 'success');
    await refreshStatus();
  } catch (err) {
    toast(err.message, 'error');
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Build RAG Chunk Index';
    }
  }
}

async function refreshStatus() {
  try {
    const [status, rag] = await Promise.all([
      api('/api/status'),
      api('/api/rag/config'),
    ]);
    $('#ragIndexStatus').textContent = status.indexed
      ? `${status.doc_count?.toLocaleString?.() || status.doc_count} docs`
      : 'Not built — build index on main page';
    if (rag.retrieval_mode && $('#ragRetrievalMode')) {
      $('#ragRetrievalMode').value = rag.retrieval_mode;
    }
    syncRetrievalModeUi();

    const chunkMeta = $('#ragChunkMeta');
    const chunkStatus = $('#ragChunkStatus');
    if (rag.rag_chunk_index_ready) {
      const count = rag.rag_chunk_count?.toLocaleString?.() || rag.rag_chunk_count;
      if (chunkMeta) chunkMeta.textContent = `Chunk index: ready (${count} chunks, ${rag.vector_store} store)`;
      if (chunkStatus) chunkStatus.textContent = `${count} chunks`;
    } else {
      if (chunkMeta) chunkMeta.textContent = 'Chunk index: not built — click Build RAG Chunk Index';
      if (chunkStatus) chunkStatus.textContent = 'Not built';
    }

    if (status.indexed && status.model) {
      $('#ragRetriever').value = status.model;
    }
    syncRetrievalModeUi();
    if (rag.available_retrievers?.length) {
      const select = $('#ragRetriever');
      if (select) {
        for (const option of select.options) {
          option.disabled = !rag.available_retrievers.includes(option.value);
        }
      }
    }

    const ollamaEl = $('#ollamaStatus');
    if (ollamaEl) {
      if (rag.ollama_available) {
        ollamaEl.textContent = `LLM: Ollama ready (${rag.model}) — real answers enabled`;
      } else {
        ollamaEl.textContent =
          `LLM: Ollama not reachable at ${rag.ollama_base_url}. Run: ollama serve && ollama pull ${rag.model}`;
      }
    }

    if (!rag.indexed) {
      toast('Build an index on the Standard Search page before using RAG.', 'error');
    }
  } catch (err) {
    $('#ragIndexStatus').textContent = 'Unavailable';
  }
}

async function newChat() {
  const data = await api('/api/rag/sessions', {
    method: 'POST',
    body: JSON.stringify({ retriever_model: $('#ragRetriever').value }),
  });
  state.sessionId = data.session_id;
  $('#chatHistory').innerHTML = `
    <div class="chat-welcome">
      <h1>New conversation</h1>
      <p>Session ${state.sessionId.slice(0, 8)}…</p>
    </div>
  `;
  $('#sourcesPanel').innerHTML = '<p class="muted">Citations and retrieved documents appear here after each answer.</p>';
}

async function clearChat() {
  if (!state.sessionId) {
    await ensureSession();
  }
  await api(`/api/rag/sessions/${encodeURIComponent(state.sessionId)}`, { method: 'DELETE' });
  $('#chatHistory').innerHTML = `
    <div class="chat-welcome">
      <h1>Chat cleared</h1>
      <p>Ask a new question to continue.</p>
    </div>
  `;
}

async function sendMessage(event) {
  event.preventDefault();
  if (state.sending) return;

  const message = $('#chatInput').value.trim();
  if (!message) return;

  state.sending = true;
  setComposerLoading(true);
  appendMessage('user', message);
  $('#chatInput').value = '';
  showSourcesLoading();
  const loadingNode = showAssistantLoading();

  try {
    await ensureSession();
    const payload = {
      session_id: state.sessionId,
      message,
      retriever_model: $('#ragRetriever').value,
      retrieval_mode: $('#ragRetrievalMode')?.value || 'chunk',
      use_mock_llm: false,
      top_k: parseInt($('#ragTopK').value, 10) || 5,
      stream: $('#streamAnswers').checked,
    };

    if (payload.stream) {
      const response = await fetch('/api/rag/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        throw new Error(err.detail || 'Stream failed');
      }
      const bodyEl = promoteLoadingToAssistant(loadingNode);
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let answer = '';
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        answer += decoder.decode(value, { stream: true });
        bodyEl.textContent = answer;
        scrollChatToBottom();
      }
      bodyEl.classList.remove('chat-message-streaming');
      const meta = await api(`/api/rag/sessions/${encodeURIComponent(state.sessionId)}`);
      const last = meta.messages?.filter((m) => m.role === 'assistant').pop();
      if (last?.sources) {
        renderSources({ sources: last.sources, retrieved_documents: [] });
      }
    } else {
      const data = await api('/api/rag/chat', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
      const bodyEl = promoteLoadingToAssistant(loadingNode);
      bodyEl.textContent = data.answer;
      bodyEl.classList.remove('chat-message-streaming');
      renderSources(data);
    }
    syncRetrievalModeUi();
  } catch (err) {
    removeAssistantLoading();
    toast(err.message, 'error');
    appendMessage('assistant', `Error: ${err.message}`);
    $('#sourcesPanel').innerHTML = '<p class="muted">No sources for this turn.</p>';
  } finally {
    state.sending = false;
    setComposerLoading(false);
  }
}

document.addEventListener('DOMContentLoaded', () => {
  const savedTheme = localStorage.getItem('theme');
  if (savedTheme) document.documentElement.setAttribute('data-theme', savedTheme);

  $('#themeToggle')?.addEventListener('click', toggleTheme);
  $('#chatForm')?.addEventListener('submit', sendMessage);
  $('#newChatBtn')?.addEventListener('click', newChat);
  $('#clearChatBtn')?.addEventListener('click', clearChat);
  $('#buildRagIndexBtn')?.addEventListener('click', buildRagChunkIndex);
  $('#ragRetrievalMode')?.addEventListener('change', syncRetrievalModeUi);
  $('#ragRetriever')?.addEventListener('change', () => {
    if ($('#ragRetrievalMode')?.value === 'document') {
      $('#ragModelLabel').textContent = $('#ragRetriever').value.toUpperCase();
    }
  });

  refreshStatus();
  ensureSession().catch(() => {});
});
