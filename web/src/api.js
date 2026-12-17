const KEY = 'tanyadokumen.session';

export function sessionId() {
  let id = localStorage.getItem(KEY);
  if (!id || !/^[A-Za-z0-9-]{16,64}$/.test(id)) {
    id = crypto.randomUUID();
    localStorage.setItem(KEY, id);
  }
  return id;
}

async function call(path, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: { 'X-Session': sessionId(), ...(options.headers || {}) },
  });
  if (res.status === 204) return null;
  let body = null;
  try { body = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) {
    const detail = body?.error ?? body?.detail;
    const message = typeof detail === 'string' ? detail : res.status === 422 ? 'Please check your question.' : `Something went wrong (HTTP ${res.status}).`;
    throw new Error(message);
  }
  return body;
}

export const api = {
  config: () => call('/api/config'),
  documents: () => call('/api/documents').then((b) => b.documents),
  upload: (file) => {
    const form = new FormData();
    form.append('file', file);
    return call('/api/documents', { method: 'POST', body: form });
  },
  remove: (id) => call(`/api/documents/${id}`, { method: 'DELETE' }),
  ask: (question, documentIds) => call('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, document_ids: documentIds }),
  }),
};
