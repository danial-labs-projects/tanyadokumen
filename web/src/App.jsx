import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api } from './api.js';
import AnswerText from './Answer.jsx';

const REPO_URL = 'https://github.com/danial-labs-projects/tanyadokumen';
const MAX_QUESTION = 500;

const SUGGESTIONS = [
  { q: 'Berapa hari cuti tahunan untuk pekerja yang baru setahun bekerja?', note: 'BM question, English law' },
  { q: 'Can a company send my personal data to another country?', note: 'English question, Malay law' },
  { q: 'How many hours can an employee work in one week?', note: 'Employment Act' },
  { q: 'Apakah hak saya untuk mengakses data peribadi saya?', note: 'Akta 709' },
  { q: 'Who won the 2022 World Cup?', note: 'Off topic: it should say no' },
];

const Icon = ({ d, size = 16, stroke = 2 }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={stroke} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d={d} />
  </svg>
);
const I = {
  doc: 'M6 2h9l5 5v15H6zM14 2v6h6',
  upload: 'M12 16V4M7 9l5-5 5 5M4 20h16',
  send: 'M4 12l16-8-6 16-2.5-6.5z',
  trash: 'M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13',
  link: 'M14 4h6v6M20 4l-9 9M18 14v6H4V6h6',
  check: 'M20 6L9 17l-5-5',
  chat: 'M21 12a8.5 8.5 0 01-12.4 7.6L3 21l1.4-5.6A8.5 8.5 0 1121 12z',
};

function hoursLeft(iso) {
  const h = Math.max(0, Math.round((new Date(iso).getTime() - Date.now()) / 36e5));
  return h <= 1 ? 'Deleted within the hour' : `Deleted in ${h}h`;
}

function pct(score) {
  return `${Math.round(score * 100)}%`;
}

export default function App() {
  const [config, setConfig] = useState(null);
  const [docs, setDocs] = useState([]);
  const [selected, setSelected] = useState(() => new Set());
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState('');
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(null);
  const [uploadError, setUploadError] = useState('');
  const [focus, setFocus] = useState({ msg: null, n: null });
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef(null);
  const chatEnd = useRef(null);
  const known = useRef(new Set());

  const loadDocs = useCallback(async () => {
    const list = await api.documents();
    setDocs(list);
    setSelected((prev) => {
      const next = new Set([...prev].filter((id) => list.some((d) => d.id === id)));
      for (const d of list) if (!known.current.has(d.id)) next.add(d.id);
      known.current = new Set(list.map((d) => d.id));
      return next;
    });
    return list;
  }, []);

  useEffect(() => {
    let timer;
    const boot = async () => {
      try {
        const [cfg, list] = await Promise.all([api.config(), loadDocs()]);
        setConfig(cfg);
        if (cfg.samples === 'loading' || (!list.length && cfg.samples !== 'failed')) timer = setTimeout(boot, 5000);
      } catch {
        timer = setTimeout(boot, 5000);
      }
    };
    boot();
    return () => clearTimeout(timer);
  }, [loadDocs]);

  useEffect(() => { chatEnd.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }); }, [messages]);

  // A link like ?q=... asks that question once the documents are ready.
  const askedFromUrl = useRef(false);
  useEffect(() => {
    if (askedFromUrl.current || !selected.size) return;
    const q = new URLSearchParams(window.location.search).get('q');
    if (!q) return;
    askedFromUrl.current = true;
    ask(q.slice(0, MAX_QUESTION));
  });

  const selectedDocs = docs.filter((d) => selected.has(d.id));
  const ownCount = docs.filter((d) => !d.sample).length;
  const maxOwn = config?.max_uploads_per_session ?? 3;

  const toggle = (id) => setSelected((prev) => {
    const next = new Set(prev);
    if (next.has(id)) next.delete(id); else next.add(id);
    return next;
  });

  const uploadFile = async (file) => {
    if (!file) return;
    setUploadError('');
    if (!/\.pdf$/i.test(file.name) && file.type !== 'application/pdf') { setUploadError('Only PDF files can be added.'); return; }
    const limit = (config?.max_upload_mb ?? 5) * 1024 * 1024;
    if (file.size > limit) { setUploadError(`That file is over ${config?.max_upload_mb ?? 5} MB.`); return; }
    setUploading(file.name);
    try {
      await api.upload(file);
      await loadDocs();
    } catch (e) {
      setUploadError(e.message);
    } finally {
      setUploading(null);
    }
  };

  const removeDoc = async (id) => {
    try { await api.remove(id); } catch { /* already gone */ }
    await loadDocs();
  };

  const ask = async (text) => {
    const q = (text ?? question).trim();
    if (q.length < 2 || busy || !selectedDocs.length) return;
    setQuestion('');
    setBusy(true);
    const url = new URL(window.location.href);
    url.searchParams.set('q', q);
    window.history.replaceState(null, '', url);
    const titles = selectedDocs.map((d) => d.title);
    setMessages((m) => [...m, { role: 'user', text: q, titles }, { role: 'bot', pending: true }]);
    try {
      const data = await api.ask(q, selectedDocs.map((d) => d.id));
      setMessages((m) => {
        const next = [...m.slice(0, -1), { role: 'bot', data }];
        const firstCited = data.sources.find((s) => s.cited)?.n ?? (data.sources.length ? 1 : null);
        setFocus({ msg: next.length - 1, n: firstCited });
        return next;
      });
    } catch (e) {
      setMessages((m) => [...m.slice(0, -1), { role: 'bot', error: e.message }]);
    } finally {
      setBusy(false);
    }
  };

  const focusMsg = focus.msg != null ? messages[focus.msg] : null;
  const sources = focusMsg?.data?.sources ?? [];
  const focusQueries = focusMsg?.data?.queries ?? [];

  const onCite = (msgIndex, n) => {
    setFocus({ msg: msgIndex, n });
    requestAnimationFrame(() => {
      document.getElementById(`src-${n}`)?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });
  };

  const placeholder = useMemo(() => (
    selectedDocs.length ? 'Ask in BM or English…' : 'Pick at least one document first'
  ), [selectedDocs.length]);

  return (
    <div className="app">
      {/* Documents */}
      <aside className="docs" aria-label="Documents">
        <header className="brand">
          <span className="logo" aria-hidden="true"><Icon d={I.chat} size={20} stroke={2.2} /></span>
          <div>
            <h1>TanyaDokumen</h1>
            <p>Ask documents in BM or English. Every answer cites its page.</p>
          </div>
        </header>

        <div
          className={`drop${dragging ? ' over' : ''}${uploading ? ' working' : ''}`}
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => { e.preventDefault(); setDragging(false); uploadFile(e.dataTransfer.files?.[0]); }}
        >
          {uploading ? (
            <p role="status"><span className="spin" aria-hidden="true" />Reading and indexing <b>{uploading}</b>…</p>
          ) : (
            <>
              <button type="button" className="btn" onClick={() => fileInput.current?.click()} disabled={ownCount >= maxOwn}>
                <Icon d={I.upload} />Add a PDF
              </button>
              <p>{ownCount >= maxOwn
                ? `You have ${maxOwn} documents. Remove one to add another.`
                : `or drop it here. Up to ${config?.max_upload_mb ?? 5} MB and ${config?.max_pages ?? 80} pages, private to you, deleted after ${config?.upload_ttl_hours ?? 24} hours.`}</p>
            </>
          )}
          <input ref={fileInput} type="file" accept="application/pdf,.pdf" hidden onChange={(e) => { uploadFile(e.target.files?.[0]); e.target.value = ''; }} />
        </div>
        {uploadError && <p className="err" role="alert">{uploadError}</p>}

        <div className="doc-head">
          <h2>Documents</h2>
          <span>{selectedDocs.length} of {docs.length} selected</span>
        </div>
        <ul className="doc-list">
          {!docs.length && (
            <li className="doc-empty">
              {config?.samples === 'failed' ? 'The sample documents could not be downloaded. Add a PDF to start.' : <><span className="spin" aria-hidden="true" />Preparing the sample documents…</>}
            </li>
          )}
          {docs.map((d) => (
            <li key={d.id} className={`doc${selected.has(d.id) ? ' on' : ''}`}>
              <label>
                <input type="checkbox" checked={selected.has(d.id)} onChange={() => toggle(d.id)} />
                <span className="box" aria-hidden="true"><Icon d={I.check} size={12} stroke={3} /></span>
                <span className="pdf" aria-hidden="true">PDF</span>
                <span className="doc-text">
                  <b>{d.title}</b>
                  <small>{d.pages} pages · {d.chunks} passages · {d.sample ? 'Sample' : hoursLeft(d.expires_at)}</small>
                </span>
              </label>
              {d.sample && d.source_url && (
                <a className="icon-btn" href={d.source_url} target="_blank" rel="noreferrer" title="Original PDF"><Icon d={I.link} size={15} /><span className="sr-only">Open the original PDF</span></a>
              )}
              {!d.sample && (
                <button type="button" className="icon-btn" onClick={() => removeDoc(d.id)} title="Delete now"><Icon d={I.trash} size={15} /><span className="sr-only">Delete {d.title}</span></button>
              )}
            </li>
          ))}
        </ul>

        <footer className="foot">
          <p>PDF → passages → multilingual embeddings in <b>pgvector</b> → Gemini answers only from the passages it is given.</p>
          <p><a href={REPO_URL} target="_blank" rel="noreferrer">Source on GitHub</a> · Built by <a href="https://daniallabs.com" target="_blank" rel="noreferrer">DANIAL LABS</a></p>
        </footer>
      </aside>

      {/* Chat */}
      <main className="chat">
        <header className="chat-head">
          <h2>Tanya</h2>
          <span>Searching {selectedDocs.length} {selectedDocs.length === 1 ? 'document' : 'documents'}</span>
          {config && !config.ai && <span className="tag warn">AI off: passages only</span>}
        </header>

        <div className="thread" aria-live="polite">
          {!messages.length && (
            <div className="intro">
              <h3>Ask the law, get the page.</h3>
              <p>Two Malaysian laws are loaded: the Employment Act 1955 in English and the Personal Data Protection Act 2010 in Malay. Ask in either language. The answer comes back in yours, with the pages it used.</p>
              <ul className="suggest">
                {SUGGESTIONS.map((s) => (
                  <li key={s.q}>
                    <button type="button" onClick={() => ask(s.q)} disabled={busy || !selectedDocs.length}>
                      <span>{s.q}</span><small>{s.note}</small>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {messages.map((m, i) => (
            m.role === 'user' ? (
              <div key={i} className="msg user"><p>{m.text}</p></div>
            ) : (
              <div key={i} className={`msg bot${focus.msg === i ? ' focused' : ''}`}>
                <span className="who" aria-hidden="true"><Icon d={I.chat} size={14} stroke={2.4} /></span>
                <div className="bubble">
                  {m.pending && <p className="thinking"><span className="dots" aria-hidden="true"><i /><i /><i /></span>Searching the documents…</p>}
                  {m.error && <p className="err">{m.error}</p>}
                  {m.data && (
                    <>
                      <div className={`answer${m.data.found ? '' : ' miss'}`}>
                        <AnswerText text={m.data.answer} active={focus.msg === i ? focus.n : null} onCite={(n) => onCite(i, n)} />
                      </div>
                      {m.data.sources.length > 0 && (
                        <div className="refs">
                          {m.data.sources.filter((s) => s.cited || !m.data.sources.some((x) => x.cited)).map((s) => (
                            <button key={s.n} type="button" className={`ref${focus.msg === i && focus.n === s.n ? ' on' : ''}`} onClick={() => onCite(i, s.n)}>
                              <b>{s.n}</b>{s.title}, p. {s.page}
                            </button>
                          ))}
                        </div>
                      )}
                      <p className="meta">
                        {m.data.language === 'ms' ? 'Replied in BM' : 'Replied in English'}
                        {m.data.mode === 'none' && ' · no passage was close enough, so the AI was not asked'}
                      </p>
                      {/* Sources inline for small screens */}
                      {m.data.sources.length > 0 && (
                        <details className="inline-sources">
                          <summary>Show the {m.data.sources.length} passages</summary>
                          {m.data.sources.map((s) => <SourceCard key={s.n} s={s} />)}
                        </details>
                      )}
                    </>
                  )}
                </div>
              </div>
            )
          ))}
          <div ref={chatEnd} />
        </div>

        <form className="composer" onSubmit={(e) => { e.preventDefault(); ask(); }}>
          <label className="sr-only" htmlFor="q">Your question</label>
          <textarea
            id="q"
            rows={1}
            maxLength={MAX_QUESTION}
            value={question}
            placeholder={placeholder}
            disabled={!selectedDocs.length}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask(); } }}
          />
          <button type="submit" className="send" disabled={busy || question.trim().length < 2 || !selectedDocs.length} aria-label="Ask">
            <Icon d={I.send} size={18} />
          </button>
        </form>
        <p className="limit">Answers can be wrong. Check the cited page before relying on one. {config ? `Demo limit: ${config.questions_per_day} questions a day.` : ''}</p>
      </main>

      {/* Sources */}
      <aside className="sources" aria-label="Sources">
        <div className="src-head">
          <h2>Sources</h2>
          {sources.length > 0 && <span>{sources.filter((s) => s.cited).length} cited · {sources.length} found</span>}
        </div>
        {!sources.length && (
          <div className="src-empty">
            <p>The passages behind each answer show up here, with the page they came from and how closely they match your question.</p>
            <ol className="how">
              <li><span><b>Split</b> each PDF into short passages, page by page</span></li>
              <li><span><b>Embed</b> them with a multilingual model, so BM and English meet in one space</span></li>
              <li><span><b>Search</b> pgvector with your question, rewritten in both languages</span></li>
              <li><span><b>Answer</b> from the best passages only, or say the documents don't cover it</span></li>
            </ol>
          </div>
        )}
        {focusQueries.length > 1 && (
          <div className="queries">
            <span>Searched for</span>
            {focusQueries.map((q) => <code key={q}>{q}</code>)}
          </div>
        )}
        <div className="src-list">
          {sources.map((s) => <SourceCard key={s.n} s={s} active={focus.n === s.n} onClick={() => setFocus((f) => ({ ...f, n: s.n }))} />)}
        </div>
      </aside>
    </div>
  );
}

function SourceCard({ s, active, onClick }) {
  return (
    <article id={onClick ? `src-${s.n}` : undefined} className={`src${active ? ' on' : ''}${s.cited ? ' cited' : ''}`} onClick={onClick}>
      <header>
        <b className="n">{s.n}</b>
        <span className="t">{s.title}</span>
        <span className="p">p. {s.page}</span>
      </header>
      <div className="bar" aria-label={`Match ${pct(s.score)}`}><i style={{ width: pct(Math.max(0, Math.min(1, s.score))) }} /><small>{pct(s.score)} match{s.cited ? ' · cited' : ''}</small></div>
      <p>…{s.text}…</p>
    </article>
  );
}
