# TanyaDokumen

[![CI](https://github.com/danial-labs-projects/tanyadokumen/actions/workflows/ci.yml/badge.svg)](https://github.com/danial-labs-projects/tanyadokumen/actions/workflows/ci.yml)

Ask a PDF a question in Bahasa Malaysia or English. You get a short answer in your language, and every claim points to the page it came from. If the document doesn't cover the question, it says so instead of guessing.

**Live demo: [tanyadokumen.daniallabs.com](https://tanyadokumen.daniallabs.com)**

![TanyaDokumen answering a Malay question about annual leave in Malay, citing page 63 of the Employment Act 1955](docs/overview.jpg)

The demo comes with two Malaysian laws: the **Employment Act 1955** in English and the **Personal Data Protection Act 2010 (Akta 709)** in Malay. Ask *"Berapa hari cuti tahunan untuk pekerja?"* and the answer comes from the English act. You can also upload your own PDF. Only your browser session can see it, and it is deleted after 24 hours.

## How it works

```mermaid
flowchart LR
  PDF[PDF] --> Split[Split into ~480 character<br/>passages, page by page]
  Split --> Embed[Multilingual MiniLM<br/>on the server CPU]
  Embed --> PG[(PostgreSQL<br/>pgvector HNSW)]
  Q[Question in BM or English] --> Expand[The LLM rewrites it<br/>in English and Malay]
  Expand --> Search[Vector search<br/>in the chosen documents]
  PG --> Search
  Search -->|best score below 0.45| No[Say the documents<br/>don't cover it]
  Search -->|6 passages + neighbours| Answer[The LLM answers only<br/>from the passages, citing each source]
  Answer --> Check[Drop citations that<br/>don't match a passage]
```

1. **Ingest.** `pypdf` reads each page. The text is cleaned and split into overlapping passages that never cross a page, so every passage has exactly one page number to cite.
2. **Embed.** [`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) runs through ONNX Runtime (`fastembed`) on the server. Malay and English land in the same vector space, and search costs nothing per query.
3. **Search.** The question and its English and Malay rewrites are embedded. PostgreSQL with pgvector finds the closest passages in the documents the user ticked.
4. **Answer.** The top passages, each with its neighbouring text, go to the LLM with strict rules: use only these sources, cite `[n]` after each claim, reply in the question's language, or reply `NOT_FOUND`.
5. **Check.** Citations pointing to sources that don't exist are removed before the answer is shown. The sources panel shows every passage, its page and its match score.

## Things the documents taught me

| What I found | What I did |
| --- | --- |
| The multilingual model only reads about 128 tokens of each passage. Longer chunks were silently cut off. | Passages of about 480 characters. The model also gets the passage before and after on the same page, so it sees whole sentences. |
| Cross-language search works for general wording, but misses specific terms. *"Cuti bersalin"* did not find the *"maternity leave"* section. | The LLM rewrites each question in both languages first. All three queries are searched and the best score per passage is kept. |
| Unrelated questions score below 0.30. Real matches score 0.60 to 0.90. | Below 0.45 the app answers "not in these documents" and never calls the model. That is honest and costs nothing. |
| The Akta 709 PDF contains the Malay text and the English translation in one file. | Fine for search, since both languages share one space. The page number still points to the right half. |
| pgvector filters by document after the HNSW scan, so a filtered search could return fewer than 6 rows. | `hnsw.iterative_scan = relaxed_order` keeps scanning until it has enough rows from the chosen documents. |
| Models sometimes cite a source number that doesn't exist. | Citations are checked against the sources that were sent. Unknown numbers are removed, and the passages that were really cited are highlighted. |
| Behind a proxy, the client can put anything in the left side of `X-Forwarded-For`. | Rate limits use the right-most address, which is the one Coolify's proxy added. |

Indexing both sample laws (318 pages, 1,326 passages) takes about 46 seconds on a laptop CPU.

## Limits on the public demo

The AI costs money per question, so the demo is fenced:

- PDFs up to 5 MB and 80 pages, at most 3 per session, deleted after 24 hours
- 5 uploads and 30 questions per IP address per day, and 1,000 questions per day in total
- Scanned PDFs without selectable text are refused with a clear message

All of these are environment variables (see below).

## Stack

| Part | Tools |
| --- | --- |
| API | Python 3.12, FastAPI, pypdf, httpx |
| Search | PostgreSQL 17, pgvector (HNSW, cosine), fastembed (ONNX) |
| Answers | GPT-OSS 120B on Groq (OpenAI-compatible API) or Google Gemini, behind small REST clients that are easy to swap or fake |
| Web | React 19, Vite |
| Run | Docker multi-stage build, Docker Compose, Coolify on my own VPS |
| Checks | pytest (unit, API and real pgvector tests), GitHub Actions |

## Run it

With Docker:

```bash
GROQ_API_KEY=your-key docker compose -f docker-compose.yml -f docker-compose.local.yml up --build
# open http://localhost:8000
```

Without Docker, using an in-memory store instead of PostgreSQL:

```bash
cd api
pip install -r requirements.txt -r requirements-dev.txt
cd ../web && npm install && npm run build && cd ../api
WEB_DIR=../web/dist GROQ_API_KEY=your-key uvicorn app.main:build --factory --port 8000
```

Without an AI key the app still runs. It shows the matching passages instead of an answer.

### Settings

| Variable | Default | |
| --- | --- | --- |
| `DATABASE_URL` | none (in-memory) | PostgreSQL with the `vector` extension available |
| `GROQ_API_KEY` | none | Turns on AI answers and query rewriting through Groq (used first when set) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Any Groq chat model. If the key cannot use it, the app picks the best model it can at startup and logs the choice |
| `GEMINI_API_KEY` | none | Use Google Gemini instead, when no Groq key is set |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Any Gemini model that supports `generateContent` |
| `MAX_UPLOAD_MB` / `MAX_PAGES` | `5` / `80` | Upload size limits |
| `MAX_UPLOADS_PER_SESSION` | `3` | Documents one session can keep |
| `UPLOAD_TTL_HOURS` | `24` | When uploads are deleted |
| `QUESTIONS_PER_IP_PER_DAY` / `UPLOADS_PER_IP_PER_DAY` | `30` / `5` | Per-visitor limits |
| `QUESTIONS_PER_DAY` | `1000` | Limit for everyone together |
| `SEED_SAMPLES` | `true` | Index the two sample laws on start |
| `EMBED_THREADS` | all cores | CPU threads for embedding |

## API

| Method | Path | |
| --- | --- | --- |
| `GET` | `/api/health` | Status, sample loading state, document and passage counts |
| `GET` | `/api/documents` | Sample documents plus the caller's own uploads (`X-Session` header) |
| `POST` | `/api/documents` | Upload a PDF (multipart `file`, needs `X-Session`) |
| `DELETE` | `/api/documents/{id}` | Delete your own upload |
| `POST` | `/api/ask` | `{ "question": "...", "document_ids": ["..."] }` returns the answer, language and sources |

Interactive docs are at `/api/docs`.

## Tests

```bash
cd api && python -m pytest
```

There are 66 tests covering PDF reading and chunking, the store, retrieval and citation checks, the Groq and Gemini clients (against a mocked HTTP transport), and the HTTP API with its privacy rules and limits. The 8 store tests run twice: against the in-memory store, and against real PostgreSQL with pgvector when `TEST_DATABASE_URL` is set, as it is in CI.

## Layout

```
api/app/     FastAPI app: pdf, embed, store, rag, llm, ingest, main
api/tests/   pytest suite and a tiny PDF writer for fixtures
api/samples/ copies of the two sample laws
web/src/     React interface
Dockerfile   web build + Python image with the model baked in
```

## Credits

- Sample documents: the Employment Act 1955 (Act 265), updated text from the [Labour Department of Peninsular Malaysia](https://jtksm.mohr.gov.my), and the Personal Data Protection Act 2010 (Act 709) as published by a Malaysian government agency. Copies are kept in `api/samples`, so the app does not depend on government sites being reachable from the server. Each source link in the app points to the original site. Answers are not legal advice.
- Embedding model by [sentence-transformers](https://www.sbert.net), served with [fastembed](https://github.com/qdrant/fastembed).

Built by [DANIAL LABS](https://daniallabs.com). MIT licence.
