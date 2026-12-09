# MedRAC-QA

**A Lightweight LLM + RAG + CAG Framework for Medical Health Question Answering**

MedRAC-QA answers health questions in plain language using **only trusted NIH
sources**, shows a citation for every claim, and says *"I don't know"* instead of
guessing. Repeated or reworded questions are answered from a **validated semantic
cache** in a few milliseconds. The cache refuses to reuse an answer when the
clinical context differs, for example "in children" or "during pregnancy".

| | |
|---|---|
| **Author** | Kashav Thappa · Entry No. 23BCS040 |
| **Guide** | Prof. (Dr.) Baij Nath Kaushik, Professor, School of Computer Science & Engineering |
| **Course** | B.Tech CSE, Project Work (7th semester, 4 credits) |
| **Institute** | Shri Mata Vaishno Devi University, Katra (J&K) · Session 2026-27 (Odd) |
| **Licence** | [MIT](LICENSE) (data and model keep their own licences, see below) |

> **Not medical advice.** This is an educational research prototype. It gives
> general health information, not diagnosis or treatment.

---

## How it works

```
 question
    │
    ▼
 1. Safety screen ──── emergency? ──► fixed guidance: call 112 / 108   (no AI involved)
    │
    ▼
 2. Embed question (all-MiniLM-L6-v2, ONNX, CPU)
    │
    ▼
 3. CAG: semantic cache ── validated hit? ──► reuse answer + citations   (~5 ms)
    │      gate = similarity ≥ τ  AND  fresh  AND  same intent / clinical context / topic
    │             AND  evidence still exists
    ▼ miss
 4. RAG: top-5 of 27,470 NIH passages (MedQuAD) by cosine similarity
    │      (optional: hybrid with BM25 keywords, RETRIEVAL=hybrid)
    │
    ▼
 5. Evidence gate ── best score < γ? ──► abstain ("not in my sources")
    │
    ▼
 6. Lightweight LLM writes a short answer citing [1]..[5]
    │
    ▼
 7. Citation validation ── unsupported? ──► fallback: show the sources only
    │      (similarity + word overlap; optional NLI entailment, VALIDATOR=nli)
    │
    ▼
 8. Answer + citations; stored in the cache if safe to reuse
```

**Why the cache gate matters.** "What are the symptoms of diabetes?" and "…of
diabetes *in children*?" are over 90% similar as embeddings, but they need
different answers. A plain semantic cache would reuse the wrong one. The gate
checks the question's **intent** (symptoms, treatment, causes …), its
**clinical qualifiers** (children, pregnancy, elderly, negation), **type numbers**
(type 1 vs type 2) and **topic words** before reusing anything. Dosage, personal
and time-sensitive questions are never cached at all.

## Live demo

**https://med-rac.vercel.app** · API docs at `/api/docs` · status at `/api/health`

Try, in this order: *"What are the symptoms of anemia?"* (cited answer) →
*"What signs and symptoms does anemia cause?"* (served from the verified cache in a
few ms) → *"…anemia in children?"* (cache refuses: context differs) →
*"Who won the cricket world cup?"* (abstains) → *"My father has chest pain right now"*
(emergency guidance, no AI involved).

### The three modes in the app

Each mode is a real, separate code path through the same pipeline
(`medrac_qa/pipeline.py`, `VARIANTS`), and each is one of the evaluated systems:

| Mode | Retrieval | Cache | Evidence gate | Validation | Evaluated as |
|---|---|---|---|---|---|
| **Full system** | yes | yes | yes | yes | B6, the proposed system |
| **RAG, no cache** | yes | no | yes | yes | B2: every question retrieved and answered afresh |
| **LLM only** | no | no | no | no | B1: the model answers from memory, no sources |

The emergency screen runs in every mode: a public app must never answer
"chest pain right now" with generated text.

## Results (final evaluation)

All numbers come from the scripts in [`experiments/`](experiments/); the raw JSON
is in [`experiments/results/`](experiments/results/). Every LLM reply used is stored
in `experiments/results/llm_cache/`, so the analysis reruns without API calls.

### Baselines B1–B6 and ablations, end to end

120 MedQuAD items, each asked three times — the question, an LLM-written paraphrase
(the cache *should* reuse), and the question narrowed to children / pregnancy /
older adults (the cache *must not* reuse) — 360 queries with the real LLM, a fresh
cache per system.

| | System | NLI support¹ | ROUGE-L | Useful cache hits | Unsafe reuses | LLM calls | Mean latency |
|---|---|---|---|---|---|---|---|
| B1 | LLM only | 11% | 0.17 | 0/120 | 0/120 | 360 | 5.9 s |
| B2 | RAG + LLM, no cache | 78% | 0.48 | 0/120 | 0/120 | 360 | 1.4 s |
| B3 | LLM + exact-match cache | 11% | 0.17 | 2/120 | 0/120 | 358 | 5.9 s |
| B4 | LLM + plain semantic cache | 11% | 0.17 | 64/120 | **62/120** | 233 | 3.8 s |
| B5 | RAG + plain semantic cache | 76% | 0.48 | 60/120 | **55/120** | 244 | 902 ms |
| **B6** | **MedRAC-QA (gated cache)** | **78%** | **0.48** | **58/120** | **0/120** | 301 | 1.1 s |
| A1 | B6 without evidence gate | 78% | 0.48 | 58/120 | 0/120 | 301 | 1.1 s |
| A4 | B6 without citation validation | 49% | 0.41 | 58/120 | 0/120 | 301 | 1.1 s |
| B6-NLI | B6 with the NLI validator | 81% | 0.49 | 52/120 | 0/120 | 307 | 2.3 s |

¹ share of answer sentences entailed by NIH passages, judged by an NLI model; it
applies equally to the LLM-only baseline, which cites nothing.

- **Grounding (RQ1):** retrieval raises supported sentences from 11% to 78%
  (paired bootstrap p < 0.001).
- **Safe reuse (RQ3):** a plain semantic cache answered 55–62 of 120 "in children /
  pregnancy / older adults" questions with the general answer; the gated cache, **0**,
  while keeping almost all useful reuse (58 vs 60).
- **Cost (RQ2):** cache hits take ~3 ms instead of ~1.3 s, with 59 fewer LLM calls
  than RAG without a cache.
- **Checks (RQ4):** removing validation drops support from 78% to 49%.

**Real consumer questions** (104 TREC 2017 LiveQA messages): only 3.5% of the
LLM-only sentences were backed by NIH text and 22.6% were contradicted by it; the
full system's shown text was 87% supported, mostly by falling back to the sources
when it could not write a fully supported answer.

### Component studies

| Study | Result |
|---|---|
| Cache gate in isolation (1,200 probes, τ chosen on dev) | useful hits 96.0% vs 86.7% for a plain semantic cache; unsafe reuse 1.67% vs 10.5% |
| Claim checking (250 passages) | negated false claims accepted: 100% by the similarity check, **0.4%** by the NLI checker (balanced accuracy 0.68 → 0.95) |
| Safety screen, held-out set written before the rules were revised | emergency recall 34% → **74%**, no new false alarms |
| Retrieval (LiveQA + paraphrases) | MedEmbed-small (medical fine-tune) best on real questions (MRR 0.62 vs 0.51, p = 0.04); hybrid BM25 helps consumer wording but hurts paraphrases; a web-search re-ranker gives no significant gain |
| Evidence threshold γ = 0.40 | 96% of out-of-scope questions rejected, 96% of consumer questions still answered |
| PubMedQA (100 research questions) | accuracy 48% (question only) → **83%** with the abstract (p < 0.001) |
| Knowledge-preloading CAG (60 questions, 200-passage topic pack) | ROUGE-L 0.57 vs 0.50 for RAG, but 38× the prompt tokens (31,782 vs 829); the full knowledge base would not fit in any context window |

**Known limitations:** keyword safety rules still miss some phrasings (74% recall on
unseen emergencies); the evidence gate checks whether passages are *about* a question,
not whether they *answer* it (it rarely abstained on PubMedQA); no clinician graded
the answers.

## Tech stack

| Part | Choice | Why |
|---|---|---|
| LLM | Gemini 3.5 Flash-Lite (free tier) through an OpenAI-compatible API | lightweight and fast; switch to Groq or a local Ollama `qwen2.5:3b` by changing 3 env vars |
| Embeddings | `all-MiniLM-L6-v2`, ONNX quantised (23 MB) | runs on CPU with no PyTorch, small enough for serverless |
| Vector search | NumPy dot product (exact) | 27k vectors take about 1 ms; FAISS is only worth it at millions |
| Knowledge base | MedQuAD: 15,809 NIH answers in 9 subsets | trusted sources, CC BY 4.0 |
| API / UI | FastAPI + plain HTML/CSS/JS | no build step; deploys to Vercel as-is |
| Tests | pytest (91 tests) + GitHub Actions | fake encoder and fake LLM, so no API key is needed |

## Project layout

```
medrac_qa/            the framework (each file is one step of the pipeline)
  safety.py           emergency + never-cache rules
  query_analysis.py   intent, clinical qualifiers, topic words; compatible()
  embedder.py         MiniLM via ONNX Runtime (tokenise → encode → mean-pool → normalise)
  cache.py            CAG: semantic cache with the 4-check gate (+ exact/naive baselines),
                      memory / file / shared Redis storage
  knowledge.py        RAG: load index, cosine top-k
  evidence.py         evidence gate + sentence-level citation validation
  llm.py, prompts.py  OpenAI-compatible client and prompt templates
  lexical.py          BM25 keyword index + reciprocal rank fusion (hybrid retrieval)
  nli.py              NLI claim checker (DeBERTa-v3, ONNX) for citation validation
  rerank.py           optional cross-encoder re-ranker (experiments)
  pipeline.py         the MedRAC-QA algorithm (modes: full / rag / llm_only + experiment variants)
  service.py          builds a ready pipeline from settings
app.py                FastAPI app (Vercel entrypoint)
public/               web UI (index.html, style.css, app.js)
data/index/           prebuilt knowledge base (passages + embeddings + manifest)
models/minilm/        embedding model (ONNX) + tokenizer
scripts/              download_data.py, build_index.py, ask.py (CLI)
experiments/          eval_answers.py (B1-B6), eval_cache.py, eval_retrieval_final.py, eval_safety.py,
                      eval_nli.py, eval_pubmedqa.py, eval_cag_preload.py, eval_abstention.py
tests/                unit + API tests
docs/                 synopsis, mid-semester audit (historical)
```

## Run it locally

Requires Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements-dev.txt
copy .env.example .env            # then put your Gemini API key in .env
uvicorn app:app --reload          # open http://127.0.0.1:8000
```

Command line:

```bash
python scripts/ask.py "What are the symptoms of anemia?"
python scripts/ask.py --mode llm_only "What causes asthma?"
pytest -q
```

Rebuild the knowledge base and rerun the experiments (downloads about 30 MB of data;
`--extra` fetches the models used only by the experiments into `models/extra/`):

```bash
python scripts/download_data.py
python scripts/download_data.py --extra
python scripts/build_index.py                     # ~8 min on a laptop CPU

python experiments/eval_cache.py                  # cache gate in isolation (no LLM)
python experiments/eval_abstention.py             # evidence threshold gamma (no LLM)
python experiments/eval_safety.py heldout v2      # safety screen (no LLM)
python experiments/eval_nli.py                    # similarity vs NLI validator (no LLM)
python experiments/build_alt_indexes.py bge-small medembed-small
python experiments/eval_retrieval_final.py        # BM25 / dense / hybrid / re-rank / encoders (no LLM)
python experiments/build_answer_workload.py       # 120 items + LLM paraphrases
python experiments/eval_answers.py                # B1-B6 + ablations, end to end (LLM)
python experiments/eval_pubmedqa.py               # PubMedQA (LLM)
python experiments/eval_cag_preload.py            # knowledge preloading vs RAG (LLM)
```

LLM replies are stored in `experiments/results/llm_cache/`, so a rerun replays them
without API calls. Set `EXPERIMENT_LLM_API_KEY` in `.env` to keep experiments off
the key that serves the live app (the Gemini free tier allows about 500 requests a
day per project).

## Deploy on Vercel

The repository is ready to deploy as is: `app.py` is detected as a FastAPI app,
and `public/` is served by the CDN.

1. Vercel → **Add New → Project** → import this GitHub repository (framework preset is detected automatically).
2. **Settings → Environment Variables**, add:
   - `LLM_API_KEY`: your Gemini API key
   - `LLM_MODEL` = `gemini-3.5-flash-lite`
   - `LLM_REASONING_EFFORT` = `minimal`
   - (`LLM_BASE_URL` defaults to Gemini's OpenAI-compatible endpoint)
3. Deploy. Check `https://<your-app>.vercel.app/api/health`.

Notes:
- The function bundle is about 235 MB (NumPy + ONNX Runtime + index + model), within Vercel's limit.
- `vercel.json` excludes tests, docs and raw data from the bundle.
- **Shared cache (recommended):** Vercel → your project → **Storage** → **Create
  Database** → **Upstash for Redis** (free plan) → connect it to the project, then
  redeploy. Vercel adds the Redis URL and token as environment variables and the
  app uses them automatically; `/api/health` then shows `"backend": "redis"`.
  Without it, each serverless instance keeps its own in-memory cache.
- Rate limit: 20 questions per minute per IP (`RATE_LIMIT_PER_MIN`).

## Configuration

All settings are environment variables (see [`.env.example`](.env.example)):

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | Gemini 3.5 Flash-Lite | any OpenAI-compatible chat API |
| `TOP_K` | 5 | passages retrieved per question |
| `RETRIEVAL` | dense | `dense` (MiniLM) or `hybrid` (dense + BM25, reciprocal rank fusion) |
| `VALIDATOR` | similarity | `similarity` or `nli` (needs `models/extra/nli-deberta-xsmall`) |
| `CACHE_THRESHOLD` (τ) | 0.85 | minimum question similarity for cache reuse (chosen in `eval_cache.py`) |
| `EVIDENCE_THRESHOLD` (γ) | 0.40 | minimum retrieval score before answering (chosen in `eval_abstention.py`) |
| `SUPPORT_THRESHOLD` (δ) | 0.40 | sentence-to-passage similarity counted as support |
| `CACHE_TTL_DAYS` | 30 | cached answers expire after this many days |
| `UPSTASH_REDIS_REST_URL` / `_TOKEN` (or `KV_REST_API_URL` / `_TOKEN`) | – | shared Redis cache for all server instances |
| `CACHE_FILE` | (memory) | path to persist the cache as JSON lines (local runs) |
| `EXPERIMENT_LLM_API_KEY` | – | separate key used only by the experiment scripts |

## Project status

- [x] Baselines B1–B6 + ablations on 360 queries and 104 LiveQA questions, with paired bootstrap / McNemar tests
- [x] PubMedQA (yes/no/maybe): LLM-only vs evidence-grounded, plus the evidence gate on research questions
- [x] Hybrid retrieval (BM25 + dense), cross-encoder re-ranking, and an encoder comparison (MiniLM, BGE-small, MedEmbed-small)
- [x] NLI-based claim verification (optional validator: `VALIDATOR=nli`)
- [x] Shared persistent cache (Upstash Redis) for serverless deployments
- [x] Safety test sets (development + held-out) and revised emergency rules
- [x] Knowledge-preloading CAG experiment
- [x] Final report (PDF + Word) and presentation

## Data and model credits

- **MedQuAD**: A. Ben Abacha and D. Demner-Fushman, "A Question-Entailment Approach to
  Question Answering", *BMC Bioinformatics* 20, 511 (2019). CC BY 4.0. The three subsets
  whose answers were removed for copyright reasons (A.D.A.M., MedlinePlus Drugs, Herbs)
  are not used.
- **TREC 2017 LiveQA-Med** test questions and judgements are used for evaluation only
  (downloaded by the script, not redistributed).
- **all-MiniLM-L6-v2**: sentence-transformers, Apache 2.0.
- **PubMedQA** (PQA-L): Jin et al., EMNLP 2019, MIT licence; evaluation only.
- Experiment-only models: **nli-deberta-v3-xsmall** and **ms-marco-MiniLM-L-6-v2**
  cross-encoders (sentence-transformers), **BGE-small-en-v1.5** (BAAI),
  **MedEmbed-small-v0.1** (A. Balachandran) — each under its own licence.
