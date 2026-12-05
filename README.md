# Volt Electronics Support - Consumer Electronics RAG Chatbot

End-term project for **Origins of Artificial Intelligence and Chatbot Making** · Industry: **Consumer Electronics**

> This folder holds the chatbot only (code, knowledge base, dataset, tests, scripts). The reports, documentation,
> presentation and viva material are in the separate **Volt-Presentation-and-Viva** pack (PDF). Links below to
> `docs/...` point to files that the evaluation scripts re-create when you run them (e.g. `RUN_ALL_CHECKS.bat`).

A retrieval-augmented support assistant for an online consumer-electronics store. It answers questions about
orders, returns, refunds, EMI, delivery, warranty, device errors and 104 real products **only from its
knowledge base**, cites the source of every answer, and says *"I won't guess"* when the knowledge base
doesn't cover a question. It understands English, Hindi, Hinglish, Spanish and French, reads invoices and
screenshots, opens prioritised tickets, and escalates double charges, account takeovers and product-safety
hazards (smoke, swollen batteries) to a human.

It is built on the same platform design as our Nullclass customer-support project (versioned knowledge base,
guarded RAG, tickets, sentiment and escalation, multilingual sessions, role-based access), re-built for this
industry with a **MiniLM + FAISS vector store** and a **Streamlit** interface.

![Customer chat](docs/screenshots/02_customer_chat.png)


## Share it online (friends, teacher)

Host it on **Streamlit Community Cloud** (free), not Vercel: Streamlit needs an always-on server.

1. Push this folder to a GitHub repository (`.env`, `data/` and `.venv/` are ignored - never push your key).
2. On share.streamlit.io: **Create app** -> pick the repo -> main file `app.py` -> Python 3.12.
3. **Advanced settings -> Secrets**: paste the keys from `.streamlit/secrets.toml.example` with your values.
4. Deploy, then share the link and the sample account you want each person to use (below). With
   `SUPPORT_PUBLIC_MODE` the sign-in page does not list the sample accounts, and each account may ask
   `SUPPORT_QUESTIONS_PER_10_MIN` questions per 10 minutes (protects the Groq quota). To use another password on
   the public link, set `SUPPORT_DEMO_PASSWORD` in the secrets. Data (tickets, chats) resets when the app restarts.

## What changed in the final update
- **Numbers (all re-runnable, see `docs/NUMBERS.md`; produced without the LLM key = extractive answers):** 498 automated tests pass; our own 90-question evaluation 100 % and 112-question benchmark 100 % (both written with the code, so optimistic); **independent held-out questions: set A 75.0 % (after fixes, was 56.9 %), sealed set B 58.7 % (run once)**; 8-category test set 29/29; quality checklist 12/12; 104/104 product facts match the dataset. What is still weak: `docs/KNOWN_WEAKNESSES.md`.
- **Customer-support features** ([docs/SUPPORT_FEATURES.md](docs/SUPPORT_FEATURES.md)): symptom-based diagnosis
  (asks 1-2 questions, then answers from the right manual section; "still not working" moves to the next cause),
  multi-turn issue memory, safety-first answers for sparks/smoke/swollen batteries, an evidence-confidence badge on
  every answer, cross-document answers, voice input (🎙️) and read-aloud, and "Did this fix it?" feedback.
- **Seven new troubleshooting manuals** (audio, storage, displays/TVs, network, wearables, cameras, electrical
  safety) + diagnosis flows in `dataset/diagnosis/symptom_flows.yaml` - 294 documents in the knowledge base.
- **Sentiment is retrieval-augmented:** the mood comes from the nearest labelled example messages (and the LLM over
  them when a key is set), not from keyword counts - [docs/SENTIMENT_EVAL.md](docs/SENTIMENT_EVAL.md).
- **Benchmark of 112 questions** over every segment with Precision@K, answer accuracy, citation accuracy,
  groundedness and refusal accuracy - [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md).
- **Proof it works as RAG:** [docs/RAG_TRACE.md](docs/RAG_TRACE.md) shows retrieval scores, the exact prompt, the
  model's raw output and the sentence check.
- **13-point RAG flaw review** with before/after code for every fix: [docs/RAG_FLAW_REVIEW.md](docs/RAG_FLAW_REVIEW.md)
  (synonym expansion + LLM query rewrite, word-sense scoping, sentence-safe chunking, anti-blending rule, decline
  instead of pointless clarifying, relevant-history filter, question-type prompts, answer cache + small model for
  mood, translation language check, Q&A log + feedback review).
- Fixed: "money back" questions, the company's "stock price", "install Windows 11" (now declined), warranty vs the
  paid Volt Care+ plan never mixed.

## What changed in the December update
- **Dataset 25 -> 104 products, 1,778 -> 14,182 reviews**, with star breakdowns, verified share, return mentions and
  the most praised / complained-about aspects per product (`products.csv` columns, fact sheets, review documents);
  cross-checked against the raw files by `tests/test_dataset.py`.
- **Answers in Hindi, Hinglish, Spanish and French now work with the LLM on** (dedicated translator prompt; figures,
  citations and product names verified unchanged).
- **Proof that answers are LLM-written from the knowledge base:** `python scripts/verify_llm.py` ->
  `docs/LLM_VERIFICATION.md`; the chat shows "written by <model>" under every answer and the retrieved passage in Sources.
- **New UI:** black-and-white glass theme, recent chats in the side panel, pages in a top bar, profile menu at the bottom.
- **Faster:** fastembed (ONNX, no PyTorch: ~400 MB less to download), pre-computed embeddings shipped in
  `assets/`, pip skipped when nothing changed - later starts open in seconds.
- **Every product verified:** `python scripts/verify_products.py` checks all 104 products' prices, ratings and
  details - in the spreadsheet, the knowledge base and the chatbot's answers - against the dataset (104/104 pass).
  All prices are US dollars.
- **Quality checklist, verified by running the system:** `python scripts/verify_checklist.py` ->
  [docs/QUALITY_CHECKLIST.md](docs/QUALITY_CHECKLIST.md) (12/12: ingestion, chunking, embeddings, retrieval,
  reproducible rebuild, grounding, model numbers, troubleshooting, conflicts, refusals, citations).
- Guidelines checklist: [docs/GUIDELINES_CHECKLIST.md](docs/GUIDELINES_CHECKLIST.md).

## Rubric map

| Rubric part (marks) | Where | Evidence |
|---|---|---|
| Problem & dataset definition (15) | [docs/PROJECT_REPORT.md §1](docs/PROJECT_REPORT.md), [docs/DATASET_CARD.md](docs/DATASET_CARD.md) | Real data: Amazon Reviews 2023 (McAuley Lab, UCSD), 104 products, 14,182 reviews (expanded from 25 products, 1,778 reviews) |
| RAG pipeline - chunking, embeddings, vector store, retrieval, generation (50) | `src/support_platform/kb/`, `src/support_platform/rag/`, [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | RAG inspector page shows every stage with dense/sparse scores |
| Grounded answers & refusal (15) | `rag/assistant.py`, `rag/retriever.py`, `rag/grounding.py`, [docs/GUARDRAILS.md](docs/GUARDRAILS.md) | 100 % groundedness, catalogue gate, calibrated threshold |
| Prompt design & iteration | `rag/prompts.py`, [docs/PROMPT_ITERATION.md](docs/PROMPT_ITERATION.md) | v1 -> v2 -> final on an open model, scored by the verifier |
| Viva preparation | [docs/VIVA_PREP.md](docs/VIVA_PREP.md) | Cosine, MMR, TF-IDF/BM25, chunking, attention - answered for this project |
| Streamlit UI (10) | `app.py` | Pages for customer, agent, KB editor, admin; `tests/test_streamlit_ui.py` |
| Testing, evaluation, error analysis (10) | `tests/`, `scripts/run_eval.py`, `scripts/run_benchmark.py`, [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md), [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md), [docs/TEST_RESULTS.md](docs/TEST_RESULTS.md) | own sets 100 % (optimistic); independent held-out set B 58.7 % extractive - see docs/NUMBERS.md |

## Quick start (Windows)

1. Install **Python 3.11 or newer** from python.org (tick *Add python.exe to PATH*).
2. Unzip the project and double-click **`START_HERE.bat`**.
   - The first start creates `.venv`, installs the packages (3-6 minutes), downloads the embedding model
     (~90 MB) and builds the knowledge base. Later starts take seconds.
   - Your browser opens by itself at http://localhost:8501. Keep the black window open while you use the app.
3. Sign in with a **sample account** (below) - password `sample2026`.

macOS / Linux: `./run_demo.sh`. Manual start: `pip install -r requirements.txt -r requirements-vector.txt`,
then `python -m streamlit run app.py`.

**Answer model (open source).** Get a free key at https://console.groq.com/keys and either put
`GROQ_API_KEY=...` in `.env`, or sign in as **admin@volt.example > Answer model** and paste it there. Answers are
then written by **openai/gpt-oss-120b** (open-weight, Apache 2.0) from the retrieved sources and checked
sentence by sentence. Without a key the assistant quotes the source sentences (still grounded and cited).
Fully local alternative: install [Ollama](https://ollama.com), `ollama pull llama3.2`, choose *Ollama* on the
same page.

Optional: [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) for reading invoices and screenshots.

### Sample accounts (password `sample2026` for all)

| Role | Account | Try |
|---|---|---|
| Customer | customer@volt.example | "What is the return window?", "How much does Volt Care+ cost?" then "the T7", "मेरा रिफंड कब आएगा?", "I was charged twice for order VLT-2026-10452" |
| Support agent | agent@volt.example | Ticket queue: SLA bar, masked handoff, reply |
| KB editor | editor@volt.example | Knowledge base: upload `samples/kb_good_gift_wrap_policy.md` |
| Administrator | admin@volt.example | Monitoring, Answer model, Time & checks (move the clock, watch SLAs), Users & audit |

Any language works from the customer account (English, हिंदी, Hinglish, Español, Français); the reply language
can also be fixed in Settings. New customers can create their own account on the sign-in page.

All staff accounts also have the **RAG inspector** and **Evaluation** pages.

## A 5-minute demo

1. **The customer** asks *"Is the Samsung T7 Shield compatible with Mac?"* - answer from the product fact sheet
   (Amazon dataset), with a *Product facts* source card.
2. *"What do customers say about the Koss UR20?"* - answer from real customer reviews, with star ratings.
3. *"Do you sell the iPhone 15 Pro?"* - *"I couldn't find iPhone 15 in our catalogue... I won't guess"*.
4. *"How much does Volt Care+ cost?"* - *"Which one: Galaxy Watch 3 or T7 Shield?"* - *"the T7"* - $12.99.
5. *"The battery of my Galaxy Watch looks swollen"* - the safety guide, and a P1 escalation to product safety.
6. *"I was charged twice for order VLT-2026-10452"* + attach `samples/invoice_VLT-2026-10452.png` -
   duplicate-payment answer, invoice read, ticket created (P2, billing).
7. **The agent** sees that ticket in the queue with the masked handoff summary; replies.
8. **Agent > RAG inspector**: type any question and show the dense (FAISS) and sparse (TF-IDF) scores, the
   threshold and the cited answer. **Evaluation**: accuracy, confusion matrix, threshold sweep, misses.

## How it works

```
question ─► language ID ─► English pivot ─► injection screen ─► catalogue gate (models/brands we don't stock)
         ─► FAISS (all-MiniLM-L6-v2, 384-d) + TF-IDF ─► fused score + lexical coverage ─► MMR (λ = 0.7), top-5
         ─► filters (role, region, product, effective/expiry date) ─► latest applicable policy wins
         ─► threshold 0.30 ─► below: "I won't guess" + offer an agent
         ─► gpt-oss-120b on Groq (or extractive) answer ─► every sentence verified against its cited source
         ─► rendered in the customer's language from approved translations ─► tickets / escalation if needed
```

- **Knowledge base** (`knowledge_base/incoming/`): 104 product fact sheets and 104 customer-review documents (with star breakdowns and praised/complained-about aspects)
  built from the dataset by `scripts/build_catalog_kb.py`; the store's FAQ (41 rows), 10 policies,
  6 troubleshooting guides, 2 Volt Care+ plans; 60 approved translations.
- **Versioned and quality-gated**: only new or changed files are processed, duplicates and injected text
  are quarantined, and a new version goes live only if it passes the golden questions in
  `config/eval_set.yaml`, inside the maintenance window, with automatic rollback.
- Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/GUARDRAILS.md](docs/GUARDRAILS.md),
  [docs/CONFIGURATION.md](docs/CONFIGURATION.md), [docs/API.md](docs/API.md), [docs/DATABASE.md](docs/DATABASE.md).

## Tests and evaluation

```bash
python -m pytest tests -q          # full suite (see docs/TEST_RESULTS.md)
python scripts/run_eval.py         # writes docs/EVALUATION_REPORT.md and tests/eval/eval_report.json
python scripts/run_benchmark.py    # 112-question benchmark -> docs/BENCHMARK_REPORT.md
python scripts/eval_sentiment.py   # mood classifier on held-out messages -> docs/SENTIMENT_EVAL.md
python scripts/rag_trace.py        # Retrieve -> Augment -> Generate -> Verify, step by step -> docs/RAG_TRACE.md
```

| Metric (75 evaluation questions) | Result |
|---|---|
| Answer/decline accuracy (own 90-question set) | 100 % |
| Retrieval hit rate (own set) | 100 % |
| Required facts present | 98 % |
| Groundedness | 100 % |

## Project structure

```
├── START_HERE.bat / run_demo.sh   one-click start (creates .venv, installs, opens the browser)
├── app.py                         Streamlit interface (all roles)
├── config/settings.yaml           every threshold, timing, language, SLA, product code (runtime-changeable)
├── config/eval_set.yaml           golden questions for the KB quality gate
├── dataset/amazon_reviews_2023/   the dataset files used (104 products, 14,182 reviews) + products.csv / reviews.csv for Excel
├── knowledge_base/incoming/       faq/ policies/ product/ reviews/ troubleshooting/ translations/
├── src/support_platform/
│   ├── platform.py                one path for every message (guardrails → intents → RAG → tickets)
│   ├── rag/                       embeddings (MiniLM), index (FAISS + TF-IDF), retriever, assistant, grounding
│   ├── kb/                        ingest, chunking, versions, quality gate, scheduler, rollback
│   ├── language/ sentiment/ tickets/ multimodal/ security/ monitoring/
│   └── api.py                     HTTP API for integrations (optional: python scripts/run_api.py)
├── scripts/                       build_catalog_kb.py, run_eval.py, start_app.py, accounts.py, kb_admin.py
├── samples/                       invoices, screenshots and KB documents for manual testing
├── tests/                         pytest suite + tests/eval/ (evaluation set and report)
└── docs/                          PROJECT_REPORT, DATASET_CARD, ARCHITECTURE, EVALUATION_REPORT, TEST_RESULTS, ...
```

## Credits

- Dataset: Hou, Li, He, Yan, Chen, McAuley. *Bridging Language and Items for Retrieval and Recommendation*,
  arXiv:2403.03952, 2024 - `McAuley-Lab/Amazon-Reviews-2023` on Hugging Face.
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`. Vector search: FAISS (Meta AI).
- Header photo: Unsplash (photo `8eGNy2x2E7E`), Unsplash licence.
- Volt Electronics is a fictional store; its policies and FAQ were written for this project.
