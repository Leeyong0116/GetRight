# GetRight

GetRight is a chatbot that answers questions about Malaysian employment law and shows you exactly which law each answer comes from.

It is my Final Year Project: *AI-Powered Employment Rights Advisory Chatbot Using Retrieval-Augmented Generation (RAG)*.

> GetRight gives legal information, not legal advice.

## Watch the demo

[![Watch the GetRight demo video](demo/preview.jpg)](demo/GetRight_demo.mp4)

A tour of the working app, 1 minute 25 seconds, with captions and an AI-generated voice-over. If it does not play on GitHub, [download the video](https://github.com/Leeyong0116/GetRight/raw/main/demo/GetRight_demo.mp4).

## Why I built it

Employment law is long and hard to read. General chatbots answer quickly, but they can invent a law or cite the wrong one.

Malaysia adds another problem: the law depends on where you work. The Employment Act 1955 covers Peninsular Malaysia and Labuan, while Sabah and Sarawak each have their own Labour Ordinance. An answer that is right in Kuala Lumpur can cite the wrong law in Kuching.

GetRight deals with this in three ways:

- **It shows its sources.** Every citation is copied from the database, not written by the AI. You can click it and read the original text.
- **It asks where you work.** It only searches the laws that apply in your region.
- **It can say no.** If it finds nothing relevant enough, it tells you so instead of guessing.

## What you can do with it

- Ask in everyday English. Questions in Malay, Chinese or Tamil are translated first, and the answer is in English.
- Ask follow-up questions in the same chat.
- Open the full text of a law beside the answer, or open the PDF at the right page.
- Compare the answer for Peninsular Malaysia, Sabah and Sarawak side by side.
- Copy an answer together with its sources.

Chat history stays in your browser. There are no accounts, and the server does not store your questions. To write an answer, your question and the matching legal text are sent to the DeepSeek API, so don't type personal details.

## How it works

GetRight uses RAG: first find the right pieces of law, then ask an AI model to answer using only those pieces.

```
Your question + your region
   1. Understand    translate if needed, fix spelling, turn everyday words into legal terms
   2. Search        by meaning (bge-m3) and by keyword (BM25), only in your region's laws
   3. Rank          a second model (bge-reranker-large) puts the best matches first
   4. Check         nothing relevant enough? Stop and say so
   5. Answer        DeepSeek writes the answer from the matches only
   6. Cite          each [1], [2] is linked to the law stored in the database
```

The steps always run in this order. The AI never decides what to search next, which makes the system easier to test and explain.

## What laws it knows

| Law | Where it applies |
|---|---|
| Employment Act 1955 | Peninsular Malaysia and Labuan |
| Employment (Limitation of Overtime Work) Regulations 1980 | Peninsular Malaysia and Labuan |
| Employment (Termination and Lay-Off Benefits) Regulations 1980 | Peninsular Malaysia and Labuan |
| Labour Ordinance (Sabah Cap. 67) | Sabah |
| Labour Ordinance (Sarawak Cap. 76) | Sarawak |
| Labour Ordinance of Sarawak (Amendment) Act 2025 | Sarawak |
| Industrial Relations Act 1967 | All of Malaysia |
| National Wages Consultative Council Act 2011 | All of Malaysia |
| National Wages Consultative Council (Amendment) Act 2025 | All of Malaysia |
| Minimum Wages Order 2024 | All of Malaysia |

It also holds 19 Industrial Court awards as examples of real cases.

It does **not** hold the EPF, SOCSO or retirement age laws, or decisions from the higher courts.

## How well it works

I tested it on questions used during development and on 22 new questions it had never seen, mostly from a public forum.

| | Development questions | New questions |
|---|---|---|
| Questions it should answer, and did | 55 of 60 | 12 of 22 |
| A correct law was in the top 5 search results | 90% | 64% to 68% |

- It answers only about half of the new questions. For the rest it said it could not answer, usually because the search missed the right law or the relevance check stopped it.
- No answer in these tests used the law of the wrong region.
- An AI model compared 30 citations with the original PDFs, and all 30 matched.

A citation shows where a statement came from. It does not prove that the answer is legally correct, and no lawyer has reviewed the answers. The test questions, saved answers and scores are in [`data/eval/`](data/eval/). See [Check the results](#check-the-results).

## Run it on your computer

You need:

- Docker (on Windows, use WSL 2)
- Node.js 24
- An NVIDIA GPU (see the note below if you don't have one)
- A DeepSeek API key

**1. Create your settings file**

```bash
cp .env.example .env
```

Open `.env`, add your `DEEPSEEK_API_KEY`, and set `POSTGRES_PASSWORD` to any random text.

**2. Build the search database** (first time only; it downloads a few GB of models)

```bash
docker compose --profile ml build ml
docker compose up -d
docker compose run --rm ml python -m src.indexing.build
```

**3. Start the backend** and wait for `Uvicorn running` (about 30 seconds)

```bash
docker compose run --rm -p 127.0.0.1:8000:8000 ml uvicorn src.api.app:build --factory --host 0.0.0.0 --port 8000 --workers 1
```

**4. Start the website** in a second terminal

```bash
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173 and ask a question.

**No NVIDIA GPU?** Delete the `deploy:` block under `ml` in `docker-compose.yml`. It still works, but each search takes about 10 seconds instead of less than one.

## Project folders

| Folder | What is inside |
|---|---|
| `src/` | The backend: reading PDFs, searching, answering, and the API |
| `frontend/` | The website (React and TypeScript) |
| `data/raw/` | The original law PDFs |
| `data/processed/` | The laws split into small pieces, ready to search |
| `data/eval/` | Test questions, saved answers and scores |
| `demo/` | The demo video |
| `config/config.yaml` | All settings: laws, models and thresholds |
| `tests/` | Backend tests |
| `scripts/` | Helper scripts used by the tests and the evaluation |

**Built with:** Python, FastAPI, PostgreSQL with pgvector, bge-m3, bge-reranker-large, DeepSeek, LangChain, React, TypeScript, Tailwind CSS and Docker.

## Check the results

This recalculates the scores of a saved run (1 and 2 are the development questions, 3 and 4 the new questions). It is free and needs no API key:

```bash
docker compose run --rm -T -e PYTHONPATH=/app ml python data/eval/runs/2026-12-06_end_to_end/evaluate.py 3
```

This asks all 189 development questions again. It calls the DeepSeek API, which costs money (about USD 0.55 when I ran it):

```bash
docker compose run --rm -T -e PYTHONPATH=/app ml python data/eval/runs/2026-12-06_end_to_end/run_e2e.py run 5
docker compose run --rm -T -e PYTHONPATH=/app ml python data/eval/runs/2026-12-06_end_to_end/evaluate.py 5
```

A new run will be close to the saved one but not identical, because the AI model does not always write the same answer.

## For developers

**Run the tests**

```bash
docker compose run --rm ml python -m pytest
cd frontend && npm test -- --run && npm run typecheck && npm run lint
```

**After you change something**

| You changed | Run |
|---|---|
| A law PDF or the PDF reader | `docker compose run --rm ml python -m src.ingestion.pipeline`, then rebuild the index and recheck the IDs in the test questions |
| The text pieces in `data/processed/` | `docker compose run --rm ml python -m src.indexing.build` |
| The API's data format | `docker compose run --rm ml python -m scripts.dump_openapi`, then `npm run gen:types` in `frontend/` |

**Lost or broken database?** The text pieces are saved in Git, so you can rebuild it and check it:

```bash
docker compose run --rm ml python -m src.indexing.build --force
docker compose run --rm ml python -m src.indexing.smoke
```
