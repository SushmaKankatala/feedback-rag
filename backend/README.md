# Customer Feedback Insights Engine — RAG over Product Reviews

Ask questions about customer reviews in plain English. The system retrieves the most relevant reviews using vector search and generates a grounded, cited answer with an LLM (Retrieval-Augmented Generation).

## Tech stack
- **Python, Flask** — REST API backend
- **LangChain** — RAG orchestration
- **PostgreSQL + pgvector** (via Supabase) — vector store for semantic search
- **Google Gemini** — embeddings (`gemini-embedding-001`) + answer generation (`gemini-2.5-flash`)
- **NLTK (VADER)** — sentiment tagging
- *(Frontend: React + Vite — in progress)*

## How it works (RAG)
1. **Index:** each review is embedded into a vector and stored in Postgres/pgvector, tagged with sentiment.
2. **Retrieve:** a question is embedded and the most semantically similar reviews are fetched via vector similarity search.
3. **Generate:** the retrieved reviews are passed to Gemini, which answers using only that context and cites the sources.

## API
- `POST /api/ask` — `{ "question": "..." }` → grounded answer + cited source reviews
- `GET /api/overview` — sentiment and product breakdown for dashboards

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# create a .env file with:
#   DATABASE_URL=postgresql+psycopg://<user>:<password>@<host>:5432/postgres
#   GEMINI_API_KEY=<your-key>

python3 index_reviews.py   # one-time: embed reviews into pgvector
python3 app.py             # start the API on port 5001
```

## Notes
Uses a public customer-review dataset to demonstrate RAG on realistic unstructured feedback. The same pipeline applies to any voice-of-customer data (app reviews, support tickets, surveys).
