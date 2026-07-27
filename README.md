# 🛒 Review Radar

A small end-to-end AI product for e-commerce customer reviews. Given a review, it:

1. **Classifies** it (positive / negative) with a classical ML model — *Classical ML*
2. **Cross-checks** the sentiment with a pretrained transformer — *Deep Learning*
3. **Retrieves** the relevant store policy (shipping / returns / warranty) when the review is negative — *RAG*
4. **Drafts** a short, empathetic reply grounded in that policy — *LLM (Gemini)*
5. **Orchestrates** the whole decision itself via tool calling — *AI Agent*

It's a deliberately small "walking skeleton": every layer of a modern AI stack (ML → DL → RAG → LLM → Agent), wired together end-to-end and served through an API, a UI, and a container.

## Architecture

```text
Customer review
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│                      Gemini Agent                           │
│      (decides which tools to call, and in what order)       │
└───────────────┬───────────────────────────┬─────────────────┘
                 │                           │
                 ▼                           ▼
     classify_review()             retrieve_policy_tool()
   (TF-IDF + LogisticRegression)   (sentence-transformers + Chroma)
                 │                           │
                 └─────────────┬─────────────┘
                                ▼
                     Gemini reply generation
                    (grounded ONLY in the
                     retrieved policy text)
                                │
                                ▼
                          Empathetic reply
```

A pretrained DistilBERT model ([`app/services/dl_sentiment.py`](app/services/dl_sentiment.py)) is also available as a second opinion on sentiment, independent of the agent flow.

## Tech stack

| Layer | Tool |
| --- | --- |
| Classical ML | scikit-learn (TF-IDF + Logistic Regression) |
| Experiment tracking | MLflow |
| Deep Learning (inference) | HuggingFace `transformers` (DistilBERT) |
| Embeddings / Vector DB | `sentence-transformers` + ChromaDB |
| LLM + Agent | Google Gemini (`google-genai`), function calling |
| API | FastAPI |
| UI | Streamlit |
| Container | Docker |

## Project structure

```text
review-radar/
├── app/
│   ├── main.py              # FastAPI entry point
│   ├── config.py            # settings loaded from .env
│   ├── schemas.py           # Pydantic request models
│   └── services/
│       ├── ml_model.py      # 1. classical ML classifier
│       ├── dl_sentiment.py  # 2. pretrained DistilBERT sentiment
│       ├── rag.py           # 3. embeddings + policy retrieval
│       ├── llm.py           # 4. Gemini reply drafting
│       └── agent.py         # 5. Gemini function-calling orchestration
├── ml/
│   ├── eda.ipynb            # exploratory data analysis
│   ├── prep_data.py         # builds data/reviews.csv from the raw dataset
│   └── train.py             # trains + logs the classifier with MLflow
├── data/
│   └── reviews.csv          # labeled sample (~500 rows) used for training
├── knowledge/                # RAG knowledge base
│   ├── shipping.md
│   ├── returns.md
│   └── warranty.md
├── models/
│   └── review_clf.pkl       # trained classifier artifact
├── ui/
│   └── streamlit_app.py     # single-page Streamlit UI
├── tests/                    # smoke tests per service
├── Dockerfile
├── requirements.txt
└── .env.example
```

## Setup

**Prerequisites:** Python 3.11+, a free [Gemini API key](https://aistudio.google.com).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# then edit .env and set your GEMINI_API_KEY
```

## Training the classifier

The trained model already lives at `models/review_clf.pkl`, but you can regenerate it:

```bash
python ml/train.py
mlflow ui   # inspect the logged run at http://localhost:5000
```

`data/reviews.csv` is a balanced 500-row sample derived from the [Women's Clothing E-Commerce Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) Kaggle dataset. To rebuild it from the full raw CSV, download the dataset into `data/`, then run:

```bash
python ml/prep_data.py
```

## Running the app

**API** (FastAPI):

```bash
uvicorn app.main:app --reload
# docs at http://localhost:8000/docs
```

**UI** (Streamlit):

```bash
streamlit run ui/streamlit_app.py
```

**Docker:**

```bash
docker build -t review-radar .
docker run -p 8056:8056 --env-file .env review-radar
```

## API

| Endpoint | Method | Description |
| --- | --- | --- |
| `/classify` | `POST` | Classify a review as `positive`/`negative` using the classical ML model. |
| `/handle` | `POST` | Run the full agent flow (classify → retrieve policy → draft reply). |

Both endpoints accept `{"text": "..."}`.

## Tests

```bash
pytest
```

The tests under `tests/` are runnable smoke checks for each service (ML classifier, DL sentiment, RAG retrieval, LLM reply, and the agent) rather than strict assertions — they print output for manual inspection.

## Roadmap

This project intentionally keeps every layer minimal. Each piece is a starting point for a deeper follow-up project: fine-tuning the DL model, hybrid search/re-ranking for RAG, multi-tool agent memory, and full MLOps (CI/CD, auth, monitoring).
