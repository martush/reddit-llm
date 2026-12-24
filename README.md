# reddit-llm

A Streamlit dashboard that collects stock-related Reddit discussions, extracts ticker mentions, and lets you ask questions about them through a locally running LLM, with links back to the posts and comments the answer was based on.

Live demo (self-hosted, may be offline): https://martina.kibik.org/

**Example.** In the *Ask AI* tab, ask *"What are people saying about NVDA calls this week?"*. The app retrieves the most similar posts and comments from ChromaDB, passes them to a local Ollama model with an instruction to cite them as `[1]`, `[2]`…, and lists each source underneath (subreddit, score, URL and the first 500 characters). You can check any claim by opening its source. To see the retrieved posts without running a model:

```bash
python scripts/search_chroma.py "NVDA calls earnings"
```

## How it works

```
Reddit API ──► DuckDB: posts, comments
                 │
                 ├─► ticker extraction + keyword sentiment ──► post_tickers, comment_tickers ──► Overview / Ticker drill-down
                 │
                 └─► selection for embedding ──► embedding_queue ──► ChromaDB ──► retrieval ──► Ollama ──► Ask AI
```

1. **Ingestion** — [`reddit_scraper.py`](scripts/reddit_scraper.py) uses PRAW to fetch hot (or top-of-day) posts from r/wallstreetbets, r/stocks, r/investing, r/StockMarket, r/options and r/ValueInvesting, and the comments of posts above a per-subreddit comment threshold. Rows go into DuckDB with `INSERT OR IGNORE`, so re-runs don't create duplicates.
2. **Ticker extraction** — [`reddit_postprocess.py`](scripts/reddit_postprocess.py) finds candidate symbols with rules: `$TSLA` is always accepted; a bare symbol must be ALL CAPS, and short or common-word symbols (`A`, `IT`, `GOOD`) need nearby trading words such as *calls*, *shares* or *earnings*. Acronyms such as `CEO` and `YOLO` are blacklisted. Candidates are then checked against the `tickers` table, which [`refresh_tickers.py`](scripts/refresh_tickers.py) fills from Nasdaq's public symbol directory.
3. **Sentiment labels** — each mention is tagged *bullish*, *bearish* or *neutral* by counting keywords (*calls*, *moon*, *undervalued* vs *puts*, *crash*, *overvalued*). These labels are rule-based, not produced by the LLM, and are the only source of the sentiment counts in the Overview and Ticker drill-down tabs.
4. **Selection for embedding** — [`build_embedding_queue.py`](scripts/build_embedding_queue.py) takes, per subreddit over the last 24 hours, the top 20 posts by comment count and the top 80 comments (at least 80 characters) by score, truncated to 6,000 characters.
5. **Embedding and retrieval** — [`embed_to_chroma.py`](scripts/embed_to_chroma.py) embeds queued items with `all-MiniLM-L6-v2` and stores them in ChromaDB with their subreddit, score and URL. At question time the query is embedded with the same model and the nearest items are retrieved (3, 5 or 8 in the app, 8 in `ask_llama.py`, 5 in `search_chroma.py`).
6. **Generation** — the retrieved text is sent to Ollama on your machine. This is the only step that uses an LLM; nothing is sent to a hosted model.

The dashboard has three tabs:
- **Overview** — top tickers by score-weighted mentions, top posts, and a market data summary from yfinance
- **Ticker drill-down** — price chart, volume, key metrics, and bullish/bearish/neutral mention counts
- **Ask AI** — the retrieval and generation flow described above

## Stack

| Component | Technology |
|---|---|
| Data store | DuckDB |
| Vector store | ChromaDB |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| LLM | Ollama (local) |
| Reddit API | PRAW |
| Market data | yfinance |
| Dashboard | Streamlit + Plotly |

## Setup

Run all commands from the repository root.

**1. Clone and create an environment** (Python 3.11 with conda, or any virtual environment)
```bash
git clone https://github.com/martush/reddit-llm.git
cd reddit-llm
conda create -n reddit-llm python=3.11
conda activate reddit-llm
pip install -r requirements.txt
# Note: torch is a large download (~2GB) - needed for sentence-transformers
```

**2. Create the environment file**
```bash
cp .env.example .env
```
Set `BASE_DIR` to the absolute path of your clone. The Reddit credentials (`REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `REDDIT_USER_AGENT`) are free from https://www.reddit.com/prefs/apps (create a *script* app) and are only needed by the scraper. Everything else in `.env.example` is optional.

**3. Initialise the database**
```bash
python scripts/initialize_duckdb.py
```
`initialize_duckdb.py` creates `data/reddit.duckdb` relative to the current directory, so run it from the repository root. The database and the ChromaDB store are local only: they are git-ignored and no data ships with the repository.

**4. Populate the ticker reference list**
```bash
python scripts/refresh_tickers.py
```
This downloads all US-listed tickers from Nasdaq's public symbol directory (covers NASDAQ, NYSE, NYSE ARCA, BATS, and IEX). Re-run weekly to pick up new listings.

**5. Fill the stores before the first query**

The Ask AI tab and the CLI scripts fail with `Collection [reddit_high_engagement] does not exist` until something has been embedded. Run the pipeline once:
```bash
./run_daily.sh          # or run the four scripts in the table below, in order
```
The first run of `embed_to_chroma.py` downloads the embedding model (~90 MB). Each run embeds at most 200 queued items (`EMBED_BATCH_SIZE`), so run it again if the queue is larger.

**6. Start Ollama and pull a model**
```bash
ollama pull llama3.2:3b
ollama serve
```
The Streamlit app defaults to `llama3.2:3b`; `scripts/ask_llama.py` defaults to `llama3.1:8b`. Set `LLM_MODEL` in `.env` to use one model for both.

**7. Run the app or the command line**
```bash
streamlit run streamlit/app_streamlit.py
python scripts/ask_llama.py "What are people saying about NVDA calls?"
```

## Daily pipeline

`run_daily.sh` runs the full scrape-to-embed pipeline. It uses its own directory as `BASE_DIR` and `python3` on `PATH`; cron has a minimal `PATH`, so point `PYTHON` at your environment's interpreter:

```
# Example: run every day at 08:00
0 8 * * *  PYTHON=/path/to/env/bin/python /path/to/reddit-llm/run_daily.sh
```

The four steps it runs:

| Step | Script | What it does |
|---|---|---|
| 1 | `reddit_scraper.py` | Fetches posts and comments from configured subreddits |
| 2 | `reddit_postprocess.py` | Extracts ticker mentions and sentiment from new posts and comments |
| 3 | `build_embedding_queue.py` | Selects high-engagement posts/comments for embedding |
| 4 | `embed_to_chroma.py` | Embeds queued items into ChromaDB |

Logs are written to `logs/daily_YYYY-MM-DD.log`.

## Tests

The rule-based steps (ticker extraction, sentiment keywords, validation against the ticker table) have offline unit tests on synthetic text. They need only `duckdb`:

```bash
python -m unittest discover -s tests -v
```

## Limitations

- **Sentiment is keyword counting.** Keywords are matched as substrings, so *buying* counts as *buy* and *trip* as *rip*; negation and sarcasm are ignored. Treat the bullish/bearish counts as a rough signal.
- **Ticker extraction favours precision.** Lowercase mentions (`nvda`) and article-like uses of one-letter symbols (`A company`) are skipped, so some genuine mentions are missed.
- **Coverage is limited by design.** Only six subreddits, the hot/top listings, and a top-N slice per subreddit are embedded, so answers reflect high-engagement discussion rather than everything posted.
- **Answers come from a small local model.** They can be wrong or miss context; check the listed sources.
- This is a personal research tool, not investment advice.

## Project structure

```
scripts/
  reddit_scraper.py          # Reddit API scraper (PRAW)
  reddit_postprocess.py      # Ticker extraction and sentiment tagging
  build_embedding_queue.py   # Selects content for embedding
  embed_to_chroma.py         # Embeds into ChromaDB
  refresh_tickers.py         # Updates the ticker reference list from Nasdaq
  initialize_duckdb.py       # Creates the DuckDB schema
  ask_llama.py               # CLI interface to the RAG pipeline
  search_chroma.py           # CLI search against ChromaDB

streamlit/
  app_streamlit.py           # Main dashboard
  finance_utils.py           # yfinance helpers
  how_to_streamlit.txt       # Deployment notes (nginx + systemd)

flask/                       # Earlier Dash dashboard prototype
notebooks/                   # DuckDB exploration notebook
tests/                       # Offline unit tests
run_daily.sh                 # Daily pipeline runner

data/                        # Local only; contents are git-ignored
  reddit.duckdb              # Main database (created by initialize_duckdb.py)
  chroma/                    # ChromaDB vector store (created by embed_to_chroma.py)

logs/                        # Daily pipeline logs
```
