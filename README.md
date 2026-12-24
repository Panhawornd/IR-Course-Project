# Research paper search project

The project stores the SQLite database in `db/`, reusable retrieval code in `ir_search/`, and runnable walkthroughs in `notebooks/`.

```text
Project/
├── db/
│   └── papers.db
├── cli/
│   ├── app.py
│   ├── engine.py
│   └── ui.py
├── ir_search/
│   ├── __init__.py
│   ├── corpus.py
│   ├── evaluation.py
│   ├── keyword_search.py
│   ├── ranking.py
│   ├── semantic_search.py
│   └── spelling.py
├── notebooks/
│   ├── sqlite-db.ipynb
│   ├── keyword-retrieval.ipynb
│   ├── spell-correction.ipynb
│   ├── semantic-search.ipynb
│   └── evaluation.ipynb
├── scrape/
│   ├── deep_learning_pdf_scraper.ipynb
│   ├── dl_spider.py
│   ├── data/       # generated JSON Lines manifests
│   ├── pdfs/       # downloaded research copies
│   └── pdfs_test/  # small-crawl samples
├── requirements.txt
└── README.md
```

## Run the project workflow

1. Open the `Project` folder in the editor and select its Python environment.
2. Install dependencies from that same environment with `python -m pip install -r requirements.txt`.
3. Run `notebooks/sqlite-db.ipynb` to create the SQLite schema.
4. Run `scrape/deep_learning_pdf_scraper.ipynb` and execute its `Import papers and passages into SQLite` cell. `USE_SAVED_COLLECTION = True` keeps live crawling off and imports up to 100 papers from `scrape/data/arxiv_papers.jsonl`. The import replaces the old corpus transactionally, preserves evaluation labels for papers still present, and reports the final count.
5. Rerun the `Seed the evaluation set` cell in `notebooks/sqlite-db.ipynb`. It ensures the 18 fixed queries and 43 saved query?paper judgements are in SQLite. The cell is safe to rerun and requires the papers from the saved project collection.
6. Run `notebooks/spell-correction.ipynb` to build the vocabulary, inspect suggestions, and measure typo correction.
7. Run `notebooks/keyword-retrieval.ipynb` and `notebooks/semantic-search.ipynb` to compare TF-IDF, BM25, semantic, and hybrid search.
8. Run `notebooks/evaluation.ipynb` to evaluate the queries and relevance judgements stored in SQLite. Add relevance judgements in SQLite for new papers before evaluating them.

The saved relevance labels are based on paper titles and abstracts. Review them manually before presenting metrics as final findings. Labels for papers that do not appear in a replacement collection are removed; add new query judgements directly to the SQLite tables when needed. The controlled typo experiment measures the listed typo cases and does not replace testing with real user queries.

The saved-collection setting skips live crawling. The database changes only when the import cell runs; that cell replaces its corpus with at most 100 saved papers, keeps labels for papers that remain, and removes labels for papers no longer present. It clears spelling frequencies, so run the spelling notebook again before evaluating. To preserve the old corpus and its evaluation, use a separate database.

Notebook result tables use readable document labels (`d01`, `d02`, ...). These are display labels only; SQLite continues to use numeric `paper_id` values for joins and evaluation.
