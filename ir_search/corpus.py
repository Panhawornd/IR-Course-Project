from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
import re
import sqlite3

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_DIR / "db" / "papers.db"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.casefold())


def document_id_map(paper_ids: Iterable[int]) -> dict[int, str]:
    """Return stable display labels for the supplied scraped paper IDs."""
    ordered_ids = sorted({int(paper_id) for paper_id in paper_ids})
    return {
        paper_id: f"d{position:02d}"
        for position, paper_id in enumerate(ordered_ids, start=1)
    }


def load_passages() -> pd.DataFrame:
    if not DB_PATH.is_file():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    query = """
        SELECT
            papers.paper_id,
            papers.title,
            papers.authors,
            papers.publication_year,
            papers.source_url,
            papers.pdf_url,
            passages.passage_id,
            passages.passage_no,
            passages.text
        FROM papers
        JOIN passages ON passages.paper_id = papers.paper_id
        WHERE papers.source_type IN ('pdf', 'web')
        ORDER BY papers.paper_id, passages.passage_no
    """

    with closing(sqlite3.connect(DB_PATH)) as connection:
        passages = pd.read_sql_query(query, connection)

    if passages.empty:
        raise ValueError(f"No scraped passages found in {DB_PATH}.")

    return passages
