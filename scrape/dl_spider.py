"""Collect arXiv paper metadata and extract text from linked PDFs."""

from datetime import datetime, timezone
import io
from pathlib import Path
import re
from urllib.parse import urlencode

import scrapy
from pypdf import PdfReader
from scrapy.exceptions import CloseSpider


ATOM_NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


def clean_text(text: str | None) -> str:
    """Normalize extracted text and repair words split at line hyphens."""
    text = re.sub(r"-\s*\n\s*(\w)", r"\1", text or "")
    return re.sub(r"\s+", " ", text).strip()


class ArxivPaperSpider(scrapy.Spider):
    name = "arxiv_papers"
    allowed_domains = ["export.arxiv.org", "arxiv.org"]

    custom_settings = {
        "CONCURRENT_REQUESTS": 1,
        "CONCURRENT_REQUESTS_PER_DOMAIN": 1,
        "DOWNLOAD_DELAY": 15,
        "DOWNLOAD_DELAY_JITTER": 0,
        "DOWNLOAD_TIMEOUT": 120,
        "RETRY_TIMES": 3,
        "ROBOTSTXT_OBEY": True,
        "USER_AGENT": "IR-Lab student research project",
        "FEED_EXPORT_ENCODING": "utf-8",
        "LOG_LEVEL": "INFO",
    }

    def __init__(
        self,
        query: str = "deep learning",
        limit: int | str = 100,
        pdf_dir: str = "pdfs",
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.query = query.strip()
        self.limit = int(limit)
        if not self.query:
            raise ValueError("query must not be empty.")
        if self.limit <= 0:
            raise ValueError("limit must be a positive integer.")

        self.max_candidates = min(self.limit * 2 + 10, 2000)
        self.pdf_dir = Path(pdf_dir)
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.requested_ids: set[str] = set()
        self.saved = 0

    async def start(self):
        params = {
            "search_query": f'all:"{self.query}"',
            "start": 0,
            "max_results": self.max_candidates,
            "sortBy": "relevance",
        }
        url = f"https://export.arxiv.org/api/query?{urlencode(params)}"
        yield scrapy.Request(
            url,
            callback=self.parse_search,
            errback=self.log_request_failure,
            meta={
                "download_slot": "arxiv.org",
                # The official API has its own terms and rate limit; Scrapy still
                # applies robots.txt rules to the linked arXiv PDF requests.
                "dont_obey_robotstxt": True,
            },
        )

    def parse_search(self, response):
        entries = response.xpath("//atom:entry", namespaces=ATOM_NAMESPACES)
        self.logger.info("arXiv returned %d entries", len(entries))

        for entry in entries:
            abstract_url = entry.xpath(
                "atom:id/text()", namespaces=ATOM_NAMESPACES
            ).get()
            pdf_url = entry.xpath(
                "atom:link[@title='pdf']/@href", namespaces=ATOM_NAMESPACES
            ).get()
            if not abstract_url or not pdf_url:
                continue

            arxiv_id = abstract_url.rsplit("/abs/", 1)[-1].strip()
            if not arxiv_id or arxiv_id in self.requested_ids:
                continue

            self.requested_ids.add(arxiv_id)
            metadata = {
                "arxiv_id": arxiv_id,
                "title": clean_text(
                    entry.xpath("atom:title/text()", namespaces=ATOM_NAMESPACES).get()
                ),
                "authors": entry.xpath(
                    "atom:author/atom:name/text()", namespaces=ATOM_NAMESPACES
                ).getall(),
                "abstract": clean_text(
                    entry.xpath("atom:summary/text()", namespaces=ATOM_NAMESPACES).get()
                ),
                "published": entry.xpath(
                    "atom:published/text()", namespaces=ATOM_NAMESPACES
                ).get(),
                "updated": entry.xpath(
                    "atom:updated/text()", namespaces=ATOM_NAMESPACES
                ).get(),
                "categories": entry.xpath(
                    "atom:category/@term", namespaces=ATOM_NAMESPACES
                ).getall(),
                "doi": entry.xpath(
                    "arxiv:doi/text()", namespaces=ATOM_NAMESPACES
                ).get(),
                "abs_url": abstract_url,
                "pdf_url": pdf_url.replace("http://", "https://", 1),
            }

            yield scrapy.Request(
                metadata["pdf_url"],
                callback=self.parse_pdf,
                errback=self.log_request_failure,
                cb_kwargs={"metadata": metadata},
                meta={"download_slot": "arxiv.org"},
            )

            if len(self.requested_ids) >= self.max_candidates:
                break

    def parse_pdf(self, response, metadata):
        if self.saved >= self.limit:
            raise CloseSpider("paper limit reached")

        if b"%PDF-" not in response.body[:1024]:
            self.logger.warning("Response was not a PDF: %s", response.url)
            return

        try:
            reader = PdfReader(io.BytesIO(response.body), strict=False)
        except Exception as exc:
            self.logger.warning("Could not open %s: %s", response.url, exc)
            return

        page_texts = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                page_texts.append(clean_text(page.extract_text()))
            except Exception as exc:
                self.logger.warning(
                    "Could not extract page %d from %s: %s",
                    page_number,
                    response.url,
                    exc,
                )
                page_texts.append("")

        full_text = "\n\n".join(text for text in page_texts if text)
        if len(full_text) < 500:
            self.logger.warning("Too little extractable text in %s", response.url)
            return

        safe_id = re.sub(r"[^\w.-]", "_", metadata["arxiv_id"])
        pdf_path = self.pdf_dir / f"{safe_id}.pdf"
        pdf_path.write_bytes(response.body)

        self.saved += 1
        collected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        yield {
            **metadata,
            "pdf_path": str(pdf_path.resolve()),
            "num_pages": len(reader.pages),
            "num_words": len(full_text.split()),
            "full_text": full_text,
            "collected_at": collected_at,
            "extracted_at": collected_at,
        }

    def log_request_failure(self, failure):
        self.logger.warning("Request failed: %s", failure.request.url)
