"""Terminal formatting for the research-paper search CLI."""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
import textwrap


METHOD_LABELS = {
    "tfidf": "TF-IDF",
    "bm25": "BM25",
    "semantic": "Semantic",
    "hybrid": "Hybrid",
}


class TerminalUI:
    """Render search controls and results in a compact terminal layout."""

    ASCII_BORDER = {
        "top": ("+", "-", "+"),
        "middle": ("+", "-", "+"),
        "bottom": ("+", "-", "+"),
        "vertical": "|",
    }
    UNICODE_BORDER = {
        "top": ("\u256d", "\u2500", "\u256e"),
        "middle": ("\u251c", "\u2500", "\u2524"),
        "bottom": ("\u2570", "\u2500", "\u256f"),
        "vertical": "\u2502",
    }
    UNICODE_BORDER_SYMBOLS = "\u256d\u2500\u256e\u2502\u2570\u256f\u251c\u2524"

    PALETTE = {
        "accent": (138, 180, 248),
        "bright": (210, 227, 252),
        "text": (232, 234, 237),
        "muted": (154, 160, 166),
        "teal": (129, 201, 149),
        "peach": (255, 183, 142),
        "warning": (253, 214, 99),
        "error": (242, 139, 130),
    }

    def __init__(self) -> None:
        self._configure_output_encoding()
        self.use_color = sys.stdout.isatty()
        self.border = (
            self.UNICODE_BORDER
            if self._supports_unicode_border()
            else self.ASCII_BORDER
        )
        columns = shutil.get_terminal_size((80, 24)).columns
        self.width = max(40, min(columns - 4, 92))
        if self.use_color:
            self._enable_windows_ansi()

    @staticmethod
    def _configure_output_encoding() -> None:
        for stream in (sys.stdout, sys.stderr):
            reconfigure = getattr(stream, "reconfigure", None)
            if reconfigure is None:
                continue
            try:
                reconfigure(errors="replace")
            except (OSError, ValueError):
                pass

    @staticmethod
    def _enable_windows_ansi() -> None:
        if os.name != "nt":
            return
        try:
            kernel32 = ctypes.windll.kernel32
            output_handle = kernel32.GetStdHandle(-11)
            mode = ctypes.c_uint()
            if kernel32.GetConsoleMode(output_handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(output_handle, mode.value | 0x0004)
        except (AttributeError, OSError):
            pass

    @classmethod
    def _supports_unicode_border(cls) -> bool:
        encoding = getattr(sys.stdout, "encoding", None)
        if not encoding:
            return False
        try:
            cls.UNICODE_BORDER_SYMBOLS.encode(encoding)
        except (LookupError, UnicodeEncodeError):
            return False
        return True

    @property
    def content_width(self) -> int:
        return self.width - 4 - 2 * len(self.border["vertical"])

    def paint(self, value: str, tone: str = "text", bold: bool = False) -> str:
        if not self.use_color:
            return value
        red, green, blue = self.PALETTE[tone]
        weight = "1;" if bold else ""
        return f"\033[{weight}38;2;{red};{green};{blue}m{value}\033[0m"

    def chip(self, value: str, tone: str = "accent") -> str:
        if not self.use_color:
            return f"[{value}]"
        red, green, blue = self.PALETTE[tone]
        return (
            f"\033[1;38;2;24;31;43;48;2;{red};{green};{blue}m"
            f" {value} \033[0m"
        )

    def _write_panel_line(self, styled: str, visible_length: int) -> None:
        padding = " " * max(0, self.content_width - visible_length)
        vertical = self.border["vertical"]
        left_edge = self.paint(f"  {vertical} ", "accent")
        right_edge = self.paint(f" {vertical}", "accent")
        print(f"{left_edge}{styled}{padding}{right_edge}")

    def _panel_row(
        self,
        value: str,
        tone: str = "text",
        bold: bool = False,
    ) -> None:
        for line in textwrap.wrap(value, width=self.content_width) or [""]:
            self._write_panel_line(self.paint(line, tone, bold), len(line))

    def _frame(self, position: str) -> None:
        left, horizontal, right = self.border[position]
        horizontal_width = self.width - 2 - len(left) - len(right)
        line = "  " + left + horizontal * horizontal_width + right
        print(self.paint(line, "accent"))

    def _panel_header(self, label: str, detail: str = "") -> None:
        self._frame("top")
        header = f"{label}  {detail}".strip()
        self._panel_row(header, "bright", bold=True)
        self._frame("middle")

    def banner(
        self,
        paper_count: int,
        passage_count: int,
        method: str,
        spell_correction: bool,
    ) -> None:
        self._frame("top")
        brand = (
            self.paint("PAPER SEARCH", "accent", bold=True)
            + "  "
            + self.paint("RETRIEVAL CONSOLE", "muted")
        )
        self._write_panel_line(brand, len("PAPER SEARCH  RETRIEVAL CONSOLE"))
        self._panel_row(
            f"Scraped research collection | {paper_count:,} papers | "
            f"{passage_count:,} searchable passages",
            "muted",
        )
        self._frame("middle")

        spell_tone = "teal" if spell_correction else "error"
        status = (
            self.chip(METHOD_LABELS[method])
            + "  "
            + self.chip(
                f"SPELL SUGGESTIONS {'ON' if spell_correction else 'OFF'}",
                spell_tone,
            )
        )
        visible_status = (
            f"[{METHOD_LABELS[method]}]  "
            f"[SPELL SUGGESTIONS {'ON' if spell_correction else 'OFF'}]"
        )
        self._write_panel_line(status, len(visible_status))
        self._frame("middle")
        self._panel_row("SEARCH", "accent", bold=True)
        self._panel_row(
            "Enter a topic. Use /help for controls or /exit to close.",
            "muted",
        )
        self._frame("bottom")
        print()

    def show_query(self, query: str, method: str) -> None:
        self._panel_header("SEARCH METHOD", METHOD_LABELS[method].upper())
        self._panel_row(query, "text", bold=True)
        self._frame("bottom")
        print()

    def show_spelling_suggestions(
        self,
        suggestions: list[dict[str, object]],
        *,
        available: bool,
        enabled: bool,
    ) -> None:
        if not enabled:
            return
        if not available:
            self._panel_header("SPELLING", "VOCABULARY UNAVAILABLE")
            self._panel_row(
                "Suggestions are unavailable; search uses the original wording.",
                "warning",
            )
            self._frame("bottom")
            return
        if not suggestions:
            return

        self._panel_header("SPELLING SUGGESTIONS", "SELECT OR KEEP")
        grouped_suggestions: dict[str, list[dict[str, object]]] = {}
        for item in suggestions:
            word = str(item["query_word"])
            grouped_suggestions.setdefault(word, []).append(item)

        for word, candidates in grouped_suggestions.items():
            self._panel_row(word, "bright", bold=True)
            for choice, item in enumerate(candidates, start=1):
                self._panel_row(
                    f"  {choice}. {item['suggestion']}",
                    "peach",
                )
        self._panel_row("Press Enter at a prompt to keep the original word.", "muted")
        self._frame("bottom")

    def spelling_choice_prompt(self, word: str, option_count: int) -> str:
        return self.paint(
            f"  Correct '{word}'? Choose 1-{option_count}, or Enter to keep: ",
            "accent",
            bold=True,
        )

    def show_results(
        self,
        results,
        paper_labels: dict[int, str],
        snippets: dict[int, tuple[str, bool]],
        method: str,
    ) -> None:
        if results.empty:
            self._panel_header("SEARCH RESULTS", "NO MATCHES")
            self._panel_row("Try a broader topic or another retrieval method.", "muted")
            self._frame("bottom")
            return

        results_heading = (
            f"{len(results)} PAPER RESULTS  {METHOD_LABELS[method].upper()} | "
            "SCORE BAR IS RELATIVE TO THIS LIST"
        )
        for line in textwrap.wrap(results_heading, width=self.width - 2):
            print("  " + self.paint(line, "bright", bold=True))
        scores = [float(score) for score in results["score"]]
        lowest_score = min(scores)
        highest_score = max(scores)
        score_range = highest_score - lowest_score
        bar_width = min(24, max(12, self.content_width // 3))

        for position, row in enumerate(results.itertuples(index=False), start=1):
            paper_id = int(row.paper_id)
            doc_id = paper_labels.get(paper_id, f"paper-{paper_id}")
            score = float(row.score)
            relative_score = (
                1.0 if score_range == 0 else (score - lowest_score) / score_range
            )
            filled = round(relative_score * bar_width)
            bar = "=" * filled + "-" * (bar_width - filled)

            self._frame("top")
            score_text = f"SCORE {score:.4f}"
            header_chip = self.chip(f"{position:02d}")
            header = f" [{position:02d}]  {doc_id}  {score_text}"
            header_styled = (
                " "
                + header_chip
                + "  "
                + self.paint(doc_id, "bright", bold=True)
                + "  "
                + self.paint(score_text, "muted")
            )
            self._write_panel_line(header_styled, len(header))

            title = str(row.title) if self._has_value(row.title) else "Untitled paper"
            self._panel_row(title, "text", bold=True)

            details = []
            if self._has_value(row.authors):
                details.append(str(row.authors))
            if self._has_value(row.publication_year):
                details.append(str(int(row.publication_year)))
            if details:
                self._panel_row(" | ".join(details), "muted")
            self._panel_row(f"RELATIVE SCORE  [{bar}]", "teal")

            snippet, exact_match = snippets[paper_id]
            snippet_label = "QUERY MATCH" if exact_match else "PASSAGE CONTEXT"
            self._panel_row(snippet_label, "accent", bold=True)
            self._panel_row(snippet, "text")

            source_url = getattr(row, "source_url", None)
            if self._has_value(source_url):
                self._panel_row(f"SOURCE  {source_url}", "muted")
            self._frame("bottom")
        print()

    @staticmethod
    def _has_value(value) -> bool:
        return value is not None and str(value).strip().casefold() not in {
            "",
            "nan",
            "<na>",
        }

    def prompt(self, method: str) -> str:
        return (
            self.paint("  SEARCH", "accent", bold=True)
            + " "
            + self.paint(f"[{METHOD_LABELS[method].upper()}]", "muted")
            + self.paint(" > ", "bright", bold=True)
        )

    def error(self, message: str) -> None:
        print(self.paint(f"\n  ERROR  {message}", "error", bold=True), file=sys.stderr)
