"""Search scraped research papers from the terminal."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sqlite3
import sys


PROJECT_DIR = Path(__file__).resolve().parents[1]
CLI_SEARCH_METHOD = "hybrid"
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from cli.engine import PaperSearch
from cli.ui import TerminalUI


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search scraped research papers with hybrid retrieval."
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Search query. Omit it to start an interactive session.",
    )
    parser.add_argument(
        "--top-k",
        type=positive_int,
        default=5,
        metavar="N",
        help="Number of papers to display (default: 5).",
    )
    parser.add_argument(
        "--no-spell-correction",
        action="store_true",
        help="Hide spelling suggestions.",
    )
    return parser.parse_args()


def run_query(
    ui: TerminalUI,
    engine: PaperSearch,
    query: str,
    top_k: int,
    spell_correction: bool,
) -> int | None:
    method = CLI_SEARCH_METHOD
    query = query.strip()
    if not query:
        ui.error("Enter a non-empty search query.")
        return 2

    try:
        search_query, suggestions, spellcheck_available = engine.prepare_query(
            query, spell_correction
        )
        ui.show_spelling_suggestions(
            suggestions,
            available=spellcheck_available,
            enabled=spell_correction,
        )
        if spellcheck_available and spell_correction and suggestions:
            suggestions_by_word = defaultdict(list)
            for suggestion in suggestions:
                suggestions_by_word[str(suggestion["query_word"])].append(
                    suggestion
                )

            accepted_corrections = {}
            for word, candidates in suggestions_by_word.items():
                while True:
                    try:
                        choice = input(
                            ui.spelling_choice_prompt(word, len(candidates))
                        ).strip()
                    except EOFError:
                        choice = ""

                    if not choice:
                        break
                    if choice.isdigit() and 1 <= int(choice) <= len(candidates):
                        accepted_corrections[word] = candidates[int(choice) - 1][
                            "suggestion"
                        ]
                        break
                    ui.error(
                        f"Choose a number from 1 to {len(candidates)}, "
                        "or press Enter to keep the original word."
                    )

            search_query = engine.apply_query_corrections(
                query,
                accepted_corrections,
            )

        ui.show_query(search_query, method)
        results = engine.search(search_query, method, top_k)
        query_weights = engine.query_term_weights(search_query)
        snippets = engine.snippets_for_results(
            results,
            search_query,
            query_weights,
            max_chars=max(80, ui.width * 3),
        )
    except KeyboardInterrupt:
        print("\n  " + ui.paint("Search session closed.", "muted"))
        return None
    except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
        ui.error(str(exc))
        return 1

    ui.show_results(
        results,
        engine.paper_labels,
        snippets,
        method,
    )
    return 0


def run_interactive(
    ui: TerminalUI,
    engine: PaperSearch,
    top_k: int,
    spell_correction: bool,
) -> int:
    while True:
        ui.banner(
            paper_count=len(engine.paper_labels),
            passage_count=len(engine.passages),
            method=CLI_SEARCH_METHOD,
            spell_correction=spell_correction,
        )
        try:
            query = input(ui.prompt(CLI_SEARCH_METHOD)).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  " + ui.paint("Search session closed.", "muted"))
            return 0

        command = query.casefold()
        if command in {"/exit", "/quit"}:
            print("\n  " + ui.paint("Search session closed.", "muted"))
            return 0
        if command == "/help":
            print()
            for command_name, description in [
                ("/spell on|off", "toggle spelling suggestions"),
                ("/exit", "close the search session"),
            ]:
                print(f"  {command_name:<14} {description}")
            print()
            continue
        if command == "/method" or command.startswith("/method "):
            ui.error("The CLI uses Hybrid retrieval for every search.")
            continue
        if command.startswith("/spell "):
            setting = command.split(maxsplit=1)[1]
            if setting not in {"on", "off"}:
                ui.error("Use /spell on or /spell off.")
                continue
            spell_correction = setting == "on"
            state = "on" if spell_correction else "off"
            tone = "teal" if spell_correction else "error"
            print(
                "  Spelling suggestions: "
                + ui.paint(state.upper(), tone, bold=True)
                + "\n"
            )
            continue
        if command == "/spell":
            ui.error("Add a value after the command. Use /help to see examples.")
            continue

        if run_query(ui, engine, query, top_k, spell_correction) is None:
            return 0


def main() -> int:
    args = parse_args()
    ui = TerminalUI()
    try:
        engine = PaperSearch()
    except (OSError, sqlite3.Error, ValueError) as exc:
        ui.error(str(exc))
        return 1

    spell_correction = not args.no_spell_correction
    if args.query:
        ui.banner(
            paper_count=len(engine.paper_labels),
            passage_count=len(engine.passages),
            method=CLI_SEARCH_METHOD,
            spell_correction=spell_correction,
        )
        result = run_query(
            ui,
            engine,
            " ".join(args.query),
            args.top_k,
            spell_correction,
        )
        return 0 if result is None else result

    return run_interactive(
        ui,
        engine,
        args.top_k,
        spell_correction,
    )


if __name__ == "__main__":
    raise SystemExit(main())
