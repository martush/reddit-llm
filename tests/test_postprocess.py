"""
Offline checks for the rule-based parts of scripts/reddit_postprocess.py.
Synthetic text only; no Reddit API, no network, no models.

Run from the repository root:
  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reddit_postprocess import detect_direction, extract_tickers_wsb, filter_real_tickers  # noqa: E402


class TestTickerExtraction(unittest.TestCase):
    def test_dollar_prefix_is_always_accepted(self):
        self.assertEqual(extract_tickers_wsb("Loading up on $NVDA before earnings"), {"NVDA": "dollar"})

    def test_all_caps_with_trading_context(self):
        self.assertEqual(extract_tickers_wsb("TSLA shares look overvalued"), {"TSLA": "caps_context"})

    def test_lowercase_words_are_not_tickers(self):
        self.assertEqual(extract_tickers_wsb("nice gold chain"), {})

    def test_reserved_acronym_needs_dollar(self):
        self.assertEqual(extract_tickers_wsb("I think AI is overhyped"), {})
        self.assertEqual(extract_tickers_wsb("$AI earnings tomorrow"), {"AI": "dollar"})

    def test_blacklisted_acronym_is_skipped(self):
        self.assertEqual(extract_tickers_wsb("The CEO of AMD said revenue is up"), {"AMD": "caps_context"})

    def test_article_a_is_not_a_ticker(self):
        self.assertEqual(extract_tickers_wsb("A company I like"), {})

    def test_ambiguous_word_needs_repetition_or_context(self):
        self.assertEqual(extract_tickers_wsb("GOOD GOOD stuff"), {"GOOD": "caps_repeat"})
        self.assertEqual(extract_tickers_wsb("GOOD morning"), {})


class TestDirection(unittest.TestCase):
    def test_bullish(self):
        self.assertEqual(detect_direction("Loading up on calls, this will moon"), ("bullish", 1.0))

    def test_bearish(self):
        self.assertEqual(detect_direction("Overvalued, expecting a crash"), ("bearish", 1.0))

    def test_no_keywords_is_neutral(self):
        self.assertEqual(detect_direction("Quarterly results are out"), ("neutral", 0.0))


class TestValidationAgainstTickerTable(unittest.TestCase):
    def test_only_known_symbols_survive(self):
        con = duckdb.connect(":memory:")
        con.execute("CREATE TABLE tickers (ticker TEXT PRIMARY KEY, name TEXT)")
        con.executemany("INSERT INTO tickers VALUES (?, ?)", [("NVDA", "NVIDIA"), ("TSLA", "Tesla")])
        self.assertEqual(filter_real_tickers(con, ["NVDA", "TSLA", "ZZZZ"]), {"NVDA", "TSLA"})
        con.close()


if __name__ == "__main__":
    unittest.main()
