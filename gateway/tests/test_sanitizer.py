"""
Unit tests for Step 2: Prompt Sanitizer (gateway/sanitizer.py).
Run with: pytest gateway/tests/test_sanitizer.py -v
"""

from gateway.sanitizer import sanitize_prompt


def test_please_and_extra_spaces():
    """Required test: removes 'Please' and collapses repeated spaces."""
    assert sanitize_prompt("Please   cancel my order") == "cancel my order"


def test_preserves_dont_negation():
    """Required test: never removes 'don't'."""
    assert sanitize_prompt("don't cancel my order") == "don't cancel my order"


def test_preserves_all_negations_with_fillers():
    """Negation words (not, don't, never, no) must stay intact even when fillers are stripped."""
    assert sanitize_prompt("Please do not cancel my order") == "do not cancel my order"
    assert sanitize_prompt("Could you kindly never share my data") == "never share my data"
    assert sanitize_prompt("Please say no to the upgrade") == "say no to the upgrade"


def test_removes_multiword_fillers_and_newlines():
    """Multi-word filler phrases and repeated newlines/tabs are collapsed."""
    raw = "  I was wondering if   you could kindly\n\n  explain semantic caching  "
    assert sanitize_prompt(raw) == "explain semantic caching"


def test_preserves_numbers_and_amounts():
    """Numbers, dates, and amounts must never be removed."""
    raw = "Could you kindly   transfer 500 to account 9876 on 2026-11-16 please"
    assert sanitize_prompt(raw) == "transfer 500 to account 9876 on 2026-11-16"
