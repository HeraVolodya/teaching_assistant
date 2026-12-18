"""Count-mode invariants over every fixture deck and the live user text (automation-qa, TASK-20261213).

For each text and each kind of target (exact N, a range, an open upper bound) the deck must obey the
contract of the fit, whatever the layout choices were:
  * the file has exactly `stats.total` slides;
  * more than `hi` slides only with an `over*` / `extra` reason, fewer than `lo` only with `short`;
  * with no reason at all the total lies in [lo, hi] (the fill-up never goes above `hi`).
A 1152-render sweep over the 36 replay first texts and 30 rewrites found no violation; this keeps the
same property on the repository's own fixtures.
"""

from __future__ import annotations

import io

import pytest
from pptx import Presentation

from app.export.intent import SlideTarget
from tests.test_export_render import DECKS
from tests.test_export_render_count import TOPO_SOURCES, TOPO_USER, _reasons, _render

_OVER = ("over", "over_quiz", "over_sources", "extra")
TEXTS = {**{f"fx-{name}": (text, None) for name, text in DECKS.items()}, "user": (TOPO_USER, TOPO_SOURCES)}
TARGETS = [SlideTarget(n, n, n) for n in (2, 3, 4, 5, 6, 8, 10, 12)] + [
    SlideTarget(5, 7, 7), SlideTarget(2, 6, 6), SlideTarget(5, 12, 5, open_hi=True),
    SlideTarget(10, 12, 10, open_hi=True)]


@pytest.mark.parametrize("target", TARGETS, ids=lambda t: f"{t.lo}-{t.hi}{'+' if t.open_hi else ''}")
@pytest.mark.parametrize("name", TEXTS)
def test_кількість_слайдів_за_контрактом_підгонки(name: str, target: SlideTarget) -> None:
    text, sources = TEXTS[name]
    rendered = _render(text, target, sources) if sources else _render(text, target)
    stats = rendered.stats
    total = stats["total"]
    assert len(Presentation(io.BytesIO(rendered.data)).slides) == total
    if total > target.hi:
        assert any(key in stats for key in _OVER), stats
    if total < target.lo:
        assert "short" in stats, stats
    if not _reasons(stats):
        assert target.lo <= total <= target.hi, stats
