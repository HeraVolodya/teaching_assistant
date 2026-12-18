"""Перевірка розміщення після розкладки — як Claude дивиться на відрендерений слайд.

Рендерер записує для кожного слайда змісту, що на ньому стало (`Placed`): поле,
коробку змісту, панелі, значки. Тут — чисті правила без python-pptx:

  * `sparse` — зміст займає менше `Fill.min_slide` вікна. Рендерер пробує інший
    макет тієї самої родини (`layout.family_alternatives`); не допоміг жоден або
    форма фіксована — `sparse_unavoidable` (INFO, не вада);
  * `overflow` — блок не вмістився в поле навіть на нижніх щаблях (вада рендерера);
  * `empty_panel` — заливка на ≥ 12 % слайда без тексту на ній;
  * `repeat_kind` — два сусідні слайди одного макета (не продовження й не таблиця);
  * `repeat_icon` — той самий значок двічі на одному слайді;
  * `cut_word` — слово ширше за свій рядок навіть на нижньому кеглі й в інших макетах
    ланцюжка: PowerPoint розріже його посеред (вада змісту, не тихий збій).

Хвіст продовження перевіряється так само: перекласти його не можна (R3-8), тож легкий
хвіст — `sparse_unavoidable` з «split part:».

`used` рахується так само, як піксельна метрика (`deck_metrics.py`): вікно — від
низу заголовка до 90 % висоти слайда, по ширині без 4,5 % з кожного боку; заливка
`surface` у зміст не входить (G0-1), тож аудит і пікселі збігаються в межах `calib_tol`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from app.export import theme
from app.export.theme import Box

__all__ = ["FIXED_FORMS", "Finding", "Placed", "check", "share", "share_of", "used"]

# Форми, яких аудит не міняє (R3-1): розріджений такий слайд — `sparse_unavoidable`.
FIXED_FORMS: frozenset[str] = frozenset({"cards", "quote", "takeaways", "two_column", "stat_callout", "table",
                                         "table_chart", "quiz", "figure_text"})
# Сусіди одного макета дозволені: їхній вигляд задають дані.
_REPEAT_OK: frozenset[str] = frozenset({"table", "table_chart", "quiz", "takeaways"})
_EMPTY_PANEL_SHARE = 0.12

Code = Literal["sparse", "sparse_unavoidable", "overflow", "empty_panel", "repeat_kind", "repeat_icon",
               "cut_word"]


@dataclass(frozen=True, slots=True)
class Placed:
    """Що стало на слайді змісту."""

    kind: str
    area: Box
    content: Box                     # виміряна коробка змісту (AL-P-5, G0-1)
    panels: tuple[tuple[Box, bool], ...]
    icons: tuple[str, ...]
    overflow: bool
    number: int = 0                  # номер слайда в колоді
    continuation: bool = False
    exhausted: bool = False          # інші макети родини вже пробувано
    split: bool = False              # частина розділу на кілька слайдів (R3-8)
    cut: bool = False                # слово ширше за свій рядок (AL-C-1)
    dense: bool = False              # частина на щільному кеглі `body_dense` (R3-10)


@dataclass(frozen=True, slots=True)
class Finding:
    slide: int
    code: Code
    detail: str


def _window(area: Box, fill: theme.Fill) -> Box:
    """Вікно змісту піксельної метрики: від низу заголовка (верх поля мінус `gap_s`)."""
    geo = theme.THEME.geometry
    top = area.top - geo.gap_s
    left = fill.window_x * geo.slide_w
    return Box(left, top, geo.slide_w - 2 * left, fill.window_bottom * geo.slide_h - top)


def share(width: float, height: float, area: Box, fill: theme.Fill = theme.THEME.fill) -> float:
    """Частка вікна, яку займе коробка змісту такого розміру (де саме — не важить)."""
    window = _window(area, fill)
    if window.width <= 0 or window.height <= 0:
        return 0.0
    return min(width, window.width) * min(height, window.height) / (window.width * window.height)


def share_of(content: Box, area: Box, fill: theme.Fill = theme.THEME.fill) -> float:
    """Частка вікна під коробкою змісту — з урахуванням того, де вона стоїть."""
    window = _window(area, fill)
    width = min(content.right, window.right) - max(content.left, window.left)
    height = min(content.bottom, window.bottom) - max(content.top, window.top)
    if width <= 0 or height <= 0 or window.width <= 0 or window.height <= 0:
        return 0.0
    return width * height / (window.width * window.height)


def used(p: Placed, fill: theme.Fill = theme.THEME.fill) -> float:
    return share_of(p.content, p.area, fill)


def check(deck: Sequence[Placed], fill: theme.Fill = theme.THEME.fill) -> list[Finding]:
    """Знахідки по колоді: по кожному слайду змісту та по сусідах."""
    geo = theme.THEME.geometry
    findings: list[Finding] = []
    previous: Placed | None = None
    for index, p in enumerate(deck, start=1):
        number = p.number or index
        if p.overflow:
            findings.append(Finding(number, "overflow", f"{p.kind}: блок вищий за поле"))
        if p.cut:
            findings.append(Finding(number, "cut_word",
                                    f"{p.kind}: слово ширше за рядок навіть на нижньому кеглі"))
        if p.kind not in fill.exempt:
            value = used(p, fill)
            if value < fill.min_slide - 1e-9:
                unavoidable = p.exhausted or p.continuation or p.kind in FIXED_FORMS
                code: Code = "sparse_unavoidable" if unavoidable else "sparse"
                prefix = "split part: " if p.split or p.continuation else ""
                findings.append(Finding(number, code,
                                        f"{prefix}{p.kind}: used {value:.3f} < {fill.min_slide:.2f}"))
        for box, has_text in p.panels:
            if not has_text and box.width * box.height >= _EMPTY_PANEL_SHARE * geo.slide_w * geo.slide_h:
                findings.append(Finding(number, "empty_panel", f"{p.kind}: панель без тексту"))
        if (previous is not None and p.kind == previous.kind and not p.continuation
                and p.kind not in _REPEAT_OK):
            findings.append(Finding(number, "repeat_kind", f"{p.kind} поспіль"))
        repeated = sorted({name for name in p.icons if p.icons.count(name) > 1})
        if repeated and p.kind != "takeaways":
            findings.append(Finding(number, "repeat_icon", ", ".join(repeated)))
        previous = p
    return findings
