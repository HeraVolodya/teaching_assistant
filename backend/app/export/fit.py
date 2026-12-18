"""Вимірювання тексту без шрифту: чи вміститься абзац і яким кеглем.

Ширини гліфів узято під час розробки з таблиць самого шрифту Carlito, метрично
сумісного з Calibri (`assets/fonts/calibri-metrics.json`, див. README.txt поруч).
Тож тут — чистий Python: той самий результат на Windows, macOS і в CI, і жоден
файл шрифту не постачається. Символ, якого в таблиці немає (☰, стрілки),
міряється шириною найширшої літери — із запасом.

Модель абзацу збігається з тією, яку рендерер явно записує в кожен абзац
(`theme.Geometry`): інтервал 100 % (рядок = 1.22 кегля), spcBef 0, spcAft,
відступ рівня лише в абзаців із маркером, поля рамки 0.1 / 0.05 дюйма.
Корисна ширина рядка множиться на 0.96 — запас на кернінг і округлення.

Перенос — лише на пробілах (PowerPoint ще й після дефіса, тобто ми рахуємо
рядків не менше, ніж він). Слово, довше за рядок, ріжеться посимвольно, як і
в PowerPoint.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from functools import lru_cache
from importlib import resources

from app.export.theme import THEME, level_size

__all__ = [
    "Paragraph",
    "balanced_chunks",
    "block_height_in",
    "fit_size",
    "line_count",
    "paragraph_height_in",
    "text_width_pt",
    "usable_width_in",
    "wrap",
]

# Пробіли, на яких PowerPoint переносить рядок. Нерозривні (U+00A0, U+202F,
# U+2007) — частина слова: «15 км» не розривається.
_BREAK = re.compile("[ \t\u2000-\u2006\u2008-\u200b]+")
_EPS = 1e-9


@lru_cache(maxsize=1)
def _metrics() -> tuple[int, dict[str, int], dict[str, int], int, int]:
    path = resources.files("app.export").joinpath("assets", "fonts", "calibri-metrics.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    regular: dict[str, int] = data["regular"]
    bold: dict[str, int] = data["bold"]
    widest_regular = max(w for ch, w in regular.items() if ch.isalpha())
    widest_bold = max(w for ch, w in bold.items() if ch.isalpha())
    return int(data["units_per_em"]), regular, bold, widest_regular, widest_bold


@lru_cache(maxsize=8192)
def _units(text: str, bold: bool) -> int:
    _, regular, bold_table, widest_regular, widest_bold = _metrics()
    table, widest = (bold_table, widest_bold) if bold else (regular, widest_regular)
    return sum(table.get(ch, widest) for ch in text)


def text_width_pt(text: str, size: float, *, bold: bool = False) -> float:
    """Ширина рядка в пунктах при заданому кеглі."""
    return _units(text, bold) * size / _metrics()[0]


def usable_width_in(frame_width_in: float, level: int | None = None) -> float:
    """Ширина під текст: рамка без полів і без відступу рівня, із запасом 0.96."""
    geo = THEME.geometry
    indent = geo.mar_l[level] if level is not None else 0.0
    return (frame_width_in - 2 * geo.inset_x - indent) * geo.width_factor


def _split_word(word: str, size: float, max_pt: float, bold: bool) -> list[str]:
    pieces: list[str] = []
    current = ""
    for ch in word:
        if current and text_width_pt(current + ch, size, bold=bold) > max_pt + _EPS:
            pieces.append(current)
            current = ch
        else:
            current += ch
    return [*pieces, current] if current else pieces


def wrap(text: str, size: float, width_in: float, *, bold: bool = False) -> list[str]:
    """Розбити текст на рядки шириною `width_in` дюймів (жадібно, як PowerPoint)."""
    max_pt = width_in * 72
    words = [w for w in _BREAK.split(text.strip()) if w]
    if not words:
        return [""]
    space = text_width_pt(" ", size, bold=bold)
    lines: list[str] = []
    current = ""
    current_pt = 0.0
    for word in words:
        word_pt = text_width_pt(word, size, bold=bold)
        if current and current_pt + space + word_pt <= max_pt + _EPS:
            current, current_pt = f"{current} {word}", current_pt + space + word_pt
            continue
        if current:
            lines.append(current)
        if word_pt > max_pt + _EPS:
            *full, current = _split_word(word, size, max_pt, bold)
            lines.extend(full)
            current_pt = text_width_pt(current, size, bold=bold)
        else:
            current, current_pt = word, word_pt
    lines.append(current)
    return lines


def line_count(text: str, size: float, frame_width_in: float, *, level: int | None = None,
               bold: bool = False) -> int:
    return len(wrap(text, size, usable_width_in(frame_width_in, level), bold=bold))


def _line_in(size: float) -> float:
    return THEME.geometry.line_factor * size / 72


def paragraph_height_in(text: str, size: float, frame_width_in: float, *, level: int | None = 0,
                        bold: bool = False, space_after_pt: float) -> float:
    """Висота абзацу з його spcAft. `level=None` — абзац без маркера (без відступу)."""
    lines = line_count(text, size, frame_width_in, level=level, bold=bold)
    return lines * _line_in(size) + space_after_pt / 72


# Абзац рамки: (текст, рівень) або (текст, рівень, жирний) — підзаголовок чи
# термін серед звичайних абзаців. `level=None` — абзац без маркера.
Paragraph = tuple[str, int | None] | tuple[str, int | None, bool]


def _unpack(paragraph: Paragraph, bold: bool) -> tuple[str, int | None, bool]:
    if len(paragraph) == 3:
        return paragraph[0], paragraph[1], paragraph[2]
    return paragraph[0], paragraph[1], bold


def block_height_in(paragraphs: Sequence[Paragraph], size: float, frame_width_in: float, *,
                    bold: bool = False, space_after_pt: float) -> float:
    """Висота рамки з абзацами: сума абзаців без spcAft останнього плюс поля.

    Підпункт (рівень 1) — на щабель шкали тексту нижче, не менше 14 pt.
    """
    if not paragraphs:
        return 2 * THEME.geometry.inset_y
    total = 0.0
    for paragraph in paragraphs:
        text, level, is_bold = _unpack(paragraph, bold)
        total += paragraph_height_in(text, level_size(int(size), level), frame_width_in, level=level,
                                     bold=is_bold, space_after_pt=space_after_pt)
    return total - space_after_pt / 72 + 2 * THEME.geometry.inset_y


def _block_lines(paragraphs: Sequence[Paragraph], size: float, frame_width_in: float, bold: bool) -> int:
    count = 0
    for paragraph in paragraphs:
        text, level, is_bold = _unpack(paragraph, bold)
        count += line_count(text, level_size(int(size), level), frame_width_in, level=level, bold=is_bold)
    return count


def fit_size(paragraphs: Sequence[Paragraph], scale: Sequence[int], frame_width_in: float,
             frame_height_in: float, *, bold: bool = False, max_lines: int | None = None,
             space_after_pt: float) -> int | None:
    """Найбільший кегль шкали, за якого текст уміщується в рамку; None — не вміщується й на підлозі."""
    for size in scale:
        if block_height_in(paragraphs, size, frame_width_in, bold=bold,
                           space_after_pt=space_after_pt) > frame_height_in + _EPS:
            continue
        if max_lines is not None and _block_lines(paragraphs, size, frame_width_in, bold) > max_lines:
            continue
        return size
    return None


def balanced_chunks(weights: Sequence[float], capacity: float, max_items: int) -> list[list[int]]:
    """Поділити пункти (за порядком) на найменше число частин: у кожній ≤ `max_items`
    пунктів і сума ваг ≤ `capacity`; частини якомога рівніші (14 по 6 → 5/5/4).

    Пункт, важчий за `capacity`, іде окремою частиною — що з ним робити далі,
    вирішує рендерер (розбити на речення або повідомити про переповнення).
    """
    n = len(weights)
    if n == 0:
        return []
    max_items = max(1, max_items)
    for parts in range(max(1, -(-n // max_items)), n + 1):
        by_count = _count_balanced(n, parts)
        if all(_fits(weights, chunk, capacity) for chunk in by_count):
            return by_count
        by_weight = _weight_balanced(weights, parts, max_items)
        if by_weight is not None and all(_fits(weights, chunk, capacity) for chunk in by_weight):
            return by_weight
    return [[i] for i in range(n)]


def _fits(weights: Sequence[float], chunk: list[int], capacity: float) -> bool:
    return len(chunk) == 1 or sum(weights[i] for i in chunk) <= capacity + _EPS


def _count_balanced(n: int, parts: int) -> list[list[int]]:
    base, extra = divmod(n, parts)
    out: list[list[int]] = []
    start = 0
    for index in range(parts):
        size = base + (1 if index < extra else 0)
        out.append(list(range(start, start + size)))
        start += size
    return out


def _weight_balanced(weights: Sequence[float], parts: int, max_items: int) -> list[list[int]] | None:
    """Поділ на `parts` суцільних частин із найменшою найважчою частиною (динамічне програмування)."""
    n = len(weights)
    prefix = [0.0]
    for w in weights:
        prefix.append(prefix[-1] + w)
    inf = float("inf")
    # best[k][i] — найменша найважча частина для перших i пунктів у k частинах.
    best = [[inf] * (n + 1) for _ in range(parts + 1)]
    cut = [[0] * (n + 1) for _ in range(parts + 1)]
    best[0][0] = 0.0
    for k in range(1, parts + 1):
        for i in range(1, n + 1):
            for j in range(max(k - 1, i - max_items), i):
                if best[k - 1][j] == inf:
                    continue
                value = max(best[k - 1][j], prefix[i] - prefix[j])
                if value < best[k][i] - _EPS:
                    best[k][i], cut[k][i] = value, j
    if best[parts][n] == inf:
        return None
    bounds: list[int] = [n]
    i = n
    for k in range(parts, 0, -1):
        i = cut[k][i]
        bounds.append(i)
    bounds.reverse()
    return [list(range(bounds[k], bounds[k + 1])) for k in range(parts)]
