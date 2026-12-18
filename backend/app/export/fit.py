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


def balanced_chunks(weights: Sequence[float], capacity: float, max_items: int, *,
                    first: float | None = None, lead: Sequence[float] | None = None,
                    counts: Sequence[int] | None = None) -> list[list[int]]:
    """Поділити пункти (за порядком) на найменше число частин: у кожній ≤ `max_items`
    пунктів і сума ваг ≤ `capacity`; частини якомога рівніші (14 по 6 → 5/5/4).

    Для цього числа частин є два поділи: порівну пунктів і порівну ваги. З тих, що
    вміщуються, береться той, де найлегша частина важча: рівна кількість пунктів може
    лишити легкий хвіст (0.90 / 0.15), рівна вага — ні (0.60 / 0.45). Нічия — за рівною
    кількістю (R3-10).

    `first` — місткість першої частини, якщо вона інша (слайд під власним заголовком
    розділу, без «(продовження)», AQ-1); вага частин порівнюється в частках їхньої місткості.
    `lead[i]` — вага, що додається частині, яка починається з пункту i (не першої):
    повторена на продовженні голова запису (AL-C-8); у `max_items` вона рахується абзацом
    (AL-C-13).
    `counts[i]` — скільки абзаців пункту i рахується в `max_items` (за замовчуванням 1): пункт
    може бути групою абзаців, що не розділяються (підзаголовок із першим пунктом, MQ-D7).

    Пункт, важчий за `capacity`, іде окремою частиною — що з ним робити далі,
    вирішує рендерер (розбити на речення або повідомити про переповнення).
    """
    n = len(weights)
    if n == 0:
        return []
    max_items = max(1, max_items)
    shape = _Shape(weights, capacity, first, lead, counts, max_items)
    for parts in range(max(1, -(-n // max_items)), n + 1):
        by_count = _count_balanced(n, parts)
        by_weight = _weight_balanced(shape, parts, max_items)
        fitting = [chunks for chunks in (by_count, by_weight)
                   if chunks is not None and all(shape.fits(k, chunk) for k, chunk in enumerate(chunks))]
        if not fitting:
            continue
        if len(fitting) == 2 and shape.lightest(by_weight) > shape.lightest(by_count) + _EPS:
            return fitting[1]
        return fitting[0]
    return [[i] for i in range(n)]


class _Shape:
    """Ваги пунктів і місткість кожної частини: перша може мати свою (`first`), частина з
    індексом > 0 несе ще вагу `lead` свого першого пункту й абзац повтору в `max_items`."""

    def __init__(self, weights: Sequence[float], capacity: float, first: float | None,
                 lead: Sequence[float] | None, counts: Sequence[int] | None = None,
                 max_items: int | None = None) -> None:
        self.prefix = [0.0]
        for w in weights:
            self.prefix.append(self.prefix[-1] + w)
        self.counted = [0]
        for c in counts if counts is not None else [1] * len(weights):
            self.counted.append(self.counted[-1] + c)
        self.max_items = max_items
        self.capacity = capacity
        self.first = capacity if first is None else first
        # Перша частина — у частках власної місткості, зведених до `capacity`; за `first=None` множник 1.
        self.scale = 1 if first is None else capacity / first
        self.lead = lead

    def load(self, k: int, start: int, end: int) -> float:
        """Вага частини k з пунктів [start, end) у одиницях `capacity`."""
        weight = self.prefix[end] - self.prefix[start]
        if k and self.lead is not None:
            weight += self.lead[start]
        return weight * self.scale if k == 0 else weight

    def count(self, k: int, start: int, end: int) -> int:
        """Абзаци частини k з пунктів [start, end) разом із повтором голови (AL-C-13)."""
        repeat = 1 if k and self.lead is not None and self.lead[start] > 0 else 0
        return self.counted[end] - self.counted[start] + repeat

    def allowed(self, k: int, start: int, end: int) -> bool:
        """Чи не більше абзаців, ніж `max_items`; один пункт — завжди."""
        return end - start == 1 or self.max_items is None or self.count(k, start, end) <= self.max_items

    def fits(self, k: int, chunk: list[int]) -> bool:
        start, end = chunk[0], chunk[-1] + 1
        return len(chunk) == 1 or (self.allowed(k, start, end)
                                   and self.load(k, start, end) <= self.capacity + _EPS)

    def lightest(self, chunks: list[list[int]] | None) -> float:
        if not chunks:
            return 0
        return min(self.load(k, chunk[0], chunk[-1] + 1) for k, chunk in enumerate(chunks))


def _count_balanced(n: int, parts: int) -> list[list[int]]:
    base, extra = divmod(n, parts)
    out: list[list[int]] = []
    start = 0
    for index in range(parts):
        size = base + (1 if index < extra else 0)
        out.append(list(range(start, start + size)))
        start += size
    return out


def _weight_balanced(shape: _Shape, parts: int, max_items: int) -> list[list[int]] | None:
    """Поділ на `parts` суцільних частин із найменшою найважчою частиною (динамічне програмування)."""
    n = len(shape.prefix) - 1
    inf = float("inf")
    # best[k][i] — найменша найважча частина для перших i пунктів у k частинах.
    best = [[inf] * (n + 1) for _ in range(parts + 1)]
    cut = [[0] * (n + 1) for _ in range(parts + 1)]
    best[0][0] = 0.0
    for k in range(1, parts + 1):
        for i in range(1, n + 1):
            for j in range(max(k - 1, i - max_items), i):
                if best[k - 1][j] == inf or not shape.allowed(k - 1, j, i):
                    continue
                value = max(best[k - 1][j], shape.load(k - 1, j, i))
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
