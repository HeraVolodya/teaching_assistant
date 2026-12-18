"""Презентація PowerPoint — інтерактивна, для показу на занятті.

Формат 16:9. Що робить її інтерактивною (усе офлайн, засобами самого PowerPoint):
  * слайд «Зміст» — кнопки розділів, клік у режимі показу веде на розділ;
  * кнопка «☰ Зміст» на кожному слайді — повернення до змісту;
  * пункти з'являються по одному на клік — викладач веде розповідь, а не читає
    слайд наперед з аудиторією;
  * «Питання для самоперевірки» — відповідь з'являється лише на клік, тож
    слайд працює як усне опитування;
  * плавні переходи між слайдами, номер «3 / 9» на кожному;
  * нотатки доповідача — повні джерела слайда й відповіді на питання.

ОФОРМЛЕННЯ — за правилами, якими Claude робить свої презентації (`theme.py`):
темні титул і підсумок, світлі слайди змісту, наскрізний мотив — значки в
заповнених колах (`icons.py`), жодних ліній під заголовками чи кольорових смуг.
Макет кожного слайда — кроки, картки, великі числа, рядки чи сітка значків,
дві колонки, цитата, таблиця — обирає `layout.py` зі структури тексту, і два
сусідні слайди не бувають однаковими.

ЗАГОЛОВКИ Й ТЕЗИ — У ПЛЕЙСХОЛДЕРАХ МАКЕТІВ, а не у вільних написах: тоді
PowerPoint бачить назви слайдів (структура, навігація, читачі екрана), а
викладач редагує слайди звичайними засобами. Усі заголовки колоди — одного
кеглю й на одному місці.

ПЕРЕПОВНЕННЯ — РОЗБИТТЯМ, а не дрібним шрифтом: текст міряється (`fit.py`),
кегль зменшується лише в межах шкали, а що не вмістилося — іде на слайд
«(продовження)», бо текст, що вилазить за край, у показі просто зникає.

Анімації й переходи python-pptx не вміє — тут вони пишуться XML-ом PresentationML
(`p:timing`, `p:transition`) рівно так, як їх зберігає сам PowerPoint. Перевірено
відкриттям у PowerPoint: ефекти на місці (`MainSequence.Count`), файл без «відновлення».
"""

from __future__ import annotations

import io
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any

from app.export import fit, icons, layout
from app.export.layout import SUB, SlideKind, SlidePlan
from app.export.outline import MARKER_RE, Outline, markers, plain, runs, strip_markers
from app.export.theme import THEME, level_size, marker_size

if TYPE_CHECKING:
    from app.export.icons import Icon
    from app.export.render import SourceRef

__all__ = ["QUIZ_TITLE", "render_pptx"]

MAX_ITEMS = layout.MAX_ITEMS
QUIZ_PER_SLIDE = 3
SOURCES_PER_SLIDE = 8
MIN_SECTIONS_FOR_CONTENTS = 3

_PAL = THEME.palette
_GEO = THEME.geometry
_TYPE = THEME.type
_EPS = 1e-6

QUIZ_TITLE = "Питання для самоперевірки"
CLOSING_TITLE = "Запитання та обговорення"
_KICKER = "НАВЧАЛЬНА ПРЕЗЕНТАЦІЯ"
_CONTENTS_HINT = "У режимі показу (F5) натисніть розділ, щоб перейти до нього."
_QUIZ_HEADING = re.compile(
    r"питання\s+для\s+самоперевірки|контрольні\s+питання|перевір(?:те)?\s+себе|самоконтрол",
    re.IGNORECASE,
)
# «Питання? — Відповідь [n]» або «Питання? Відповідь: …».
_QA = re.compile(r"^(?P<q>.+?\?)\s*(?:[—–-]+|відповідь\s*:)\s*(?P<a>.+)$", re.IGNORECASE)
_QA_NO_MARK = re.compile(r"^(?P<q>.+?)\s+[—–]\s+(?P<a>.+)$")

_SLIDE_PREFIX = re.compile(r"^(?:слайд|slide)\s*\d+\s*[.:)—–-]*\s*", re.IGNORECASE)
# Межа речення — лише перед великою літерою: «с. 93», «рис. 4» не ріжемо.
_SENTENCE = re.compile(r"(?<=[.!?…])\s+(?=[«\"(]?[A-ZА-ЯІЇЄҐ])")


@dataclass(slots=True)
class _Part:
    """Слайд колоди: макет, зміст і спільні для частин розділу розміри."""

    kind: SlideKind
    plan: SlidePlan
    size: int | None = None                  # один кегль для всіх частин розділу чи таблиці
    widths: list[float] | None = None        # ширини стовпців таблиці — однакові в частинах
    numbered: bool = False                   # тези з автонумерацією (кроки, що стали тезами)


def render_pptx(
    outline: Outline,
    sources: Mapping[int, SourceRef],
    cited: Sequence[SourceRef],
    *,
    day: str,
) -> tuple[bytes, dict[str, int]]:
    from pptx import Presentation
    from pptx.util import Inches

    from app.export.render import PROVENANCE

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(_GEO.slide_w), Inches(_GEO.slide_h)
    _widen_layouts(prs)

    sections = _plan(outline)
    laid = _lay_out(sections)
    parts = [part for _, section_parts in laid for part in section_parts]
    with_contents = len(sections) >= MIN_SECTIONS_FOR_CONTENTS
    source_parts = _source_parts([f"**[{s.ordinal}]** {s.full()}" for s in cited])
    titles = [p.plan.title for p in parts] + [p.plan.title for p in source_parts]
    if with_contents:
        titles.append("Зміст")
    total = 1 + int(with_contents) + len(parts) + 1 + len(source_parts)
    deck = _Deck(prs, sources, total=total, title_size=_deck_title_size(titles))

    _cover(deck, outline.title, f"За матеріалами бази знань · {day}", sections)
    contents = _contents_slide(deck) if with_contents else None
    deck.contents = contents

    first_slide: dict[int, Any] = {}
    for section, section_parts in laid:
        for part in section_parts:
            slide = _content_slide(deck, part)
            first_slide.setdefault(id(section), slide)

    _closing(deck, outline.title, PROVENANCE.format(day=day))
    for part in source_parts:
        _sources_slide(deck, part)

    if contents is not None:
        _fill_contents(deck, contents, [(s.title, first_slide[id(s)]) for s in sections])

    props = prs.core_properties
    props.title = outline.title
    props.author = props.last_modified_by = "Асистент викладача"
    props.language = "uk-UA"
    props.created = props.modified = datetime.now()

    buffer = io.BytesIO()
    prs.save(buffer)
    questions = sum(len(p.plan.quiz or []) for p in parts)
    stats = {"slides": len(parts), "questions": questions}
    return buffer.getvalue(), {k: v for k, v in stats.items() if v}


# ------------------------------------------------------------------ план
def _plan(outline: Outline) -> list[SlidePlan]:
    plans: list[SlidePlan] = []
    current: SlidePlan | None = None
    last_title = outline.title

    def open_plan() -> SlidePlan:
        nonlocal current
        if current is None:
            current = SlidePlan(title=last_title)
            plans.append(current)
        return current

    for block in outline.blocks:
        if block.kind == "heading" and block.level <= 2:
            last_title = _slide_title(block.text) or outline.title
            current = SlidePlan(title=last_title, title_markers=markers(block.text))
            if _QUIZ_HEADING.search(last_title):
                current.title = QUIZ_TITLE
                current.quiz = []
            plans.append(current)
        elif block.kind == "heading":
            # Підзаголовок усередині розділу — жирний пункт, а не новий слайд.
            plan = open_plan()
            plan.items.append(f"**{plain(strip_markers(block.text))}**")
            plan.ordered = False
        elif block.kind == "paragraph":
            plan = open_plan()
            if plan.quiz is not None:
                plan.quiz.append(_question(block.text))
            else:
                # Цитату «> …» не ріжемо на речення: це одна думка з одного джерела.
                quote = block.text.lstrip().startswith(">")
                plan.items.extend([block.text] if quote else _sentences(block.text))
                plan.ordered = False
        elif block.kind in ("bullets", "numbered"):
            plan = open_plan()
            if plan.quiz is not None:
                plan.quiz.extend(_question(item) for item in block.items)
                continue
            if any(not block.depth(index) for index in range(len(block.items))):
                # Нумерований — лише розділ, де всі пункти верхнього рівня з нумерованого списку.
                plan.ordered = block.kind == "numbered" and (plan.ordered or not plan.items)
            plan.items.extend(
                f"{SUB}{item}" if block.depth(index) else item
                for index, item in enumerate(block.items)
            )
        elif block.kind == "table":
            plan = open_plan()
            if plan.items or plan.table is not None or plan.quiz is not None:
                plan = SlidePlan(title=last_title)
                plans.append(plan)
            plan.table = (block.header, block.rows)
            current = None   # текст після таблиці — уже наступний слайд
    return [p for p in plans if p.items or p.table is not None or p.quiz]


def _question(text: str) -> tuple[str, str]:
    """«Що таке ВП? — Ділянка місцевості… [1]» → (питання, відповідь)."""
    clean = text.strip()
    m = _QA.match(clean) or _QA_NO_MARK.match(clean)
    if m is not None:
        return m.group("q").strip(), m.group("a").strip()
    question, mark, rest = clean.partition("?")
    if mark and rest.strip(" —–-:"):
        # «Що таке ВП? Ділянка місцевості…» — без тире, але відповідь є.
        return f"{question}?", rest.strip(" —–-:")
    return clean, ""


def _slide_title(text: str) -> str:
    return _SLIDE_PREFIX.sub("", plain(strip_markers(text))).strip()


def _sentences(text: str, *, force: bool = False) -> list[str]:
    """Довгий абзац на слайді — стіна тексту; ріжемо на речення-тези."""
    if len(text) <= 220 and not force:
        return [text]
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


# ------------------------------------------------------------- геометрія
@dataclass(frozen=True, slots=True)
class _Box:
    left: float
    top: float
    width: float
    height: float


@dataclass(frozen=True, slots=True)
class _Line:
    """Абзац рамки: текст із розміткою, рівень (None — без маркера), жирність."""

    text: str
    level: int | None = None
    bold: bool = False

    def measure(self) -> fit.Paragraph:
        bold = self.bold or any(is_bold for _, is_bold, _ in runs(self.text))
        return plain(self.text), self.level, bold


def _line_in(size: int) -> float:
    return _GEO.line_factor * size / 72


def _block(lines: Sequence[_Line], size: int, width: float, *, space_after: int = 0) -> float:
    return fit.block_height_in([line.measure() for line in lines], size, width, space_after_pt=space_after)


def _title_extra_lines(title: str) -> int:
    """Скільки рядків понад два займе заголовок на нижньому кеглі (зазвичай жодного)."""
    lines = fit.line_count(title, _TYPE.title[-1], _GEO.title_w, bold=True)
    return max(0, lines - _GEO.title_lines)


def _area(title: str) -> _Box:
    """Поле під зміст слайда: нижче заголовка, вище колонтитула."""
    shift = _title_extra_lines(title) * _line_in(_TYPE.title[-1])
    return _Box(_GEO.margin, _GEO.content_top + shift, _GEO.content_w, _GEO.content_h - shift)


def _tighter(*titles: str) -> _Box:
    return min((_area(title) for title in titles), key=lambda box: box.height)


def _deck_title_size(titles: Iterable[str]) -> int:
    """Найбільший кегль, за якого КОЖЕН заголовок колоди вміщується у два рядки."""
    titles = list(titles)
    for size in _TYPE.title:
        if all(fit.line_count(t, size, _GEO.title_w, bold=True) <= _GEO.title_lines for t in titles):
            return size
    return _TYPE.title[-1]


def _optical_top(area: _Box, block: float) -> float:
    """Верх блоку вмісту: коротший за поле блок стоїть в оптичному центрі, а не впритул
    під заголовком; вищий — від верху поля. Заголовок не рухається."""
    return area.top + max(0, (area.height - block) * _GEO.optical_share)


def _column_h(stack: _Stack) -> float:
    return sum(stack.rows) + stack.gap * (len(stack.rows) - 1)


def _gap(available: float, rows: Sequence[float]) -> float | None:
    """Проміжок між рядками стовпчика: звичайний, а коли тісно — менший; None — не вміщується."""
    free = available - sum(rows)
    if len(rows) < 2:
        return 0 if free >= -_EPS else None
    gap = min(_GEO.row_gap, free / (len(rows) - 1))
    return gap if gap >= _GEO.inner_gap - _EPS else None


def _grid_shape(count: int) -> tuple[int, int]:
    """Колонки й рядки сітки: 2 → 2, 3 → 3, 4 → 2×2, 5 → 3+2, 6 → 3×2."""
    columns = 2 if count in (2, 4) else max(1, min(3, count))
    return columns, -(-count // columns)


def _item_text(item: str) -> str:
    """Пункт для рядка, плитки чи кроку: без «>», термін «Термін — …» жирним."""
    text = layout.unquote(item.removeprefix(SUB))
    pair = layout.term_definition(text)
    if pair is not None and "**" not in text:
        text = text.replace(pair[0], f"**{pair[0]}**", 1)
    return text


def _bullet_lines(plan: SlidePlan) -> list[_Line]:
    lines: list[_Line] = []
    for item in plan.items:
        if layout.is_subheading(item):
            lines.append(_Line(item.strip(), None, bold=True))
        elif item.startswith(SUB):
            lines.append(_Line(layout.unquote(item.removeprefix(SUB)), 1))
        else:
            lines.append(_Line(layout.unquote(item), 0))
    return lines


def _bullet_boxes(area: _Box, mirrored: bool) -> tuple[_Box, _Box]:
    """Рамка тез і панель зі значком; `bullets_r` — панель ліворуч."""
    body_w = area.width * _GEO.body_share
    panel_w = area.width - body_w - _GEO.gap
    if mirrored:
        return (_Box(area.left + panel_w + _GEO.gap, area.top, body_w, area.height),
                _Box(area.left, area.top, panel_w, area.height))
    return (_Box(area.left, area.top, body_w, area.height),
            _Box(area.left + body_w + _GEO.gap, area.top, panel_w, area.height))


# ------------------------------------------------------------ вимірювання
@dataclass(frozen=True, slots=True)
class _Stack:
    """Стовпчик рядків: кегль, висоти тексту й рядків, проміжок."""

    size: int
    texts: list[float]
    rows: list[float]
    gap: float


def _stack(texts: Sequence[str], area: _Box, *, circle: float, text_w: float) -> _Stack | None:
    lines = [[_Line(text)] for text in texts]
    for size in _TYPE.body:
        heights = [_block(line, size, text_w, space_after=_GEO.space_after_body) for line in lines]
        rows = [max(circle, h) for h in heights]
        gap = _gap(area.height, rows)
        if gap is not None:
            return _Stack(size, heights, rows, gap)
    return None


def _rows_text_w(area: _Box) -> float:
    return area.width - _GEO.circle_small - _GEO.card_pad


def _steps_v_offset() -> float:
    return _GEO.step_circle_v + _GEO.inner_gap + _GEO.step_icon + _GEO.card_pad


def _measure_rows(plan: SlidePlan, area: _Box) -> _Stack | None:
    return _stack([_item_text(i) for i in plan.items], area, circle=_GEO.circle_small,
                  text_w=_rows_text_w(area))


def _measure_steps_v(plan: SlidePlan, area: _Box) -> _Stack | None:
    return _stack([_item_text(i) for i in plan.items], area, circle=_GEO.step_circle_v,
                  text_w=area.width - _steps_v_offset())


@dataclass(frozen=True, slots=True)
class _Grid:
    size: int
    cell_w: float
    cell_h: float
    texts: list[float]


def _measure_grid(plan: SlidePlan, area: _Box) -> _Grid | None:
    texts = [_item_text(i) for i in plan.items]
    columns, rows = _grid_shape(len(texts))
    cell_w = (area.width - (columns - 1) * _GEO.gap) / columns
    text_w = cell_w - 2 * _GEO.card_pad
    for size in _TYPE.card_body:
        heights = [_block([_Line(t)], size, text_w, space_after=_GEO.space_after_card) for t in texts]
        cell_h = 2 * _GEO.card_pad + _GEO.circle_small + _GEO.inner_gap + max(heights)
        if rows * cell_h + (rows - 1) * _GEO.gap <= area.height + _EPS:
            return _Grid(size, cell_w, cell_h, heights)
    return None


@dataclass(frozen=True, slots=True)
class _Cards:
    head_size: int
    body_size: int
    card_w: float
    card_h: float
    heads: list[float]
    bodies: list[float]


def _card_pairs(plan: SlidePlan) -> list[tuple[str, str]]:
    """(заголовок, текст) карток; пояснення під терміном — з великої літери."""
    stats = layout.candidates(plan)[0] == "stats"
    pairs = [layout.card_of(item, stats=stats) for item in plan.items]
    return [(term, text[:1].upper() + text[1:] if term else text) for term, text in pairs]


def _measure_cards(plan: SlidePlan, area: _Box) -> _Cards | None:
    pairs = _card_pairs(plan)
    columns, rows = _grid_shape(len(pairs))
    card_w = (area.width - (columns - 1) * _GEO.gap) / columns
    head_w = card_w - 2 * _GEO.card_pad - _GEO.circle_small - _GEO.inner_gap
    body_w = card_w - 2 * _GEO.card_pad
    for head_size in _TYPE.card_head:
        if any(term and fit.line_count(plain(term), head_size, head_w, bold=True) > 2 for term, _ in pairs):
            continue
        heads = [_block([_Line(term, bold=True)], head_size, head_w) if term else 0 for term, _ in pairs]
        top = max(_GEO.circle_small, *heads)
        for body_size in _TYPE.card_body:
            if body_size > head_size:
                continue
            bodies = [_block([_Line(text)], body_size, body_w, space_after=_GEO.space_after_card)
                      for _, text in pairs]
            card_h = 2 * _GEO.card_pad + top + _GEO.inner_gap + max(bodies)
            if rows * card_h + (rows - 1) * _GEO.gap <= area.height + _EPS:
                return _Cards(head_size, body_size, card_w, card_h, heads, bodies)
    return None


@dataclass(frozen=True, slots=True)
class _Steps:
    size: int
    column_w: float
    texts: list[float]


def _measure_steps_h(plan: SlidePlan, area: _Box) -> _Steps | None:
    texts = [_item_text(i) for i in plan.items]
    count = len(texts)
    spacing = _GEO.chevron_w + 2 * _GEO.inner_gap
    column_w = (area.width - (count - 1) * spacing) / count
    for size in _TYPE.body:
        heights = [_block([_Line(t)], size, column_w, space_after=_GEO.space_after_body) for t in texts]
        if _GEO.circle_small + _GEO.inner_gap + max(heights) <= area.height + _EPS:
            return _Steps(size, column_w, heights)
    return None


@dataclass(frozen=True, slots=True)
class _Stats:
    value_size: int
    label_size: int
    tile_w: float
    tile_h: float
    value_h: float
    labels: list[float]


def _measure_stats(plan: SlidePlan, area: _Box) -> _Stats | None:
    pairs = [layout.stat_of(item) for item in plan.items]
    if any(pair is None for pair in pairs):
        return None
    values = [pair[0] for pair in pairs if pair]
    labels = [pair[1] for pair in pairs if pair]
    count = len(values)
    tile_w = (area.width - (count - 1) * _GEO.gap) / count
    inner_w = tile_w - 2 * _GEO.card_pad
    value_size = next((s for s in _TYPE.stat
                       if all(fit.line_count(v, s, inner_w, bold=True) == 1 for v in values)), None)
    if value_size is None:
        return None
    value_h = _block([_Line(values[0], bold=True)], value_size, inner_w)
    for size in _TYPE.body:
        heights = [_block([_Line(label)], size, inner_w, space_after=_GEO.space_after_card)
                   for label in labels]
        tile_h = (2 * _GEO.card_pad + _GEO.stat_icon + 2 * _GEO.inner_gap + value_h + max(heights))
        if tile_h <= area.height + _EPS:
            return _Stats(value_size, size, tile_w, tile_h, value_h, heights)
    return None


@dataclass(frozen=True, slots=True)
class _Columns:
    head_size: int
    size: int
    panel_w: float
    panel_h: float
    heads: list[float]


def _column_groups(plan: SlidePlan) -> list[tuple[str, list[str]]]:
    groups: list[tuple[str, list[str]]] = []
    for item in plan.items:
        if layout.is_subheading(item):
            groups.append((item.strip(), []))
        elif groups:
            groups[-1][1].append(item)
    return groups


def _measure_columns(plan: SlidePlan, area: _Box) -> _Columns | None:
    groups = _column_groups(plan)
    if len(groups) != 2:
        return None
    panel_w = (area.width - _GEO.gap) / 2
    head_w = panel_w - 2 * _GEO.card_pad - _GEO.circle_small - _GEO.inner_gap
    body_w = panel_w - 2 * _GEO.card_pad
    for head_size in _TYPE.card_head:
        if any(fit.line_count(plain(head), head_size, head_w, bold=True) > 2 for head, _ in groups):
            continue
        heads = [_block([_Line(head, bold=True)], head_size, head_w) for head, _ in groups]
        top = max(_GEO.circle_small, *heads)
        for size in _TYPE.body:
            if size > head_size:
                continue
            bodies = [_block([_Line(layout.unquote(i), 0) for i in items], size, body_w,
                             space_after=_GEO.space_after_body) for _, items in groups]
            panel_h = 2 * _GEO.card_pad + top + _GEO.inner_gap + max(bodies)
            if panel_h <= area.height + _EPS:
                return _Columns(head_size, size, panel_w, panel_h, heads)
    return None


@dataclass(frozen=True, slots=True)
class _Quote:
    size: int
    quote_h: float
    extra_h: float
    panel_h: float


def _quote_text_w(area: _Box) -> float:
    return area.width - 2 * _GEO.card_pad - _GEO.quote_icon - _GEO.card_pad


def _measure_quote(plan: SlidePlan, area: _Box) -> _Quote | None:
    text_w = _quote_text_w(area)
    quote = [_Line(layout.unquote(plan.items[0]))]
    extra = [_Line(layout.unquote(i)) for i in plan.items[1:]]
    for size in _TYPE.quiz_q:
        quote_h = _block(quote, size, text_w)
        extra_h = (_block(extra, level_size(size, 1), text_w, space_after=_GEO.space_after_body)
                   if extra else 0)
        body_h = quote_h + (_GEO.inner_gap + extra_h if extra else 0)
        panel_h = 2 * _GEO.card_pad + max(_GEO.quote_icon, body_h)
        if panel_h <= area.height + _EPS:
            return _Quote(size, quote_h, extra_h, panel_h)
    return None


_MEASURE: dict[str, Callable[[SlidePlan, _Box], object | None]] = {
    "icon_rows": _measure_rows,
    "icon_grid": _measure_grid,
    "cards": _measure_cards,
    "steps_h": _measure_steps_h,
    "stats": _measure_stats,
    "two_column": _measure_columns,
    "quote": _measure_quote,
}


def _fits(kind: SlideKind, plan: SlidePlan, area: _Box) -> bool:
    if kind == "steps_v":
        # Кроки стовпцем діляться на слайди; не вміщується лише крок, задовгий і сам.
        return all(_measure_steps_v(replace(plan, items=[item]), area) is not None for item in plan.items)
    measure = _MEASURE.get(kind)
    return measure is None or measure(plan, area) is not None


# ------------------------------------------------------------- поділ колоди
def _lay_out(sections: list[SlidePlan]) -> list[tuple[SlidePlan, list[_Part]]]:
    """Макет кожного розділу й поділ на слайди; сусідні слайди — різні."""
    out: list[tuple[SlidePlan, list[_Part]]] = []
    previous: SlideKind | None = None
    last_plain: SlideKind | None = None
    for section in sections:
        kind = layout.choose(section, previous=previous, last_plain=last_plain)
        parts = _fit_parts(kind, section, previous)
        out.append((section, parts))
        previous = parts[-1].kind
        if parts[0].kind in (*layout.PLAIN_KINDS, "bullets_r"):
            last_plain = parts[0].kind
    return out


def _fit_parts(kind: SlideKind, plan: SlidePlan, previous: SlideKind | None) -> list[_Part]:
    if kind == "quiz":
        return _quiz_parts(plan)
    if kind in ("table", "table_chart"):
        return _table_parts(plan, kind)
    area = _area(plan.title)
    kind = layout.degrade(kind, previous=previous, fits=lambda k: _fits(k, plan, area))
    numbered = plan.ordered or layout.candidates(plan)[0] in ("steps_h", "steps_v")
    if kind in ("bullets", "bullets_r", "steps_v"):
        return _item_parts(kind, plan, numbered=numbered)
    return [_Part(kind, plan, numbered=numbered)]


def _item_weights(kind: SlideKind, items: Sequence[str], area: _Box) -> tuple[list[float], float]:
    """Вага кожного пункту на нижньому кеглі й місткість слайда в тих самих одиницях."""
    floor = _TYPE.body[-1]
    if kind == "steps_v":
        width = area.width - _steps_v_offset()
        heights = [max(_GEO.step_circle_v, _block([_Line(_item_text(i))], floor, width)) for i in items]
        return [h + _GEO.inner_gap for h in heights], area.height + _GEO.inner_gap
    body_w = _bullet_boxes(area, False)[0].width
    after = _GEO.space_after_body
    probe = SlidePlan(title="", items=list(items))
    weights = [_para_h(line, floor, body_w, after) for line in _bullet_lines(probe)]
    return weights, area.height - 2 * _GEO.inset_y + after / 72


def _para_h(line: _Line, size: int, width: float, space_after: int) -> float:
    """Висота одного абзацу разом з його spcAft — вага пункту при поділі на слайди."""
    text, level, bold = line.measure()
    return fit.paragraph_height_in(text, level_size(size, level), width, level=level, bold=bold,
                                   space_after_pt=space_after)


def _item_parts(kind: SlideKind, plan: SlidePlan, *, numbered: bool) -> list[_Part]:
    area = _tighter(plan.title, f"{plan.title} (продовження)")
    items = list(plan.items)
    weights, capacity = _item_weights(kind, items, area)
    if kind != "steps_v" and any(w > capacity + _EPS for w in weights):
        # Пункт, задовгий навіть сам на слайді, — на речення (продовженнями).
        split: list[str] = []
        for item, weight in zip(items, weights, strict=True):
            prefix = SUB if item.startswith(SUB) else ""
            pieces = _sentences(item.removeprefix(SUB), force=True) if weight > capacity + _EPS else [item]
            split.extend(f"{prefix}{p}" if prefix and not p.startswith(SUB) else p for p in pieces)
        items = split
        weights, capacity = _item_weights(kind, items, area)
    chunks = fit.balanced_chunks(weights, capacity, MAX_ITEMS)
    parts = layout.continued(replace(plan, items=items), kind, chunks)
    sizes = [_part_size(kind, part) for part in parts]
    size = min(sizes)
    return [_Part(kind, part, size=size, numbered=numbered) for part in parts]


def _part_size(kind: SlideKind, plan: SlidePlan) -> int:
    area = _area(plan.title)
    if kind == "steps_v":
        stack = _measure_steps_v(plan, area)
        return stack.size if stack else _TYPE.body[-1]
    body = _bullet_boxes(area, False)[0]
    found = fit.fit_size([line.measure() for line in _bullet_lines(plan)], _TYPE.body, body.width,
                         body.height, space_after_pt=_GEO.space_after_body)
    return found or _TYPE.body[-1]


# ------------------------------------------------------------------ таблиця
def _cell_text(row: Sequence[str], column: int) -> str:
    return row[column] if column < len(row) else ""


def _table_columns(header: list[str], rows: list[list[str]], size: int, total_w: float) -> list[float]:
    """Ширини стовпців — за обсягом тексту, але не вужчі за найдовше слово шапки:
    інакше «Джерело» ламається на «Джерел / о»."""
    count = max(1, len(header))
    weights = [min(_GEO.column_cap, max(_GEO.column_floor,
                                        max(len(plain(_cell_text(r, c))) for r in [header, *rows])))
               for c in range(count)]
    scale = total_w / sum(weights)
    floors = []
    for column in range(count):
        word = max(plain(_cell_text(header, column)).split() or [""], key=len)
        floors.append(fit.text_width_pt(word, size, bold=True) / 72 / _GEO.width_factor
                      + 2 * _GEO.cell_inset_x)
    widths = [max(floor, weight * scale) for floor, weight in zip(floors, weights, strict=True)]
    shrink = total_w / sum(widths)
    return [w * shrink for w in widths]


def _row_height(row: Sequence[str], widths: Sequence[float], size: int, *, bold: bool = False) -> float:
    return max(_block([_Line(_cell_text(row, c), bold=bold)], size, width) for c, width in enumerate(widths))


def _chart_boxes(area: _Box) -> tuple[_Box, _Box]:
    """Таблиця ліворуч (≈ 55 %), діаграма праворуч (≈ 45 %)."""
    chart_w = area.width * _GEO.chart_share - _GEO.gap / 2
    table_w = area.width - chart_w - _GEO.gap
    return (_Box(area.left, area.top, table_w, area.height),
            _Box(area.left + table_w + _GEO.gap, area.top, chart_w, area.height))


def _table_parts(plan: SlidePlan, kind: SlideKind) -> list[_Part]:
    assert plan.table is not None
    header, rows = plan.table
    area = _area(plan.title)
    box = _chart_boxes(area)[0] if kind == "table_chart" else area
    for size in _TYPE.table:
        widths = _table_columns(header, rows, size, box.width)
        total = sum(_row_height(row, widths, size, bold=i == 0) for i, row in enumerate([header, *rows]))
        if total <= box.height + _EPS:
            return [_Part(kind, plan, size=size, widths=widths)]
    if kind == "table_chart":
        # Поруч із діаграмою не вміщується — таблиця сама, на всю ширину (A-14).
        return _table_parts(plan, "table")
    # Не вміщується й на нижньому кеглі — ділимо рядки на кеглі тексту, шапка на кожному слайді.
    size = _TYPE.body[-1]
    widths = _table_columns(header, rows, size, area.width)
    room = _tighter(plan.title, f"{plan.title} (продовження)").height
    capacity = room - _row_height(header, widths, size, bold=True)
    weights = [_row_height(row, widths, size) for row in rows]
    chunks = fit.balanced_chunks(weights, capacity, max(1, len(rows)))
    return [_Part(kind, part, size=size, widths=widths) for part in layout.continued(plan, kind, chunks)]


# ------------------------------------------------------------------ вікторина
def _quiz_heights(question: str, answer: str, number: int, sizes: tuple[int, int],
                  area: _Box) -> tuple[float, float]:
    """Висоти питання й рамки відповіді. Рамка має ширші поля (`inner_gap`), ніж напис."""
    q_size, a_size = sizes
    width = area.width - _GEO.answer_indent
    q_h = _block([_Line(f"{number}. {question}", bold=True)], q_size, width)
    if not answer:
        return q_h, 0
    pad = _GEO.inner_gap - _GEO.inset_x, _GEO.inner_gap - _GEO.inset_y
    a_h = _block([_Line(f"**Відповідь:** {answer}")], a_size, width - 2 * pad[0]) + 2 * pad[1]
    return q_h, a_h


def _quiz_block(q_h: float, a_h: float) -> float:
    return max(_GEO.quiz_icon, q_h) + (_GEO.inner_gap + a_h if a_h else 0)


def _quiz_sizes() -> list[tuple[int, int]]:
    return [(q, a) for q in _TYPE.quiz_q for a in _TYPE.quiz_a if a <= q]


def _quiz_parts(plan: SlidePlan) -> list[_Part]:
    assert plan.quiz is not None
    area = _tighter(plan.title, f"{plan.title} (продовження)")
    floor = _quiz_sizes()[-1]
    weights = [_quiz_block(*_quiz_heights(q, a, plan.start + i, floor, area)) + _GEO.quiz_gap
               for i, (q, a) in enumerate(plan.quiz)]
    chunks = fit.balanced_chunks(weights, area.height + _GEO.quiz_gap, QUIZ_PER_SLIDE) or [[]]
    return [_Part("quiz", part) for part in layout.continued(plan, "quiz", chunks)]


# ------------------------------------------------------------------ джерела
def _source_parts(lines: list[str]) -> list[_Part]:
    if not lines:
        return []
    plan = SlidePlan(title="Джерела", items=lines)
    area = _area("Джерела (продовження)")
    body_w = _bullet_boxes(area, False)[0].width
    scale = _TYPE.body[1:]                      # список джерел: 16 → 14
    after = _GEO.space_after_body
    weights = [_para_h(_Line(line), scale[-1], body_w, after) for line in lines]
    chunks = fit.balanced_chunks(weights, area.height - 2 * _GEO.inset_y + after / 72, SOURCES_PER_SLIDE)
    parts = layout.continued(plan, "bullets", chunks)
    sizes = [fit.fit_size([_Line(line).measure() for line in part.items], scale, body_w,
                          _area(part.title).height, space_after_pt=after) or scale[-1] for part in parts]
    return [_Part("bullets", part, size=min(sizes)) for part in parts]


# ------------------------------------------------------------------ колода
class _Deck:
    """Стан колоди під час збирання: нумерація, значки, кегль заголовків, зміст."""

    def __init__(self, prs: Any, sources: Mapping[int, SourceRef], *, total: int, title_size: int) -> None:
        self.prs = prs
        self.sources = sources
        self.total = total
        self.title_size = title_size
        self.number = 0
        self.contents: Any = None
        # Скільки разів значок уже був у колоді: штраф за повтор (icons.py).
        self.used: dict[str, int] = {}

    def slide(self, layout_index: int, *, dark: bool = False) -> Any:
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[layout_index])
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = _rgb(_PAL.night if dark else _PAL.paper)
        self.number += 1
        _slide_number(slide, self.number, self.total, dark=dark)
        _transition(slide)
        if self.contents is not None:
            _nav_button(slide, self.contents, dark=dark)
        return slide

    def use(self, chosen: Iterable[Icon]) -> None:
        for icon in chosen:
            self.used[icon.name] = self.used.get(icon.name, 0) + 1

    def icon(self, text: str, title: str) -> Icon:
        icon = icons.match(text, title=title, used=self.used) or icons.fallback(self.used)
        self.use([icon])
        return icon

    def icons_for(self, texts: Sequence[str], title: str) -> list[Icon]:
        chosen = icons.pick([plain(strip_markers(t)) for t in texts], title=title, used=self.used)
        self.use(chosen)
        return chosen


def _content_slide(deck: _Deck, part: _Part) -> Any:
    slide = deck.slide(1 if part.kind in ("bullets", "bullets_r") else 5)
    area = _set_title(deck, slide, part.plan.title)
    targets = _DRAW[part.kind](deck, slide, part, area)
    _footer(slide, part.plan, deck.sources)
    _notes(slide, part.plan, deck.sources)
    if len(targets) > 1 or (part.kind == "quiz" and targets):
        _animate(slide, targets)
    return slide


# ---------------------------------------------------------------- фігури
def _rgb(hex_color: str) -> Any:
    from pptx.dml.color import RGBColor

    return RGBColor.from_string(hex_color)


def _emu(value: float) -> Any:
    from pptx.util import Inches

    return Inches(value)


def _place(shape: Any, box: _Box) -> None:
    shape.left, shape.top = _emu(box.left), _emu(box.top)
    shape.width, shape.height = _emu(box.width), _emu(box.height)


def _frame(frame: Any, *, middle: bool = False) -> None:
    """Рамка тексту: перенос, без автопідбору, поля теми; прив'язка вгорі.

    Посередині — лише однорядкові написи у фігурах (кнопки, номери в колах).
    """
    from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE

    frame.word_wrap = True
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.margin_left = frame.margin_right = _emu(_GEO.inset_x)
    frame.margin_top = frame.margin_bottom = _emu(_GEO.inset_y)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE if middle else MSO_ANCHOR.TOP


_PPR_OWN = ("lnSpc", "spcBef", "spcAft", "buClrTx", "buClr", "buSzTx", "buSzPct", "buSzPts",
            "buFontTx", "buFont", "buNone", "buAutoNum", "buChar", "buBlip")


def _para(paragraph: Any, *, level: int | None = None, space_after: int = 0, bullet: str = "none",
          start: int = 1, align: str = "l") -> None:
    """Явні властивості абзацу — ті самі, що в моделі вимірювання (`fit.py`).

    Інтервал 100 %, spcBef 0, spcAft; відступ рівня — лише в абзаців із маркером
    чи номером (`level` не None). `bullet`: none, inherit (маркер макета),
    char (власний «•»), auto (нумерація з `start`).
    """
    from pptx.oxml.ns import qn
    from pptx.oxml.xmlchemy import OxmlElement

    p_pr = paragraph._p.get_or_add_pPr()
    marked = level is not None and bullet != "none"
    p_pr.set("marL", str(_emu(_GEO.mar_l[level]) if marked and level is not None else 0))
    p_pr.set("indent", str(_emu(_GEO.indent[level]) if marked and level is not None else 0))
    p_pr.set("algn", align)
    own = {qn(f"a:{tag}") for tag in _PPR_OWN}
    for child in list(p_pr):
        if child.tag in own:
            p_pr.remove(child)

    def spacing(tag: str, unit: str, value: int) -> Any:
        element = OxmlElement(f"a:{tag}")
        inner = OxmlElement(f"a:{unit}")
        inner.set("val", str(value))
        element.append(inner)
        return element

    children = [spacing("lnSpc", "spcPct", 100_000), spacing("spcBef", "spcPts", 0),
                spacing("spcAft", "spcPts", space_after * 100)]
    if bullet == "none" or not marked:
        children.append(OxmlElement("a:buNone"))
    elif bullet == "auto":
        number = OxmlElement("a:buAutoNum")
        number.set("type", "arabicPeriod")
        if start != 1:
            number.set("startAt", str(start))
        children.append(number)
    elif bullet == "char":
        font = OxmlElement("a:buFont")
        font.set("typeface", "Arial")
        char = OxmlElement("a:buChar")
        char.set("char", "•")
        children += [font, char]
    for index, child in enumerate(children):
        p_pr.insert(index, child)


def _write(paragraph: Any, text: str, size: int, *, color: str | None = None, bold: bool = False,
           italic: bool = False, shrink_markers: bool = True, marker_color: str | None = None,
           font: str | None = None) -> None:
    """Текст із розміткою: жирний/курсив — стилем, маркери [n] — дрібніше й сіріше.

    `shrink_markers=False` — там, де номер і є змістом: список джерел, стовпець
    «Джерело» таблиці.
    """
    from pptx.util import Pt

    for chunk, is_bold, is_italic in runs(text) or [("", False, False)]:
        last = 0
        for match in [*MARKER_RE.finditer(chunk), None]:
            end = match.start() if match else len(chunk)
            pieces = [(chunk[last:end], False)]
            if match:
                pieces.append((match.group(0), shrink_markers))
                last = match.end()
            for piece, small in pieces:
                if not piece:
                    continue
                run = paragraph.add_run()
                run.text = piece
                run.font.name = font or THEME.fonts.body
                run.font.size = Pt(marker_size(size) if small else size)
                run.font.bold = bold or is_bold
                run.font.italic = (italic or is_italic) or None
                run.font.color.rgb = _rgb((marker_color or _PAL.muted) if small else (color or _PAL.ink))


def _fill(frame: Any, lines: Sequence[_Line], size: int, *, space_after: int, bullet: str = "inherit",
          start: int = 1, color: str | None = None, italic: bool = False,
          shrink_markers: bool = True) -> None:
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        if line.level:
            paragraph.level = line.level
        # Підпункт нумерованого списку — з маркером макета, а не з номером.
        own = "inherit" if bullet == "auto" and line.level else bullet
        _para(paragraph, level=line.level, space_after=space_after, bullet=own, start=start)
        _write(paragraph, line.text, level_size(size, line.level), color=color, bold=line.bold,
               italic=italic, shrink_markers=shrink_markers)


def _text_box(shapes: Any, box: _Box, lines: Sequence[_Line], size: int, *, space_after: int = 0,
              color: str | None = None, italic: bool = False, bullet: str = "none",
              middle: bool = False, align: str = "l", shrink_markers: bool = True) -> Any:
    shape = shapes.add_textbox(_emu(box.left), _emu(box.top), _emu(box.width), _emu(box.height))
    frame = shape.text_frame
    _frame(frame, middle=middle)
    _fill(frame, lines, size, space_after=space_after, bullet=bullet, color=color, italic=italic,
          shrink_markers=shrink_markers)
    if align != "l":
        for paragraph in frame.paragraphs:
            paragraph._p.get_or_add_pPr().set("algn", align)
    return shape


def _plain_shape(shapes: Any, kind: Any, box: _Box, fill: str) -> Any:
    shape = shapes.add_shape(kind, _emu(box.left), _emu(box.top), _emu(box.width), _emu(box.height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = _rgb(fill)
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def _rounded(shapes: Any, box: _Box, fill: str) -> Any:
    from pptx.enum.shapes import MSO_SHAPE

    shape = _plain_shape(shapes, MSO_SHAPE.ROUNDED_RECTANGLE, box, fill)
    shape.adjustments[0] = min(_GEO.corner / min(box.width, box.height), 1 / 2)
    return shape


def _picture(shapes: Any, icon: Icon, box: _Box, color: str) -> Any:
    data = icons.png(icon.name, _PAL.rgb(color))
    picture = shapes.add_picture(io.BytesIO(data), _emu(box.left), _emu(box.top),
                                 _emu(box.width), _emu(box.height))
    picture.name = f"Значок {icon.name}"
    picture._element.nvPicPr.cNvPr.set("descr", f"Значок: {icon.label}")
    return picture


def _icon_circle(shapes: Any, icon: Icon, left: float, top: float, diameter: float, *,
                 fill: str | None = None, glyph: str | None = None) -> None:
    """Мотив колоди: значок у заповненому колі."""
    from pptx.enum.shapes import MSO_SHAPE

    _plain_shape(shapes, MSO_SHAPE.OVAL, _Box(left, top, diameter, diameter), fill or _PAL.primary)
    inner = diameter * _GEO.glyph_ratio
    offset = (diameter - inner) / 2
    _picture(shapes, icon, _Box(left + offset, top + offset, inner, inner), glyph or _PAL.on_dark)


def _number_circle(shapes: Any, number: int, left: float, top: float, diameter: float) -> None:
    from pptx.enum.shapes import MSO_SHAPE

    circle = _plain_shape(shapes, MSO_SHAPE.OVAL, _Box(left, top, diameter, diameter), _PAL.primary)
    frame = circle.text_frame
    _frame(frame, middle=True)
    frame.margin_left = frame.margin_right = 0
    paragraph = frame.paragraphs[0]
    _para(paragraph, align="ctr")
    _write(paragraph, str(number), _TYPE.card_head[0], color=_PAL.on_dark, bold=True)


# --------------------------------------------------------- заголовок і колонтитули
def _set_title(deck: _Deck, slide: Any, text: str) -> _Box:
    """Заголовок — у плейсхолдері, ліворуч угорі, кеглем колоди; повертає поле змісту."""
    extra = _title_extra_lines(text) * _line_in(_TYPE.title[-1])
    shape = slide.shapes.title
    _place(shape, _Box(_GEO.margin, _GEO.title_top, _GEO.title_w, _GEO.title_h + extra))
    frame = shape.text_frame
    frame.clear()
    _frame(frame)
    paragraph = frame.paragraphs[0]
    _para(paragraph)
    _write(paragraph, text, deck.title_size, bold=True, font=THEME.fonts.heading)
    return _area(text)


def _nav_button(slide: Any, contents: Any, *, dark: bool = False) -> None:
    left = _GEO.slide_w - _GEO.margin - _GEO.nav_w
    button = _rounded(slide.shapes, _Box(left, _GEO.nav_top, _GEO.nav_w, _GEO.nav_h),
                      _PAL.primary if dark else _PAL.surface)
    button.click_action.target_slide = contents
    frame = button.text_frame
    _frame(frame, middle=True)
    paragraph = frame.paragraphs[0]
    _para(paragraph, align="ctr")
    _write(paragraph, "☰ Зміст", _TYPE.nav, color=_PAL.on_dark if dark else _PAL.primary, bold=True)


def _slide_number(slide: Any, number: int, total: int, *, dark: bool = False) -> None:
    left = _GEO.slide_w - _GEO.margin - _GEO.number_w
    _text_box(slide.shapes, _Box(left, _GEO.footer_top, _GEO.number_w, _GEO.footer_h),
              [_Line(f"{number} / {total}")], _TYPE.footer,
              color=_PAL.on_dark_muted if dark else _PAL.muted, align="r")


def _footer(slide: Any, plan: SlidePlan, sources: Mapping[int, SourceRef]) -> None:
    used = _slide_sources(plan, sources)
    if not used:
        return
    names = [f"[{n}] {sources[n].short()}" for n in used[:3]]
    text = "Джерела: " + "; ".join(names) + ("; …" if len(used) > 3 else "")
    width = _GEO.content_w - _GEO.number_w - _GEO.gap
    _text_box(slide.shapes, _Box(_GEO.margin, _GEO.footer_top, width, _GEO.footer_h), [_Line(text)],
              _TYPE.footer, color=_PAL.muted, shrink_markers=False)


def _slide_sources(plan: SlidePlan, sources: Mapping[int, SourceRef]) -> list[int]:
    return [n for n in dict.fromkeys(plan.title_markers + markers(plan.text())) if n in sources]


def _notes(slide: Any, plan: SlidePlan, sources: Mapping[int, SourceRef]) -> None:
    """Нотатки доповідача: відповіді вікторини й повні джерела слайда (A-7)."""
    blocks: list[str] = []
    if plan.quiz:
        answers = [f"{plan.start + i}. {plain(a) or '—'}" for i, (_, a) in enumerate(plan.quiz)]
        blocks.append("Відповіді:\n" + "\n".join(answers))
    used = _slide_sources(plan, sources)
    if used:
        blocks.append("Джерела слайда:\n" + "\n".join(f"[{n}] {sources[n].full()}" for n in used))
    if blocks:
        slide.notes_slide.notes_text_frame.text = "\n\n".join(blocks)


# ------------------------------------------------------------ титул і підсумок
def _dark_slide(deck: _Deck, title: str, subtitle: str, icon: Icon, *, kicker: str = "",
                note: str = "") -> Any:
    """Темний слайд: титул чи підсумок — текст ліворуч, велике коло зі значком праворуч."""
    slide = deck.slide(0, dark=True)
    circle_left = _GEO.slide_w - _GEO.cover_left - _GEO.cover_circle
    text_w = circle_left - 2 * _GEO.gap - _GEO.cover_left
    size = fit.fit_size([(title, None)], _TYPE.cover, text_w, _GEO.slide_h, bold=True,
                        max_lines=_GEO.cover_lines, space_after_pt=0)
    if size is None:
        size = _TYPE.cover[-1]       # на нижньому щаблі обкладинка має місце на 4 рядки
    title_h = _block([_Line(title, bold=True)], size, text_w)
    subtitle_h = _block([_Line(subtitle)], _TYPE.subtitle, text_w)
    note_h = _block([_Line(note)], _TYPE.provenance, text_w) if note else 0
    kicker_h = _GEO.kicker_h + _GEO.block_gap if kicker else 0
    stack = kicker_h + title_h + _GEO.block_gap + subtitle_h + (_GEO.block_gap + note_h if note else 0)
    top = max(_GEO.margin, (_GEO.slide_h - stack) / 2)
    left = _GEO.cover_left
    if kicker:
        _text_box(slide.shapes, _Box(left, top, text_w, _GEO.kicker_h), [_Line(kicker, bold=True)],
                  _TYPE.kicker, color=_PAL.accent)
        top += kicker_h
    head = slide.shapes.title
    _place(head, _Box(left, top, text_w, title_h))
    frame = head.text_frame
    frame.clear()
    _frame(frame)
    _para(frame.paragraphs[0])
    _write(frame.paragraphs[0], title, size, color=_PAL.on_dark, bold=True, font=THEME.fonts.heading)
    top += title_h + _GEO.block_gap
    sub = slide.placeholders[1]
    _place(sub, _Box(left, top, text_w, subtitle_h))
    frame = sub.text_frame
    frame.clear()
    _frame(frame)
    _para(frame.paragraphs[0])
    _write(frame.paragraphs[0], subtitle, _TYPE.subtitle, color=_PAL.on_dark_muted)
    if note:
        top += subtitle_h + _GEO.block_gap
        _text_box(slide.shapes, _Box(left, top, text_w, note_h), [_Line(note)], _TYPE.provenance,
                  color=_PAL.on_dark_muted)
    _icon_circle(slide.shapes, icon, circle_left, (_GEO.slide_h - _GEO.cover_circle) / 2, _GEO.cover_circle)
    return slide


def _cover(deck: _Deck, title: str, subtitle: str, sections: Sequence[SlidePlan]) -> Any:
    icon = deck.icon(" ".join(s.title for s in sections), title)
    return _dark_slide(deck, title, subtitle, icon, kicker=_KICKER)


def _closing(deck: _Deck, deck_title: str, note: str) -> Any:
    icon = icons.role_icon("quiz")
    deck.use([icon])
    return _dark_slide(deck, CLOSING_TITLE, deck_title, icon, note=note)


# ------------------------------------------------------------------ зміст
def _contents_slide(deck: _Deck) -> Any:
    slide = deck.slide(5)
    _set_title(deck, slide, "Зміст")
    return slide


def _fill_contents(deck: _Deck, slide: Any, entries: list[tuple[str, Any]]) -> None:
    """Кнопки розділів: у режимі показу клік веде на перший слайд розділу.

    Кнопка — одна фігура з дією (номер і назва в ній); значок усередині — окрема
    картинка з тією самою дією: група дії не несе, і клік по значку був би мертвим.
    """
    from pptx.util import Pt

    area = _area("Зміст")
    columns = 1 if len(entries) <= _GEO.contents_rows else 2
    rows = -(-len(entries) // columns)
    height = min(_GEO.button_h, (area.height - _GEO.button_gap * (rows - 1)) / rows)
    width = (area.width - _GEO.button_gap * (columns - 1)) / columns
    text_w = width - 2 * _GEO.button_pad - _GEO.contents_icon - _GEO.inner_gap + 2 * _GEO.inset_x
    labels = [_Line(f"{index + 1}   {title}", bold=True) for index, (title, _) in enumerate(entries)]
    size = next((s for s in _TYPE.body
                 if all(_block([label], s, text_w) <= height + _EPS for label in labels)), _TYPE.body[-1])
    chosen = deck.icons_for([title for title, _ in entries], "")
    for index, ((title, target), icon) in enumerate(zip(entries, chosen, strict=True)):
        column, row = divmod(index, rows)
        box = _Box(area.left + column * (width + _GEO.button_gap),
                   area.top + row * (height + _GEO.button_gap), width, height)
        button = _rounded(slide.shapes, box, _PAL.surface)
        button.click_action.target_slide = target
        frame = button.text_frame
        _frame(frame, middle=True)
        frame.margin_left = _emu(_GEO.button_pad)
        frame.margin_right = _emu(_GEO.button_pad + _GEO.contents_icon + _GEO.inner_gap)
        paragraph = frame.paragraphs[0]
        _para(paragraph)
        number = paragraph.add_run()
        number.text = f"{index + 1}   "
        number.font.name = THEME.fonts.body
        number.font.size, number.font.bold = Pt(size), True
        number.font.color.rgb = _rgb(_PAL.primary)
        _write(paragraph, title, size)
        icon_box = _Box(box.left + box.width - _GEO.button_pad - _GEO.contents_icon,
                        box.top + (box.height - _GEO.contents_icon) / 2, _GEO.contents_icon,
                        _GEO.contents_icon)
        picture = _picture(slide.shapes, icon, icon_box, _PAL.primary)
        picture.click_action.target_slide = target
    _text_box(slide.shapes, _Box(_GEO.margin, _GEO.footer_top, _GEO.content_w - _GEO.number_w, _GEO.footer_h),
              [_Line(_CONTENTS_HINT)], _TYPE.hint, color=_PAL.muted)


# ------------------------------------------------------------ слайди змісту
_Targets = list[tuple[int, int | None]]


def _draw_bullets(deck: _Deck, slide: Any, part: _Part, area: _Box) -> _Targets:
    """Тези в плейсхолдері (≈ 62 % ширини) і панель зі значком слайда поруч."""
    plan = part.plan
    body_box, panel_box = _bullet_boxes(area, part.kind == "bullets_r")
    body = slide.placeholders[1]
    _place(body, body_box)
    frame = body.text_frame
    frame.clear()
    _frame(frame)
    lines = _bullet_lines(plan)
    size = part.size or _part_size("bullets", plan)
    _fill(frame, lines, size, space_after=_GEO.space_after_body,
          bullet="auto" if part.numbered else "inherit", start=plan.start)
    _panel(deck, slide, plan, panel_box)
    return [(body.shape_id, index) for index in range(len(lines))]


def _panel(deck: _Deck, slide: Any, plan: SlidePlan, box: _Box) -> None:
    _rounded(slide.shapes, box, _PAL.surface)
    icon = deck.icon(plan.text(), plan.title)
    diameter = min(_GEO.panel_circle, box.width - 2 * _GEO.card_pad)
    _icon_circle(slide.shapes, icon, box.left + (box.width - diameter) / 2,
                 box.top + (box.height - diameter) / 2, diameter)


def _draw_rows(deck: _Deck, slide: Any, part: _Part, area: _Box) -> _Targets:
    """2–4 рядки: значок у колі й текст; термін — жирним. Рядок — група, клік на рядок."""
    plan = part.plan
    stack = _measure_rows(plan, area) or _fallback_stack(plan, area, _GEO.circle_small, _rows_text_w(area))
    chosen = deck.icons_for(plan.items, plan.title)
    top = _optical_top(area, _column_h(stack))
    text_left = area.left + _GEO.circle_small + _GEO.card_pad
    targets: _Targets = []
    for item, icon, text_h, row_h in zip(plan.items, chosen, stack.texts, stack.rows, strict=True):
        group = slide.shapes.add_group_shape()
        _icon_circle(group.shapes, icon, area.left, top, _GEO.circle_small)
        text_top = top + max(0, (_GEO.circle_small - text_h) / 2)
        _text_box(group.shapes, _Box(text_left, text_top, _rows_text_w(area), text_h),
                  [_Line(_item_text(item))], stack.size, space_after=_GEO.space_after_body)
        targets.append((group.shape_id, None))
        top += row_h + stack.gap
    return targets


def _fallback_stack(plan: SlidePlan, area: _Box, circle: float, text_w: float) -> _Stack:
    """Стовпчик на нижньому кеглі, коли не вмістився (дефект переповнення, не обрізаємо)."""
    size = _TYPE.body[-1]
    texts = [_block([_Line(_item_text(i))], size, text_w, space_after=_GEO.space_after_body)
             for i in plan.items]
    return _Stack(size, texts, [max(circle, h) for h in texts], _GEO.inner_gap)


def _draw_grid(deck: _Deck, slide: Any, part: _Part, area: _Box) -> _Targets:
    """Сітка плиток: коло зі значком угорі, текст нижче. Плитка — група, клік на плитку."""
    plan = part.plan
    grid = _measure_grid(plan, area)
    columns, rows = _grid_shape(len(plan.items))
    if grid is None:
        cell_w = (area.width - (columns - 1) * _GEO.gap) / columns
        grid = _Grid(_TYPE.card_body[-1], cell_w, (area.height - (rows - 1) * _GEO.gap) / rows,
                     [area.height] * len(plan.items))
    chosen = deck.icons_for(plan.items, plan.title)
    top = _optical_top(area, rows * grid.cell_h + (rows - 1) * _GEO.gap)
    text_w = grid.cell_w - 2 * _GEO.card_pad
    targets: _Targets = []
    for index, (item, icon) in enumerate(zip(plan.items, chosen, strict=True)):
        row, column = divmod(index, columns)
        in_row = min(columns, len(plan.items) - row * columns)
        row_w = in_row * grid.cell_w + (in_row - 1) * _GEO.gap
        left = area.left + (area.width - row_w) / 2 + column * (grid.cell_w + _GEO.gap)
        cell_top = top + row * (grid.cell_h + _GEO.gap)
        group = slide.shapes.add_group_shape()
        _rounded(group.shapes, _Box(left, cell_top, grid.cell_w, grid.cell_h), _PAL.surface)
        _icon_circle(group.shapes, icon, left + _GEO.card_pad, cell_top + _GEO.card_pad, _GEO.circle_small)
        text_top = cell_top + _GEO.card_pad + _GEO.circle_small + _GEO.inner_gap
        _text_box(group.shapes, _Box(left + _GEO.card_pad, text_top, text_w, grid.texts[index]),
                  [_Line(_item_text(item))], grid.size, space_after=_GEO.space_after_card)
        targets.append((group.shape_id, None))
    return targets


def _draw_cards(deck: _Deck, slide: Any, part: _Part, area: _Box) -> _Targets:
    """Картки «термін — пояснення»: коло зі значком, жирний термін, пояснення. Картка — група."""
    plan = part.plan
    pairs = _card_pairs(plan)
    columns, rows = _grid_shape(len(pairs))
    cards = _measure_cards(plan, area)
    if cards is None:
        card_w = (area.width - (columns - 1) * _GEO.gap) / columns
        cards = _Cards(_TYPE.card_head[-1], _TYPE.card_body[-1], card_w,
                       (area.height - (rows - 1) * _GEO.gap) / rows, [0] * len(pairs),
                       [area.height] * len(pairs))
    chosen = deck.icons_for([f"{term} {text}" for term, text in pairs], plan.title)
    top = _optical_top(area, rows * cards.card_h + (rows - 1) * _GEO.gap)
    head_w = cards.card_w - 2 * _GEO.card_pad - _GEO.circle_small - _GEO.inner_gap
    body_w = cards.card_w - 2 * _GEO.card_pad
    head_row = max(_GEO.circle_small, *cards.heads)
    targets: _Targets = []
    for index, ((term, text), icon) in enumerate(zip(pairs, chosen, strict=True)):
        row, column = divmod(index, columns)
        in_row = min(columns, len(pairs) - row * columns)
        row_w = in_row * cards.card_w + (in_row - 1) * _GEO.gap
        left = area.left + (area.width - row_w) / 2 + column * (cards.card_w + _GEO.gap)
        card_top = top + row * (cards.card_h + _GEO.gap)
        inner_left, inner_top = left + _GEO.card_pad, card_top + _GEO.card_pad
        group = slide.shapes.add_group_shape()
        _rounded(group.shapes, _Box(left, card_top, cards.card_w, cards.card_h), _PAL.surface)
        _icon_circle(group.shapes, icon, inner_left, inner_top, _GEO.circle_small)
        if term:
            head_h = cards.heads[index]
            head_top = inner_top + max(0, (_GEO.circle_small - head_h) / 2)
            _text_box(group.shapes,
                      _Box(inner_left + _GEO.circle_small + _GEO.inner_gap, head_top, head_w, head_h),
                      [_Line(term, bold=True)], cards.head_size)
        body_top = inner_top + head_row + _GEO.inner_gap
        _text_box(group.shapes, _Box(inner_left, body_top, body_w, cards.bodies[index]), [_Line(text)],
                  cards.body_size, space_after=_GEO.space_after_card)
        targets.append((group.shape_id, None))
    return targets


def _draw_steps_h(deck: _Deck, slide: Any, part: _Part, area: _Box) -> _Targets:
    """Кроки в рядок: номер у колі, значок кроку, текст; між кроками — шеврон."""
    from pptx.enum.shapes import MSO_SHAPE

    plan = part.plan
    steps = _measure_steps_h(plan, area)
    count = len(plan.items)
    spacing = _GEO.chevron_w + 2 * _GEO.inner_gap
    if steps is None:
        steps = _Steps(_TYPE.body[-1], (area.width - (count - 1) * spacing) / count, [area.height] * count)
    chosen = deck.icons_for(plan.items, plan.title)
    top = _optical_top(area, _GEO.circle_small + _GEO.inner_gap + max(steps.texts))
    icon_top = top + (_GEO.circle_small - _GEO.step_icon) / 2
    targets: _Targets = []
    for index, (item, icon) in enumerate(zip(plan.items, chosen, strict=True)):
        left = area.left + index * (steps.column_w + spacing)
        group = slide.shapes.add_group_shape()
        if index:
            chevron = _Box(left - _GEO.inner_gap - _GEO.chevron_w,
                           top + (_GEO.circle_small - _GEO.chevron_h) / 2, _GEO.chevron_w, _GEO.chevron_h)
            _plain_shape(group.shapes, MSO_SHAPE.CHEVRON, chevron, _PAL.secondary)
        _number_circle(group.shapes, plan.start + index, left, top, _GEO.circle_small)
        _picture(group.shapes, icon, _Box(left + _GEO.circle_small + _GEO.inner_gap, icon_top,
                                          _GEO.step_icon, _GEO.step_icon), _PAL.primary)
        _text_box(group.shapes, _Box(left, top + _GEO.circle_small + _GEO.inner_gap, steps.column_w,
                                     steps.texts[index]),
                  [_Line(_item_text(item))], steps.size, space_after=_GEO.space_after_body)
        targets.append((group.shape_id, None))
    return targets


def _draw_steps_v(deck: _Deck, slide: Any, part: _Part, area: _Box) -> _Targets:
    """Кроки стовпцем: номер у колі, значок кроку, текст. Крок — група, клік на крок."""
    plan = part.plan
    text_w = area.width - _steps_v_offset()
    stack = _measure_steps_v(plan, area)
    if stack is None or (part.size is not None and stack.size != part.size):
        size = part.size or _TYPE.body[-1]
        texts = [_block([_Line(_item_text(i))], size, text_w, space_after=_GEO.space_after_body)
                 for i in plan.items]
        rows = [max(_GEO.step_circle_v, h) for h in texts]
        stack = _Stack(size, texts, rows, _gap(area.height, rows) or _GEO.inner_gap)
    chosen = deck.icons_for(plan.items, plan.title)
    top = _optical_top(area, _column_h(stack))
    targets: _Targets = []
    for index, (item, icon) in enumerate(zip(plan.items, chosen, strict=True)):
        text_h, row_h = stack.texts[index], stack.rows[index]
        group = slide.shapes.add_group_shape()
        _number_circle(group.shapes, plan.start + index, area.left, top, _GEO.step_circle_v)
        icon_left = area.left + _GEO.step_circle_v + _GEO.inner_gap
        _picture(group.shapes, icon, _Box(icon_left, top + (_GEO.step_circle_v - _GEO.step_icon) / 2,
                                          _GEO.step_icon, _GEO.step_icon), _PAL.primary)
        text_top = top + max(0, (_GEO.step_circle_v - text_h) / 2)
        _text_box(group.shapes, _Box(area.left + _steps_v_offset(), text_top, text_w, text_h),
                  [_Line(_item_text(item))], stack.size, space_after=_GEO.space_after_body)
        targets.append((group.shape_id, None))
        top += row_h + stack.gap
    return targets


def _draw_stats(deck: _Deck, slide: Any, part: _Part, area: _Box) -> _Targets:
    """Великі числа: плитка зі значком, числом (оливковим) і підписом. Плитка — група."""
    plan = part.plan
    stats = _measure_stats(plan, area)
    pairs = [layout.stat_of(item) or ("", item) for item in plan.items]
    count = len(pairs)
    if stats is None:
        tile_w = (area.width - (count - 1) * _GEO.gap) / count
        stats = _Stats(_TYPE.stat[-1], _TYPE.body[-1], tile_w, area.height, _line_in(_TYPE.stat[-1]),
                       [area.height] * count)
    chosen = deck.icons_for(plan.items, plan.title)
    top = _optical_top(area, stats.tile_h)
    inner_w = stats.tile_w - 2 * _GEO.card_pad
    targets: _Targets = []
    for index, ((value, label), icon) in enumerate(zip(pairs, chosen, strict=True)):
        left = area.left + index * (stats.tile_w + _GEO.gap)
        inner_left = left + _GEO.card_pad
        group = slide.shapes.add_group_shape()
        _rounded(group.shapes, _Box(left, top, stats.tile_w, stats.tile_h), _PAL.surface)
        y = top + _GEO.card_pad
        _picture(group.shapes, icon, _Box(inner_left, y, _GEO.stat_icon, _GEO.stat_icon), _PAL.primary)
        y += _GEO.stat_icon + _GEO.inner_gap
        _text_box(group.shapes, _Box(inner_left, y, inner_w, stats.value_h), [_Line(value, bold=True)],
                  stats.value_size, color=_PAL.primary)
        y += stats.value_h + _GEO.inner_gap
        _text_box(group.shapes, _Box(inner_left, y, inner_w, stats.labels[index]), [_Line(label)],
                  stats.label_size, space_after=_GEO.space_after_card)
        targets.append((group.shape_id, None))
    return targets


def _draw_columns(deck: _Deck, slide: Any, part: _Part, area: _Box) -> _Targets:
    """Дві колонки: панель із колом-значком, підзаголовком і його пунктами. Панель — група."""
    plan = part.plan
    groups = _column_groups(plan)
    columns = _measure_columns(plan, area)
    if columns is None:
        columns = _Columns(_TYPE.card_head[-1], _TYPE.body[-1], (area.width - _GEO.gap) / 2, area.height,
                           [_GEO.circle_small, _GEO.circle_small])
    chosen = deck.icons_for([f"{head} {' '.join(items)}" for head, items in groups], plan.title)
    top = _optical_top(area, columns.panel_h)
    head_w = columns.panel_w - 2 * _GEO.card_pad - _GEO.circle_small - _GEO.inner_gap
    body_w = columns.panel_w - 2 * _GEO.card_pad
    head_row = max(_GEO.circle_small, *columns.heads)
    targets: _Targets = []
    for index, ((head, items), icon) in enumerate(zip(groups, chosen, strict=True)):
        left = area.left + index * (columns.panel_w + _GEO.gap)
        inner_left, inner_top = left + _GEO.card_pad, top + _GEO.card_pad
        group = slide.shapes.add_group_shape()
        _rounded(group.shapes, _Box(left, top, columns.panel_w, columns.panel_h), _PAL.surface)
        _icon_circle(group.shapes, icon, inner_left, inner_top, _GEO.circle_small)
        head_h = columns.heads[index]
        _text_box(group.shapes, _Box(inner_left + _GEO.circle_small + _GEO.inner_gap,
                                     inner_top + max(0, (_GEO.circle_small - head_h) / 2), head_w, head_h),
                  [_Line(head, bold=True)], columns.head_size)
        body_top = inner_top + head_row + _GEO.inner_gap
        body_h = columns.panel_h - (body_top - top) - _GEO.card_pad
        _text_box(group.shapes, _Box(inner_left, body_top, body_w, body_h),
                  [_Line(layout.unquote(i), 0) for i in items], columns.size,
                  space_after=_GEO.space_after_body, bullet="char")
        targets.append((group.shape_id, None))
    return targets


def _draw_quote(deck: _Deck, slide: Any, part: _Part, area: _Box) -> _Targets:
    """Цитата: значок лапок, текст курсивом на панелі. Без анімації — її читають цілком."""
    plan = part.plan
    quote = _measure_quote(plan, area) or _Quote(_TYPE.quiz_q[-1], area.height, 0, area.height)
    top = _optical_top(area, quote.panel_h)
    _rounded(slide.shapes, _Box(area.left, top, area.width, quote.panel_h), _PAL.surface)
    icon = icons.role_icon("quote")
    deck.use([icon])
    inner_left, inner_top = area.left + _GEO.card_pad, top + _GEO.card_pad
    _picture(slide.shapes, icon, _Box(inner_left, inner_top, _GEO.quote_icon, _GEO.quote_icon), _PAL.primary)
    text_left = inner_left + _GEO.quote_icon + _GEO.card_pad
    text_w = _quote_text_w(area)
    _text_box(slide.shapes, _Box(text_left, inner_top, text_w, quote.quote_h),
              [_Line(layout.unquote(plan.items[0]))], quote.size, italic=True)
    if len(plan.items) > 1:
        _text_box(slide.shapes, _Box(text_left, inner_top + quote.quote_h + _GEO.inner_gap, text_w,
                                     quote.extra_h),
                  [_Line(layout.unquote(i)) for i in plan.items[1:]], level_size(quote.size, 1),
                  space_after=_GEO.space_after_body, color=_PAL.muted)
    return []


def _draw_table(deck: _Deck, slide: Any, part: _Part, area: _Box) -> _Targets:
    """Таблиця одним кеглем: шапка оливкова, рядки чергуються; стовпці — за обсягом тексту."""
    from pptx.enum.text import MSO_ANCHOR

    assert part.plan.table is not None
    header, rows = part.plan.table
    size = part.size or _TYPE.table[-1]
    widths = part.widths or _table_columns(header, rows, size, area.width)
    table_rows = [header, *rows]
    heights = [_row_height(row, widths, size, bold=i == 0) for i, row in enumerate(table_rows)]
    top = _optical_top(area, sum(heights))
    shape = slide.shapes.add_table(len(table_rows), len(widths), _emu(area.left), _emu(top),
                                   _emu(sum(widths)), _emu(sum(heights)))
    table = shape.table
    for column, width in enumerate(widths):
        table.columns[column].width = _emu(width)
    for r, (row, height) in enumerate(zip(table_rows, heights, strict=True)):
        table.rows[r].height = _emu(height)
        for c in range(len(widths)):
            cell = table.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = _rgb(_PAL.primary if r == 0 else
                                            (_PAL.surface if r % 2 == 0 else _PAL.paper))
            cell.margin_left = cell.margin_right = _emu(_GEO.cell_inset_x)
            cell.margin_top = cell.margin_bottom = _emu(_GEO.cell_inset_y)
            cell.vertical_anchor = MSO_ANCHOR.TOP
            frame = cell.text_frame
            frame.clear()
            frame.word_wrap = True
            paragraph = frame.paragraphs[0]
            _para(paragraph)
            text = _cell_text(row, c)
            only_markers = bool(text.strip()) and not strip_markers(text)
            _write(paragraph, text, size, color=_PAL.on_dark if r == 0 else _PAL.ink, bold=r == 0,
                   shrink_markers=not only_markers)
    return []


def _draw_table_chart(deck: _Deck, slide: Any, part: _Part, area: _Box) -> _Targets:
    """Числова таблиця ліворуч, її числовий стовпець — рідною діаграмою PowerPoint праворуч."""
    table_box, chart_box = _chart_boxes(area)
    assert part.plan.table is not None and part.size is not None and part.widths is not None
    header, rows = part.plan.table
    table_h = sum(_row_height(row, part.widths, part.size, bold=i == 0)
                  for i, row in enumerate([header, *rows]))
    chart_h = min(chart_box.height, max(table_h, _GEO.chart_bar_h * len(rows)))
    # Таблиця й діаграма — один блок: спільний верх в оптичному центрі поля.
    top = _optical_top(area, max(table_h, chart_h))
    _draw_table(deck, slide, part, replace(table_box, top=top, height=table_h))
    _bar_chart(slide, header, rows, replace(chart_box, top=top, height=chart_h))
    return []


def _number(cell: str) -> float | None:
    """«15,3 [1]», «1 200», «−4» → число; інше — порожній стовпчик."""
    text = strip_markers(cell).replace("\u00a0", "").replace(" ", "").replace("−", "-").replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def _bar_chart(slide: Any, header: list[str], rows: list[list[str]], box: _Box) -> None:
    """Один ряд кольору `primary`, підписи значень, без сітки й легенди, підписи — `caption`/`muted`."""
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_MARK
    from pptx.util import Pt

    column = layout.numeric_column(header, rows)
    assert column is not None
    name = plain(strip_markers(header[column]))
    data = CategoryChartData()
    data.categories = [plain(strip_markers(_cell_text(row, 0))) for row in rows]
    data.add_series(name, [_number(_cell_text(row, column)) for row in rows])
    frame = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, _emu(box.left), _emu(box.top),
                                   _emu(box.width), _emu(box.height), data)
    frame.name = f"Діаграма {name}"
    frame._element.nvGraphicFramePr.cNvPr.set("descr", f"Діаграма: {name} за стовпцем «{plain(header[0])}»")
    chart = frame.chart
    chart.has_legend = False
    chart.has_title = False
    chart.font.name = THEME.fonts.body
    chart.font.size = Pt(_TYPE.caption[0])
    chart.font.color.rgb = _rgb(_PAL.muted)
    plot = chart.plots[0]
    plot.gap_width = _GEO.chart_gap_width
    plot.vary_by_categories = False
    series = plot.series[0]
    series.format.fill.solid()
    series.format.fill.fore_color.rgb = _rgb(_PAL.primary)
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.show_value = True
    labels.position = XL_LABEL_POSITION.OUTSIDE_END
    labels.font.size = Pt(_TYPE.caption[0])
    labels.font.color.rgb = _rgb(_PAL.muted)
    values = chart.value_axis
    values.has_major_gridlines = values.has_minor_gridlines = False
    values.visible = False                        # значення вже на стовпчиках
    categories = chart.category_axis
    categories.has_major_gridlines = False
    categories.reverse_order = True               # згори вниз — як рядки таблиці
    categories.major_tick_mark = categories.minor_tick_mark = XL_TICK_MARK.NONE
    categories.format.line.fill.background()


def _draw_quiz(deck: _Deck, slide: Any, part: _Part, area: _Box) -> _Targets:
    """Питання видно одразу, відповідь — на клік: слайд працює як усне опитування.

    Питання й відповідь — окремі фігури верхнього рівня, тож на клік з'являється
    лише відповідь.
    """
    plan = part.plan
    assert plan.quiz is not None
    numbers = [plan.start + i for i in range(len(plan.quiz))]
    chosen_sizes = _quiz_sizes()[-1]
    for sizes in _quiz_sizes():
        heights = [_quiz_heights(q, a, n, sizes, area) for (q, a), n in zip(plan.quiz, numbers, strict=True)]
        total = sum(_quiz_block(*h) for h in heights) + _GEO.quiz_gap * (len(heights) - 1)
        if total <= area.height + _EPS:
            chosen_sizes = sizes
            break
    heights = [_quiz_heights(q, a, n, chosen_sizes, area)
               for (q, a), n in zip(plan.quiz, numbers, strict=True)]
    icon = icons.role_icon("quiz")
    deck.use([icon])
    width = area.width - _GEO.answer_indent
    left = area.left + _GEO.answer_indent
    top = _optical_top(area, sum(_quiz_block(*h) for h in heights) + _GEO.quiz_gap * (len(heights) - 1))
    answers: _Targets = []
    for (question, answer), number, (q_h, a_h) in zip(plan.quiz, numbers, heights, strict=True):
        room = area.top + area.height - top - max(_GEO.quiz_icon, q_h) - _GEO.inner_gap
        if len(plan.quiz) == 1 and answer and a_h > room:
            # Відповідь не вміщується й сама: рамка — на все місце, що лишилося; текст
            # не обрізається (це дефект переповнення, його ловить перевірка в PowerPoint).
            a_h = room
        _icon_circle(slide.shapes, icon, area.left, top, _GEO.quiz_icon)
        _text_box(slide.shapes, _Box(left, top, width, q_h), [_Line(f"{number}. {question}", bold=True)],
                  chosen_sizes[0])
        top += max(_GEO.quiz_icon, q_h)
        if answer:
            box = _rounded(slide.shapes, _Box(left, top + _GEO.inner_gap, width, a_h), _PAL.surface)
            frame = box.text_frame
            _frame(frame)
            frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = \
                _emu(_GEO.inner_gap)
            _fill(frame, [_Line(f"**Відповідь:** {answer}")], chosen_sizes[1], space_after=0, bullet="none")
            answers.append((box.shape_id, None))
            top += _GEO.inner_gap + a_h
        top += _GEO.quiz_gap
    return answers


def _sources_slide(deck: _Deck, part: _Part) -> Any:
    slide = deck.slide(1)
    area = _set_title(deck, slide, part.plan.title)
    body_box, panel_box = _bullet_boxes(area, False)
    body = slide.placeholders[1]
    _place(body, body_box)
    frame = body.text_frame
    frame.clear()
    _frame(frame)
    _fill(frame, [_Line(line) for line in part.plan.items], part.size or _TYPE.body[-1],
          space_after=_GEO.space_after_body, bullet="none", shrink_markers=False)
    _rounded(slide.shapes, panel_box, _PAL.surface)
    icon = icons.role_icon("sources")
    deck.use([icon])
    diameter = min(_GEO.panel_circle, panel_box.width - 2 * _GEO.card_pad)
    _icon_circle(slide.shapes, icon, panel_box.left + (panel_box.width - diameter) / 2,
                 panel_box.top + (panel_box.height - diameter) / 2, diameter)
    return slide


_DRAW: dict[str, Callable[[_Deck, Any, _Part, _Box], _Targets]] = {
    "bullets": _draw_bullets,
    "bullets_r": _draw_bullets,
    "icon_rows": _draw_rows,
    "icon_grid": _draw_grid,
    "cards": _draw_cards,
    "steps_h": _draw_steps_h,
    "steps_v": _draw_steps_v,
    "stats": _draw_stats,
    "two_column": _draw_columns,
    "quote": _draw_quote,
    "table": _draw_table,
    "table_chart": _draw_table_chart,
    "quiz": _draw_quiz,
}


# ---------------------------------------------------------------- макети
def _widen_layouts(prs: Any) -> None:
    """Розтягнути макети шаблону 4:3 на 16:9 — і для наших слайдів, і для тих,
    що викладач додасть сам: інакше новий слайд мав би заголовок у лівих 3/4."""
    factor = _GEO.slide_w / _GEO.template_w
    holders = list(prs.slide_master.placeholders)
    for layout_ in prs.slide_layouts:
        holders.extend(layout_.placeholders)
    for shape in holders:
        # Лише ті, що мають ВЛАСНІ координати: успадковані від майстра вже
        # розтягнуті разом із ним, і друге множення винесло б їх за край.
        if getattr(shape._element, "xfrm", None) is None:
            continue
        shape.left = int(shape.left * factor)
        shape.width = int(shape.width * factor)


# ------------------------------------------------- анімації та переходи (XML)
_P = "http://schemas.openxmlformats.org/presentationml/2006/main"


def _transition(slide: Any) -> None:
    """Плавний перехід «Вицвітання» — стандартний `p:fade`, без розширень p14."""
    from pptx.oxml import parse_xml

    element = parse_xml(f'<p:transition xmlns:p="{_P}" spd="med"><p:fade/></p:transition>')
    _insert_after_color_map(slide, element)


def _animate(slide: Any, targets: list[tuple[int, int | None]]) -> None:
    """Поява на клік (ефект «Вицвітання»): абзац фігури, фігура чи група цілком.

    Структура — та, що пише сам PowerPoint: кореневий вузол, головна
    послідовність і по групі «клік → ефект» на кожну ціль; у `bldLst` — як
    будувати фігуру з текстом (по абзацах чи цілком). Групи й картинки в
    `bldLst` не записуються: його `bldP` — лише для фігур із текстом.
    """
    from pptx.oxml import parse_xml

    ids = iter(range(3, 10_000))
    clicks = []
    for spid, paragraph in targets:
        text_target = (f'<p:txEl><p:pRg st="{paragraph}" end="{paragraph}"/></p:txEl>'
                       if paragraph is not None else "")
        target = f'<p:spTgt spid="{spid}">{text_target}</p:spTgt>'
        click, delay, effect, visible, fade = (next(ids) for _ in range(5))
        clicks.append(
            f'<p:par><p:cTn id="{click}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/>'
            f'</p:stCondLst><p:childTnLst><p:par><p:cTn id="{delay}" fill="hold"><p:stCondLst>'
            f'<p:cond delay="0"/></p:stCondLst><p:childTnLst><p:par><p:cTn id="{effect}" '
            f'presetID="10" presetClass="entr" presetSubtype="0" fill="hold" grpId="0" '
            f'nodeType="clickEffect"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
            f'<p:set><p:cBhvr><p:cTn id="{visible}" dur="1" fill="hold"><p:stCondLst>'
            f'<p:cond delay="0"/></p:stCondLst></p:cTn><p:tgtEl>{target}</p:tgtEl><p:attrNameLst>'
            f'<p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr><p:to>'
            f'<p:strVal val="visible"/></p:to></p:set><p:animEffect transition="in" filter="fade">'
            f'<p:cBhvr><p:cTn id="{fade}" dur="500"/><p:tgtEl>{target}</p:tgtEl></p:cBhvr>'
            f'</p:animEffect></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>'
            f'</p:childTnLst></p:cTn></p:par>'
        )
    text_shapes = _text_shape_ids(slide)
    builds = []
    for spid in dict.fromkeys(spid for spid, _ in targets):
        if spid not in text_shapes:
            continue
        by_paragraph = any(p is not None for s, p in targets if s == spid)
        builds.append(f'<p:bldP spid="{spid}" grpId="0" build="p"/>' if by_paragraph
                      else f'<p:bldP spid="{spid}" grpId="0" animBg="1"/>')
    build_list = f'<p:bldLst>{"".join(builds)}</p:bldLst>' if builds else ""
    timing = parse_xml(
        f'<p:timing xmlns:p="{_P}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" '
        f'nodeType="tmRoot"><p:childTnLst><p:seq concurrent="1" nextAc="seek"><p:cTn id="2" '
        f'dur="indefinite" nodeType="mainSeq"><p:childTnLst>{"".join(clicks)}</p:childTnLst>'
        f'</p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl>'
        f'</p:cond></p:prevCondLst><p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl>'
        f'<p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq></p:childTnLst></p:cTn></p:par>'
        f'</p:tnLst>{build_list}</p:timing>'
    )
    _insert_after_color_map(slide, timing)


def _text_shape_ids(slide: Any) -> set[int]:
    """Номери фігур верхнього рівня `p:sp` з текстом — лише їм потрібен `bldP`."""
    tree = slide._element.find(f"{{{_P}}}cSld/{{{_P}}}spTree")
    found: set[int] = set()
    for sp in tree.iterchildren(f"{{{_P}}}sp"):
        props = sp.find(f"{{{_P}}}nvSpPr/{{{_P}}}cNvPr")
        if props is not None and sp.find(f"{{{_P}}}txBody") is not None:
            found.add(int(props.get("id")))
    return found


def _insert_after_color_map(slide: Any, element: Any) -> None:
    """Порядок дочірніх `p:sld` фіксований схемою: cSld, clrMapOvr, transition,
    timing, extLst. Перехід ставиться перед таймінгом, таймінг — у кінець
    (але перед extLst)."""
    root = slide._element
    tag = element.tag.rsplit("}", 1)[-1]
    existing = root.find(f"{{{_P}}}timing")
    if tag == "transition" and existing is not None:
        existing.addprevious(element)
        return
    ext = root.find(f"{{{_P}}}extLst")
    if ext is not None:
        ext.addprevious(element)
    else:
        root.append(element)
