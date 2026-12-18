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
import itertools
import logging
import re
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from app.export import audit, fit, icons, layout, theme
from app.export import count as policy
from app.export.layout import SUB, SlideKind, SlidePlan
from app.export.outline import MARKER_RE, Outline, markers, plain, runs, strip_markers
from app.export.theme import THEME, Box, level_size, marker_size

if TYPE_CHECKING:
    from app.export.icons import Icon
    from app.export.intent import SlideTarget
    from app.export.render import SourceRef

__all__ = ["QUIZ_TITLE", "FitReport", "SectionFit", "fit_report", "render_pptx"]

log = logging.getLogger(__name__)

MAX_ITEMS = layout.MAX_ITEMS
QUIZ_PER_SLIDE = 3
SOURCES_PER_SLIDE = 8
SOURCES_PER_COLUMN = 4
MIN_SECTIONS_FOR_CONTENTS = 3

_PAL = THEME.palette
_GEO = THEME.geometry
_TYPE = THEME.type
_FILL = THEME.fill
_EPS = 1e-6

QUIZ_TITLE = "Питання для самоперевірки"
CLOSING_TITLE = "Запитання та обговорення"
_KICKER = "НАВЧАЛЬНА ПРЕЗЕНТАЦІЯ"
_CONTENTS_HINT = "У режимі показу (F5) натисніть розділ, щоб перейти до нього."
# Одне визначення вікторини з правилом прийняття скорочення (`count.QUIZ_HEADING`, R4-1).
_QUIZ_HEADING = policy.QUIZ_HEADING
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
    exhausted: bool = False                  # розріджений, і інші макети родини не допомогли
    relaid: bool = False                     # макет уже змінив аудит (R3-1 чи R3-7): більше не міняти
    split: bool = False                      # частина розділу на кілька слайдів (R3-8)
    dense: bool = False                      # кегль `body_dense`: так заощаджено слайд (R3-10, R3-11)
    compact: bool = False                    # проміжок між пунктами `inner_gap`: так заощаджено слайд (R3-11)
    gap: float | None = None                 # один проміжок між пунктами на всі частини розділу (AL-C-12)
    statement: bool = False                  # 1–2 короткі тези кеглем висновків, без маркерів (R3-11)
    figure: Any = None                       # рисунок слайда `figure_text` (figures.Figure)


@dataclass(slots=True)
class _Dense:
    """Бюджет щільного кроку на одну розкладку колоди (R3-10): символи розділів, поставлених
    на `body_dense`, у порядку колоди — не більше `DENSE_SHARE` усіх символів тексту."""

    total: int
    used: int = 0

    def take(self, chars: int) -> bool:
        if self.used + chars > theme.DENSE_SHARE * self.total:
            return False
        self.used += chars
        return True


def _chars(plan: SlidePlan) -> int:
    """Символи тексту розділу так, як їх побачить слухач: без розмітки й маркерів [n]."""
    return len(plain(strip_markers(plan.text())))


def render_pptx(
    outline: Outline,
    sources: Mapping[int, SourceRef],
    cited: Sequence[SourceRef],
    *,
    day: str,
    target: SlideTarget | None = None,
) -> tuple[bytes, dict[str, int], FitReport | None]:
    """Колода, її статистика й звіт підгонки під ціль (None без цілі) — той самий, що дав би
    `fit_report`, але без другого проходу підгонки (SC-C-9)."""
    data, stats, _, report = _render_deck(outline, sources, cited, day=day, target=target)
    return data, stats, report


def _render(
    outline: Outline,
    sources: Mapping[int, SourceRef],
    cited: Sequence[SourceRef],
    *,
    day: str,
    target: SlideTarget | None = None,
) -> tuple[bytes, dict[str, int], list[audit.Placed]]:
    """Колода, її статистика й те, що стало на кожному слайді змісту (для аудиту й тестів).
    `target` — кількість слайдів, яку назвав викладач (`_fit_to_target`); без неї — як завжди."""
    data, stats, placed, _ = _render_deck(outline, sources, cited, day=day, target=target)
    return data, stats, placed


def _render_deck(
    outline: Outline,
    sources: Mapping[int, SourceRef],
    cited: Sequence[SourceRef],
    *,
    day: str,
    target: SlideTarget | None = None,
) -> tuple[bytes, dict[str, int], list[audit.Placed], FitReport | None]:
    from pptx import Presentation
    from pptx.util import Inches

    from app.export.render import PROVENANCE

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(_GEO.slide_w), Inches(_GEO.slide_h)
    _widen_layouts(prs)

    sections = _plan(outline)
    fitted = _fit_to_target(sections, cited, target) if target is not None else None
    if fitted is None:
        # Кегль заголовків — разом із розкладкою: від нього залежить поле кожного слайда (AL-P-10).
        title_size, laid = _titled_layout(sections)
        with_contents, with_closing, listed = len(sections) >= MIN_SECTIONS_FOR_CONTENTS, True, sections
        source_lines = [f"**[{s.ordinal}]** {s.full()}" for s in cited]
    else:
        title_size, laid, listed = fitted.title_size, fitted.laid, [s for s, _ in fitted.laid]
        with_contents, with_closing = fitted.contents, fitted.closing
        source_lines = fitted.source_lines
    laid = _with_figures(laid, sources, title_size)
    parts = [part for _, section_parts in laid for part in section_parts]
    source_parts = _source_parts(source_lines, title_size)
    total = 1 + int(with_contents) + len(parts) + int(with_closing) + len(source_parts)
    deck = _Deck(prs, sources, total=total, title_size=title_size)

    cover = _cover(deck, outline.title, f"За матеріалами бази знань · {day}", sections)
    if not with_closing:
        # Без підсумку застереження «звірте з джерелами» — у нотатках титулу, а не губиться.
        cover.notes_slide.notes_text_frame.text = PROVENANCE.format(day=day)
    contents = _contents_slide(deck) if with_contents else None
    deck.contents = contents

    first_slide: dict[int, Any] = {}
    last = parts[-1] if parts else None
    for section, section_parts in laid:
        for part in section_parts:
            extra = fitted.quiz_notes if fitted is not None and part is last else ""
            slide = _content_slide(deck, part, notes=extra)
            first_slide.setdefault(id(section), slide)

    if with_closing:
        _closing(deck, outline.title, PROVENANCE.format(day=day))
    for part in source_parts:
        _sources_slide(deck, part)

    if contents is not None:
        _fill_contents(deck, contents, [(s.title, first_slide[id(s)]) for s in listed])
    _log_audit(deck.placed)

    props = prs.core_properties
    props.title = outline.title
    props.author = props.last_modified_by = "Асистент викладача"
    props.language = "uk-UA"
    props.created = props.modified = datetime.now()

    buffer = io.BytesIO()
    prs.save(buffer)
    questions = sum(len(p.plan.quiz or []) for p in parts)
    stats = {"slides": len(parts), "questions": questions}
    if fitted is not None:
        stats.update(fitted.stats)
        if fitted.stats.get("total") != total:
            log.warning("count: «%s» total %s != drawn %d", outline.title, fitted.stats.get("total"), total)
        stats["total"] = total
    report = fitted.report if fitted is not None else None
    return buffer.getvalue(), {k: v for k, v in stats.items() if v}, deck.placed, report


def _log_audit(placed: Sequence[audit.Placed]) -> None:
    """Аудит після малювання: заповнення кожного слайда — DEBUG, знахідки — за вагою."""
    for p in placed:
        log.debug("audit slide=%d kind=%s used=%.3f", p.number, p.kind, audit.used(p))
    for finding in audit.check(placed):
        level = logging.INFO if finding.code in ("sparse_unavoidable", "sparse") else logging.WARNING
        log.log(level, "audit slide=%d %s: %s", finding.slide, finding.code, finding.detail)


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
    """Назва слайда: без «Слайд 1.», маркерів і розмітки; одна крапка наприкінці знімається (A-15)."""
    title = _SLIDE_PREFIX.sub("", plain(strip_markers(text))).strip()
    if title.endswith(".") and not title.endswith(".."):
        title = title[:-1].rstrip()
    return title


def _sentences(text: str, *, force: bool = False) -> list[str]:
    """Довгий абзац на слайді — стіна тексту; ріжемо на речення-тези."""
    if len(text) <= 220 and not force:
        return [text]
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


# ------------------------------------------------------------- геометрія
_GLUE = re.compile(r" (?=\[\d)")
# Діапазон значень із пробілами довкола тире («20 - 40 м») не рветься перед тире: рядок не починається
# з тире (MQ-D13). Лише «число пробіл тире пробіл число»: число з одиницею загалом не чіпається.
_RANGE_GLUE = re.compile(r"(?<=\d) ([-\u2013\u2014]) (?=\d)")
# Після дефіса чи тире PowerPoint переносить і перед NBSP, а NBSP тоді відкриває новий рядок відступом
# («20 -» / « 40 м», COM на 21-B, AL-C-19). Тож одразу після тире пробіл завжди звичайний: там
# переносять і `fit.wrap`, і PowerPoint. U+2011 сам нерозривний і сюди не входить.
_NBSP_AFTER_DASH = re.compile("(?<=[\u2010\u2013\u2014\u2212-])\u00a0")


@lru_cache(maxsize=4096)  # той самий текст міряється багато разів (кеглі, макети, аудит)
def _glue(text: str) -> str:
    """Маркер [n] не відривається від слова: пробіл перед ним — нерозривний. Так само пробіли
    всередині посилання на джерело: «(с. 217» не рветься після «с.» (MQ-D11), і перед тире
    діапазону значень «20 - 40 м» (MQ-D13). Одразу після тире пробіл звичайний. Видимі знаки ті самі.

    Вставляється до вимірювання, тож `fit.wrap` і PowerPoint переносять однаково, і
    «[1].» не лишається сам на рядку. У тексті слайда — лише там, де абзац має
    кілька рядків: в однорядковому нерозривний пробіл нічого не змінює.
    """
    glued = _RANGE_GLUE.sub("\u00a0\\1 ", _GLUE.sub(" ", layout.glue_references(text)))
    return _NBSP_AFTER_DASH.sub(" ", glued)


def _stat_value(value: str) -> str:
    """Велике число з прийменником і одиницею («до 15 км») — одним словом: пробіли нерозривні,
    тож вимір і PowerPoint не переносять «км» на другий рядок (MQ-D5). Після тире — звичайний."""
    return _NBSP_AFTER_DASH.sub(" ", value.replace(" ", "\u00a0"))


@dataclass(frozen=True, slots=True)
class _Line:
    """Абзац рамки: текст із розміткою, рівень (None — без маркера), жирність."""

    text: str
    level: int | None = None
    bold: bool = False

    def measure(self) -> fit.Paragraph:
        """Текст так, як його запише `_write`: без розмітки, але з нерозривними пробілами.
        `plain` замінив би їх звичайними, і вимір розривав би «слово [n]» і «1 234 км», а
        PowerPoint — ні (AL-C-1)."""
        pieces = runs(_glue(self.text))
        bold = self.bold or any(is_bold for _, is_bold, _ in pieces)
        return "".join(piece for piece, _, _ in pieces), self.level, bold


def _block(lines: Sequence[_Line], size: int, width: float, *, space_after: float = 0) -> float:
    return fit.block_height_in([line.measure() for line in lines], size, width, space_after_pt=space_after)


def _ink_w(lines: Sequence[_Line], size: int, width: float) -> float:
    """Ширина тексту в рамці: від її лівого краю до кінця найдовшого рядка (AL-P-5)."""
    widest: float = 0
    for line in lines:
        text, level, bold = line.measure()
        line_size = level_size(size, level)
        indent = _GEO.mar_l[level] if level is not None else 0
        rows = fit.wrap(text, line_size, fit.usable_width_in(width, level), bold=bold)
        widest = max(widest, indent + max(fit.text_width_pt(r, line_size, bold=bold) for r in rows) / 72)
    return min(width, _GEO.inset_x + widest)


# Де PowerPoint може перенести рядок між словами: пробіл і місце після дефіса.
_WORD_BREAK = re.compile(r" |(?<=-)")


def _whole_words(lines: Sequence[_Line], size: int, width: float) -> bool:
    """Кожне слово (з нерозривним пробілом перед [n] — разом із маркером) вміщується в рядок
    рамки: PowerPoint не розріже його навпіл і не перенесе саму кому чи крапку."""
    for line in lines:
        text, level, bold = line.measure()
        usable = fit.usable_width_in(width, level) * 72
        line_size = level_size(size, level)
        if any(fit.text_width_pt(word, line_size, bold=bold) > usable for word in _WORD_BREAK.split(text)):
            return False
    return True


def _head_fits(head: str, size: int, width: float) -> bool:
    """Заголовок картки чи колонки: не більше двох рядків і без слова, розірваного навпіл."""
    line = _Line(head, bold=True)
    return (fit.line_count(line.measure()[0], size, width, bold=True) <= 2
            and _whole_words([line], size, width))


def _title_lines(title: str, size: int) -> int:
    return max(1, fit.line_count(title, size, _GEO.title_w, bold=True))


def _area(title: str, size: int) -> Box:
    """Поле під зміст слайда: під заголовком у його рядках, вище колонтитула (AL-P-10)."""
    top = _GEO.content_top(_title_lines(title, size), size)
    return Box(_GEO.margin, top, _GEO.content_w, _GEO.content_bottom - top)


def _tighter(size: int, *titles: str) -> Box:
    return min((_area(title, size) for title in titles), key=lambda box: box.height)


def _titled_layout(sections: list[SlidePlan], attempts: Mapping[int, str] | None = None,
                   ) -> tuple[int, list[tuple[SlidePlan, list[_Part]]]]:
    """Кегль заголовків колоди й розкладка з ним. Кегль — найбільший, за якого кожен заголовок
    (і його «(продовження)», і службові) вміщується у два рядки цілими словами й зміст не займає
    більше слайдів, ніж на нижньому кеглі: більший заголовок не має коштувати зайвого слайда.
    `attempts` — спроби компактності розділів під названу кількість слайдів (`_fit_to_target`)."""
    titles = [t for s in sections for t in (s.title, layout.continued_title(s.title))]
    titles += ["Зміст", "Джерела", "Джерела (продовження)"]
    floor = _TYPE.title[-1]
    floor_laid = _lay_out(sections, floor, attempts)
    count = sum(len(parts) for _, parts in floor_laid)
    for size in _TYPE.title:
        if size == floor:
            break
        if any(fit.line_count(t, size, _GEO.title_w, bold=True) > _GEO.title_lines
               or not _whole_words([_Line(t, bold=True)], size, _GEO.title_w) for t in titles):
            continue
        laid = _lay_out(sections, size, attempts)
        if sum(len(parts) for _, parts in laid) <= count:
            return size, laid
    return floor, floor_laid


def _optical_top(area: Box, block: float) -> float:
    """Верх блоку вмісту: коротший за поле блок стоїть в оптичному центрі, а не впритул
    під заголовком; вищий — від верху поля. Заголовок не рухається."""
    return area.top + max(0, (area.height - block) * _GEO.optical_share)


def _content_box(geom: Any, area: Box) -> Box:
    """Коробка змісту на слайді: чорнило блоку там, де блок стане (оптичний верх)."""
    top = _optical_top(area, geom.height)
    return Box(area.left + geom.ink.left, top + geom.ink.top, geom.ink.width, geom.ink.height)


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


def _gaps() -> tuple[float, float]:
    """Проміжок між блоками: великий, якщо вміщується, інакше малий (A-19)."""
    return _GEO.gap_l, _GEO.gap_s


def _stretches() -> list[float]:
    """Розтяг картки: від виміряної висоти до `stretch_cap` її, п'ятьма кроками."""
    steps = 4
    return [1 + (_GEO.stretch_cap - 1) * k / steps for k in range(steps + 1)]


# ------------------------------------------------------------ ріст елементів
def _closest(cands: Sequence[Any], area: Box) -> Any | None:
    """Крок росту, найближчий до цільового заповнення; за рівності — перший (більший).

    Ріст — елементами (кегль, коло, проміжок, висота картки), а не довільними
    проміжками; зупиняється біля `Fill.target_median`, бо ціль двобічна: слайд,
    набитий до країв, так само далекий від колод Claude, як і порожній.

    Варіант, у якому слово ширше за свій рядок (`cut`), не береться: PowerPoint розрізав би
    його посеред (AL-C-1). Тоді ріст іде до меншого кегля, а далі — інший макет ланцюжка.
    """
    fitting = [c for c in cands if c.height <= area.height + _EPS and not c.cut]
    if not fitting:
        return None
    return min(fitting, key=lambda c: abs(audit.share(c.ink.width, c.ink.height, area) - _FILL.target_median))


def _grow(per_size: Iterable[list[Any]], area: Box, *, force: bool = False) -> Any | None:
    """Найбільший кегль, за якого щось уміщується; у ньому — крок, найближчий до цілі.

    `force` — коли не вміщується нічого: найменший варіант (переповнення чи розрізане слово —
    їх бачить аудит: `overflow`, `cut_word`).
    """
    last: list[Any] = []
    for cands in per_size:
        best = _closest(cands, area)
        if best is not None:
            return best
        last = cands or last
    return last[-1] if force and last else None


# ------------------------------------------------------------ вимірювання
@dataclass(frozen=True, slots=True)
class _Rows:
    """Стовпчик рядків «коло — текст»: кегль, коло, проміжок, висоти тексту й рядків."""

    size: int
    circle: float
    gap: float
    offset: float                # відступ тексту від лівого краю поля
    texts: tuple[float, ...]
    rows: tuple[float, ...]
    height: float
    ink: Box
    cut: bool = False            # слово ширше за свій рядок (AL-C-1)


def _rows(texts: Sequence[str], area: Box, *, scale: Sequence[int], circles: Sequence[float],
          offset: Callable[[float], float], force: bool = False,
          gaps: Sequence[float] | None = None) -> _Rows | None:
    lines = [[_Line(text)] for text in texts]
    if not lines:
        return None

    def per_size() -> Iterable[list[_Rows]]:
        for size in scale:
            cands: list[_Rows] = []
            for circle in circles:
                left = offset(circle)
                text_w = area.width - left
                heights = [_block(line, size, text_w) for line in lines]
                rows = [max(circle, h) for h in heights]
                ink_w = left + max(_ink_w(line, size, text_w) for line in lines)
                cut = not all(_whole_words(line, size, text_w) for line in lines)
                for gap in gaps or _gaps():
                    height = sum(rows) + gap * (len(rows) - 1)
                    cands.append(_Rows(size, circle, gap, left, tuple(heights), tuple(rows), height,
                                       Box(0, 0, ink_w, height), cut))
            yield cands

    return _grow(per_size(), area, force=force)


def _rows_offset(circle: float) -> float:
    return circle + _GEO.card_pad


def _steps_v_offset(circle: float = _GEO.step_circle_v) -> float:
    return circle + _GEO.inner_gap + _GEO.step_icon + _GEO.card_pad


def _measure_rows(plan: SlidePlan, area: Box, *, force: bool = False) -> _Rows | None:
    return _rows([_item_text(i) for i in plan.items], area, scale=_TYPE.body, circles=_GEO.circle_ladder,
                 offset=_rows_offset, force=force)


def _measure_steps_v(plan: SlidePlan, area: Box, *, force: bool = False,
                     scale: Sequence[int] | None = None, gaps: Sequence[float] | None = None) -> _Rows | None:
    return _rows([_item_text(i) for i in plan.items], area, scale=scale or _TYPE.body,
                 circles=(_GEO.step_circle_v,), offset=_steps_v_offset, force=force, gaps=gaps)


def _measure_takeaways(plan: SlidePlan, area: Box, *, force: bool = False) -> _Rows | None:
    return _rows([layout.unquote(i.removeprefix(SUB)) for i in plan.items], area, scale=_TYPE.takeaway,
                 circles=_GEO.circle_ladder, offset=_rows_offset, force=force)


@dataclass(frozen=True, slots=True)
class _Bullets:
    """Тези в плейсхолдері й коло зі значком поруч: кегль і проміжок між тезами."""

    size: int
    gap: float
    body_w: float
    text_h: float
    height: float
    ink: Box
    cut: bool = False


def _bullets_body_w(area: Box) -> float:
    return area.width - _GEO.panel_circle - _GEO.gap_l


def _statement_lines(plan: SlidePlan) -> list[_Line]:
    """Тези-твердження: без маркера й відступу рівня (R3-11)."""
    return [_Line(layout.unquote(item), None) for item in plan.items]


def _measure_bullets(plan: SlidePlan, area: Box, *, sizes: Sequence[int] | None = None,
                     force: bool = False, gaps: Sequence[float] | None = None,
                     statement: bool = False) -> _Bullets | None:
    """Тези поруч із колом. `gaps` — лише ці проміжки між тезами (компактний розділ — `inner_gap`);
    `statement` — 1–2 тези кеглем висновків, без маркерів (R3-11)."""
    lines = _statement_lines(plan) if statement else _bullet_lines(plan)
    body_w = _bullets_body_w(area)

    def per_size() -> Iterable[list[_Bullets]]:
        for size in sizes or (_TYPE.takeaway if statement else _TYPE.body):
            cands = []
            cut = not _whole_words(lines, size, body_w)
            for gap in gaps or _gaps():
                text_h = _block(lines, size, body_w, space_after=gap * 72)
                height = max(text_h, _GEO.panel_circle)
                cands.append(_Bullets(size, gap, body_w, text_h, height, Box(0, 0, area.width, height), cut))
            yield cands

    return _grow(per_size(), area, force=force)


@dataclass(frozen=True, slots=True)
class _Cells:
    """Сітка карток чи плиток: кеглі, коло, проміжок, розміри комірки (з розтягом)."""

    size: int
    head: int                    # кегль заголовка картки чи значення; 0 — без нього
    circle: float
    gap: float
    columns: int
    rows: int
    cell_w: float
    cell_h: float
    head_row: float              # рядок кола й заголовка (картки) чи значка й значення (числа)
    heads: tuple[float, ...]
    texts: tuple[float, ...]
    height: float
    ink: Box
    stacked: bool = False        # заголовок під колом, а не поруч
    cut: bool = False


@dataclass(frozen=True, slots=True)
class _Content:
    """Зміст комірки на одному кеглі — те, що `inner` дає загальному росту сітки."""

    size: int
    head: int
    head_row: float
    heads: tuple[float, ...]
    texts: tuple[float, ...]
    height: float                # висота змісту комірки
    inks: tuple[float, ...]      # ширина чорнила в кожній комірці
    stacked: bool = False
    cut: bool = False            # слово ширше за свій рядок (AL-C-1)


def _head_row(terms: Sequence[str], size: int, circle: float,
              cell_w: float) -> tuple[tuple[float, ...], float, tuple[float, ...], bool] | None:
    """Заголовки комірок: поруч із колом, якщо кожен уміщується там цілими словами; інакше —
    під колом на всю ширину. Дає висоти, рядок заголовка, ширину чорнила кола із заголовком
    у кожній комірці й «під колом»."""
    body_w = cell_w - 2 * _GEO.card_pad
    side_w = body_w - circle - _GEO.inner_gap
    for stacked, width in ((False, side_w), (True, body_w)):
        if width <= 0 or not all(_head_fits(t, size, width) for t in terms if t):
            continue
        heads = tuple(_block([_Line(t, bold=True)], size, width) if t else 0 for t in terms)
        inks = [_ink_w([_Line(t, bold=True)], size, width) if t else 0 for t in terms]
        if stacked:
            return heads, circle + _GEO.inner_gap + max(heads), tuple(max(circle, i) for i in inks), True
        side = tuple(circle + _GEO.inner_gap + i if i else circle for i in inks)
        return heads, max(circle, *heads), side, False
    return None


def _cells(count: int, area: Box, *, columns: int | None = None,
           inner: Callable[[float, float], Iterable[_Content]],
           circles: Sequence[float], force: bool = False) -> _Cells | None:
    """Загальний ріст сітки: `inner(cell_w, circle)` дає за кеглями (від більшого) варіанти
    змісту комірки (`_Content`). Чорнило — від кола першої комірки до кінця тексту тієї,
    що сягає найдалі праворуч (неповний рядок стоїть по центру, як на слайді)."""
    cols, rows = (columns, 1) if columns else _grid_shape(count)

    def ink_x(cell_w: float, gap: float, inks: Sequence[float]) -> tuple[float, float]:
        lefts, rights = [], []
        for index, ink in enumerate(inks):
            row, column = divmod(index, cols)
            in_row = min(cols, count - row * cols)
            left = (area.width - in_row * cell_w - (in_row - 1) * gap) / 2 + column * (cell_w + gap)
            lefts.append(left + _GEO.card_pad)
            rights.append(left + _GEO.card_pad + ink)
        return min(lefts), max(rights)

    def per_size() -> Iterable[list[_Cells]]:
        by_size: dict[int, list[_Cells]] = {}
        order: list[int] = []
        for circle in circles:
            for gap in _gaps():
                cell_w = (area.width - (cols - 1) * gap) / cols
                for c in inner(cell_w, circle):
                    measured = 2 * _GEO.card_pad + c.height
                    left, right = ink_x(cell_w, gap, c.inks)
                    for stretch in _stretches():
                        cell_h = measured * stretch
                        height = rows * cell_h + (rows - 1) * gap
                        ink = Box(left, _GEO.card_pad, right - left, (rows - 1) * (cell_h + gap) + c.height)
                        if c.size not in by_size:
                            by_size[c.size] = []
                            order.append(c.size)
                        by_size[c.size].append(_Cells(c.size, c.head, circle, gap, cols, rows, cell_w, cell_h,
                                                      c.head_row, c.heads, c.texts, height, ink, c.stacked,
                                                      c.cut))
        for size in sorted(order, reverse=True):
            yield by_size[size]

    return _grow(per_size(), area, force=force)


def _measure_grid(plan: SlidePlan, area: Box, *, force: bool = False) -> _Cells | None:
    lines = [[_Line(_item_text(i))] for i in plan.items]

    def inner(cell_w: float, circle: float) -> Iterable[_Content]:
        text_w = cell_w - 2 * _GEO.card_pad
        side_w = text_w - circle - _GEO.inner_gap
        for size in _TYPE.card_body:
            # Коло вгорі, текст під ним — або коло ліворуч, текст поруч (нижча плитка).
            heights = tuple(_block(line, size, text_w) for line in lines)
            inks = tuple(max(circle, _ink_w(line, size, text_w)) for line in lines)
            whole = all(_whole_words(line, size, text_w) for line in lines)
            yield _Content(size, 0, circle, (), heights, circle + _GEO.inner_gap + max(heights), inks, True,
                           cut=not whole)
            if side_w > 0 and all(_whole_words(line, size, side_w) for line in lines):
                beside = tuple(_block(line, size, side_w) for line in lines)
                side = tuple(circle + _GEO.inner_gap + _ink_w(line, size, side_w) for line in lines)
                yield _Content(size, 0, circle, (), beside, max(circle, *beside), side, False)

    return _cells(len(lines), area, inner=inner, circles=_GEO.circle_ladder, force=force)


def _card_pairs(plan: SlidePlan) -> list[tuple[str, str]]:
    """(заголовок, текст) карток; пояснення під терміном — з великої літери."""
    stats = layout.candidates(plan)[0] == "stats"
    out = []
    for item in plan.items:
        term, text = layout.card_of(item, stats=stats)
        number = layout.stat_of(item)
        if number is not None and term == number[0]:
            term = _stat_value(term)                    # число з одиницею — заголовок картки (MQ-D5)
        out.append((term, text[:1].upper() + text[1:] if term else text))
    return out


def _measure_cards(plan: SlidePlan, area: Box, *, force: bool = False) -> _Cells | None:
    pairs = _card_pairs(plan)

    def inner(cell_w: float, circle: float) -> Iterable[_Content]:
        body_w = cell_w - 2 * _GEO.card_pad
        for head_size in _TYPE.card_head:
            row = _head_row([term for term, _ in pairs], head_size, circle, cell_w)
            if row is None:
                continue
            heads, head_row, head_inks, stacked = row
            for size in _TYPE.card_body:
                bodies = tuple(_block([_Line(text)], size, body_w) for _, text in pairs)
                inks = tuple(max(head, _ink_w([_Line(text)], size, body_w))
                             for head, (_, text) in zip(head_inks, pairs, strict=True))
                height = head_row + _GEO.inner_gap + max(bodies)
                whole = all(_whole_words([_Line(text)], size, body_w) for _, text in pairs)
                yield _Content(size, head_size, head_row, heads, bodies, height, inks, stacked, cut=not whole)

    return _cells(len(pairs), area, inner=inner, circles=_GEO.circle_ladder, force=force)


def _measure_stats(plan: SlidePlan, area: Box, *, force: bool = False) -> _Cells | None:
    pairs = [layout.stat_of(item) for item in plan.items]
    if any(pair is None for pair in pairs):
        return None
    values = [_stat_value(pair[0]) for pair in pairs if pair]
    labels = [[_Line(pair[1])] for pair in pairs if pair]

    def inner(cell_w: float, circle: float) -> Iterable[_Content]:
        inner_w = cell_w - 2 * _GEO.card_pad
        for value_size in _TYPE.stat:
            if not all(fit.line_count(v, value_size, inner_w, bold=True) == 1 for v in values):
                continue
            value_h = _block([_Line(values[0], bold=True)], value_size, inner_w)
            head_row = circle + _GEO.inner_gap + value_h
            for size in _TYPE.body:
                heights = tuple(_block(label, size, inner_w) for label in labels)
                inks = tuple(max(circle, _ink_w([_Line(v, bold=True)], value_size, inner_w),
                                 _ink_w(label, size, inner_w))
                             for v, label in zip(values, labels, strict=True))
                height = head_row + _GEO.inner_gap + max(heights)
                whole = all(_whole_words(label, size, inner_w) for label in labels)
                yield _Content(size, value_size, head_row, (), heights, height, inks, cut=not whole)

    return _cells(len(values), area, columns=len(values), inner=inner, circles=(_GEO.stat_icon,), force=force)


def _column_groups(plan: SlidePlan) -> list[tuple[str, list[str]]]:
    groups: list[tuple[str, list[str]]] = []
    for item in plan.items:
        if layout.is_subheading(item):
            groups.append((item.strip(), []))
        elif groups:
            groups[-1][1].append(item)
    return groups


def _measure_columns(plan: SlidePlan, area: Box, *, force: bool = False) -> _Cells | None:
    groups = _column_groups(plan)
    if len(groups) != 2:
        return None

    def inner(cell_w: float, circle: float) -> Iterable[_Content]:
        body_w = cell_w - 2 * _GEO.card_pad
        for head_size in _TYPE.card_head:
            row = _head_row([head for head, _ in groups], head_size, circle, cell_w)
            if row is None:
                continue
            heads, head_row, head_inks, stacked = row
            for size in _TYPE.body:
                bodies = [[_Line(layout.unquote(i), 0) for i in items] for _, items in groups]
                texts = tuple(_block(body, size, body_w, space_after=_GEO.space_after_body)
                              for body in bodies)
                inks = tuple(max(head, _ink_w(body, size, body_w))
                             for head, body in zip(head_inks, bodies, strict=True))
                height = head_row + _GEO.inner_gap + max(texts)
                whole = all(_whole_words(body, size, body_w) for body in bodies)
                yield _Content(size, head_size, head_row, heads, texts, height, inks, stacked, cut=not whole)

    return _cells(2, area, columns=2, inner=inner, circles=_GEO.circle_ladder, force=force)


@dataclass(frozen=True, slots=True)
class _StepsH:
    size: int
    circle: float
    column_w: float
    texts: tuple[float, ...]
    height: float
    ink: Box
    cut: bool = False


def _measure_steps_h(plan: SlidePlan, area: Box, *, force: bool = False) -> _StepsH | None:
    lines = [[_Line(_item_text(i))] for i in plan.items]
    count = len(lines)
    # Між кроками — `gap_l`, у ньому по центру шеврон (R3-4).
    column_w = (area.width - (count - 1) * _GEO.gap_l) / count

    def per_size() -> Iterable[list[_StepsH]]:
        for size in _TYPE.body:
            heights = tuple(_block(line, size, column_w) for line in lines)
            last = _ink_w(lines[-1], size, column_w)
            cut = not all(_whole_words(line, size, column_w) for line in lines)
            cands = []
            for circle in _GEO.circle_ladder:
                if circle + _GEO.inner_gap + _GEO.step_icon > column_w:
                    continue
                height = circle + _GEO.inner_gap + max(heights)
                lead_w = circle + _GEO.inner_gap + _GEO.step_icon
                ink_w = (count - 1) * (column_w + _GEO.gap_l) + max(last, lead_w)
                cands.append(_StepsH(size, circle, column_w, heights, height, Box(0, 0, ink_w, height), cut))
            yield cands

    return _grow(per_size(), area, force=force)


@dataclass(frozen=True, slots=True)
class _Callout:
    """Тези ліворуч і 1–2 великі числа праворуч (AL-P-12)."""

    size: int
    value_size: int
    gap: float
    body_w: float
    side_w: float
    text_h: float
    values: tuple[float, ...]
    labels: tuple[float, ...]
    side_h: float
    height: float
    ink: Box
    cut: bool = False


def _callout_split(plan: SlidePlan) -> tuple[list[str], list[tuple[str, str]]]:
    """Звичайні тези — ліворуч; тези з числом з одиницею — праворуч (значення, підпис з [n])."""
    left: list[str] = []
    right: list[tuple[str, str]] = []
    for item in plan.items:
        pair = layout.stat_of(item, strict=True)
        if pair is None:
            left.append(item)
        else:
            right.append((_stat_value(pair[0]), pair[1]))
    return left, right


def _measure_callout(plan: SlidePlan, area: Box, *, force: bool = False) -> _Callout | None:
    left, right = _callout_split(plan)
    if not left or not right:
        return None
    side_w = area.width * _GEO.callout_share
    body_w = area.width - side_w - _GEO.gap_l
    lines = [_Line(layout.unquote(i), 0) for i in left]

    def per_size() -> Iterable[list[_Callout]]:
        for size in _TYPE.body:
            labels = tuple(_block([_Line(label)], size, side_w) for _, label in right)
            cut = not (_whole_words(lines, size, body_w)
                       and all(_whole_words([_Line(label)], size, side_w) for _, label in right))
            cands = []
            for value_size in _TYPE.stat:
                if not all(fit.line_count(v, value_size, side_w, bold=True) == 1 for v, _ in right):
                    continue
                value_h = _block([_Line(right[0][0], bold=True)], value_size, side_w)
                values = tuple(value_h for _ in right)
                side_h = sum(_GEO.stat_icon + 2 * _GEO.inner_gap + value_h + label for label in labels) \
                    + _GEO.gap_s * (len(right) - 1)
                for gap in _gaps():
                    text_h = _block(lines, size, body_w, space_after=gap * 72)
                    height = max(text_h, side_h)
                    cands.append(_Callout(size, value_size, gap, body_w, side_w, text_h, values, labels,
                                          side_h, height, Box(0, 0, area.width, height), cut))
            yield cands

    return _grow(per_size(), area, force=force)


@dataclass(frozen=True, slots=True)
class _Quote:
    size: int
    quote_h: float
    extra_h: float
    panel_h: float
    height: float
    ink: Box
    cut: bool = False


def _quote_text_w(area: Box) -> float:
    return area.width - 2 * _GEO.card_pad - _GEO.quote_icon - _GEO.card_pad


def _measure_quote(plan: SlidePlan, area: Box, *, force: bool = False) -> _Quote | None:
    text_w = _quote_text_w(area)
    quote = [_Line(layout.unquote(plan.items[0]))]
    extra = [_Line(layout.unquote(i)) for i in plan.items[1:]]

    def per_size() -> Iterable[list[_Quote]]:
        for size in _TYPE.quiz_q:
            quote_h = _block(quote, size, text_w)
            extra_h = (_block(extra, level_size(size, 1), text_w, space_after=_GEO.space_after_body)
                       if extra else 0)
            body_h = quote_h + (_GEO.inner_gap + extra_h if extra else 0)
            panel_h = 2 * _GEO.card_pad + max(_GEO.quote_icon, body_h)
            pad = _GEO.card_pad
            ink = Box(pad, pad, area.width - 2 * pad, panel_h - 2 * pad)
            cut = not (_whole_words(quote, size, text_w) and _whole_words(extra, level_size(size, 1), text_w))
            yield [_Quote(size, quote_h, extra_h, panel_h, panel_h, ink, cut)]

    return _grow(per_size(), area, force=force)


@dataclass(frozen=True, slots=True)
class _FigureText:
    """Тези ліворуч, рисунок із підписом праворуч (A-8): кегль, проміжок, розміри обох колонок."""

    size: int
    gap: float
    text_w: float
    side_w: float
    text_h: float
    figure_w: float
    figure_h: float
    caption_h: float
    side_h: float
    height: float
    ink: Box
    cut: bool = False


def _figure_caption(figure: Any) -> str:
    return f"Рис.: {figure.source.short()}"


def _measure_figure_text(plan: SlidePlan, area: Box, figure: Any, *,
                         force: bool = False) -> _FigureText | None:
    """Рисунок займає `figure_share` ширини поля (пропорції зберігаються), тези — решту."""
    lines = _bullet_lines(plan)
    side_w = area.width * _GEO.figure_share
    text_w = area.width - side_w - _GEO.gap_l
    caption = [_Line(_figure_caption(figure))]
    caption_h = _block(caption, _TYPE.caption[0], side_w)
    room = area.height - caption_h - _GEO.inner_gap
    if (room <= 0 or figure.width_px <= 0 or figure.height_px <= 0
            or not _whole_words(caption, _TYPE.caption[0], side_w)):
        return None
    scale = min(side_w / figure.width_px, room / figure.height_px)
    figure_w, figure_h = figure.width_px * scale, figure.height_px * scale
    side_h = figure_h + _GEO.inner_gap + caption_h
    right = text_w + _GEO.gap_l + (side_w + figure_w) / 2

    def per_size() -> Iterable[list[_FigureText]]:
        for size in _TYPE.body:
            cands = []
            cut = not _whole_words(lines, size, text_w)
            for gap in _gaps():
                text_h = _block(lines, size, text_w, space_after=gap * 72)
                height = max(text_h, side_h)
                cands.append(_FigureText(size, gap, text_w, side_w, text_h, figure_w, figure_h, caption_h,
                                         side_h, height, Box(0, 0, right, height), cut))
            yield cands

    return _grow(per_size(), area, force=force)


_MEASURE: dict[str, Callable[..., Any]] = {
    "icon_rows": _measure_rows,
    "icon_grid": _measure_grid,
    "cards": _measure_cards,
    "steps_h": _measure_steps_h,
    "stats": _measure_stats,
    "two_column": _measure_columns,
    "quote": _measure_quote,
    "takeaways": _measure_takeaways,
    "stat_callout": _measure_callout,
}


def _fits(kind: SlideKind, plan: SlidePlan, area: Box) -> bool:
    if kind == "steps_v":
        # Кроки стовпцем діляться на слайди; не вміщується лише крок, задовгий і сам.
        return all(_measure_steps_v(replace(plan, items=[item]), area) is not None for item in plan.items)
    measure = _MEASURE.get(kind)
    return measure is None or measure(plan, area) is not None


# ------------------------------------------------------------- поділ колоди
def _lay_out(sections: list[SlidePlan], title_size: int | None = None,
             attempts: Mapping[int, str] | None = None) -> list[tuple[SlidePlan, list[_Part]]]:
    """Макет кожного розділу й поділ на слайди; сусідні слайди — різні.

    Розріджений слайд (нижче `Fill.min_slide`) пробує інший макет тієї самої родини
    (R3-1). Якщо той макет зайнятий попереднім слайдом, попередній може раз обмінятися
    з ним (R3-7). Не допомогло — слайд лишається, як є, і аудит позначає його
    `sparse_unavoidable`.

    `attempts` — номер розділу → спроба під названу кількість слайдів (`_attempt_parts`); розділ
    без спроби — звичайна розкладка.
    """
    if title_size is None:
        return _titled_layout(sections, attempts)[1]
    out: list[tuple[SlidePlan, list[_Part]]] = []
    previous: SlideKind | None = None
    last_plain: SlideKind | None = None
    dense = _Dense(sum(_chars(section) for section in sections))
    for index, section in enumerate(sections):
        kind = layout.choose(section, previous=previous, last_plain=last_plain)
        attempt = attempts.get(index) if attempts else None
        parts = (_fit_parts(kind, section, previous, title_size, dense) if attempt is None
                 else _attempt_parts(kind, section, previous, title_size, attempt))
        if theme.AUDIT_RELAYOUT:
            parts = _relayout(parts, previous, title_size)
            swap = _look_back(out, parts, title_size) if parts[0].exhausted else None
            if swap is not None:
                out[-1] = (out[-1][0], [swap[0]])
                parts = [swap[1]]
        out.append((section, parts))
        # Після обміну сусід і «останній простий» — з нових макетів, не з початкових.
        previous = parts[-1].kind
        last_plain = next((p[0].kind for _, p in reversed(out)
                           if p[0].kind in (*layout.PLAIN_KINDS, "bullets_r")), None)
    return out


def _relayout(parts: list[_Part], previous: SlideKind | None, title_size: int) -> list[_Part]:
    """Не більше двох спроб на слайд; лише слайд, що не ділиться на продовження.

    Розділ на кілька слайдів не перекладається: кожна частина тримає макет розділу. Тож
    його частини вже вичерпані, і легка частина — `sparse_unavoidable` (R3-8).
    """
    if len(parts) > 1:
        return [replace(p, exhausted=True, split=True) for p in parts]
    if not parts or parts[0].kind in _FILL.exempt:
        return parts
    part = parts[0]
    area = _area(part.plan.title, title_size)
    if _dry_used(part, area) >= _FILL.min_slide:
        return parts
    for alternative in layout.family_alternatives(part.kind, part.plan)[:2]:
        if alternative == previous or not _single(alternative, part.plan, area):
            continue
        candidate = _Part(alternative, part.plan, numbered=part.numbered, relaid=True)
        if _dry_used(candidate, area) >= _FILL.min_slide:
            log.debug("audit: «%s» %s → %s", part.plan.title, part.kind, alternative)
            return [candidate]
    return [replace(part, exhausted=True)]


def _look_back(out: list[tuple[SlidePlan, list[_Part]]], parts: list[_Part],
               title_size: int) -> tuple[_Part, _Part] | None:
    """Обмін із попереднім слайдом (R3-7): розріджений слайд N бере макет K своєї родини,
    якого не взяв лише тому, що K — макет слайда N−1, а N−1 переходить на інший макет
    своєї родини. Лише на крок назад, без рекурсії; кожен слайд міняється щонайбільше раз.
    Дає (новий N−1, новий N) або None — тоді нічого не змінюється."""
    if not out or len(parts) != 1 or len(out[-1][1]) != 1:
        return None
    part, prev = parts[0], out[-1][1][0]
    if (part.plan.continuation or part.kind in _FILL.exempt or prev.relaid or prev.plan.continuation
            or prev.kind in _FILL.exempt or prev.kind in audit.FIXED_FORMS):
        return None
    area = _area(part.plan.title, title_size)
    blocked = [k for k in layout.family_alternatives(part.kind, part.plan)[:2]
               if k == prev.kind and _single(k, part.plan, area)
               and _dry_used(_Part(k, part.plan, numbered=part.numbered), area) >= _FILL.min_slide]
    if not blocked:
        return None
    k = blocked[0]
    before = out[-2][1][-1].kind if len(out) > 1 else None
    prev_area = _area(prev.plan.title, title_size)
    for x in layout.family_alternatives(prev.kind, prev.plan):
        if x in (before, k) or not _single(x, prev.plan, prev_area):
            continue
        candidate = _Part(x, prev.plan, numbered=prev.numbered, relaid=True)
        if _dry_used(candidate, prev_area) >= _FILL.min_slide:
            log.debug("audit: look-back «%s» %s→%s, «%s» %s→%s",
                      prev.plan.title, prev.kind, x, part.plan.title, part.kind, k)
            return candidate, _Part(k, part.plan, numbered=part.numbered, relaid=True)
    return None


# -------------------------------------------------- кількість слайдів (TASK-20261213)
# Спроби компактності розділу під названу кількість (крок 4.3): у такому порядку береться ПЕРША,
# що зменшує його слайди, — більший кегль, поки він не коштує слайда (SC-P-6).
_ATTEMPTS: tuple[str, ...] = ("normal", "compact", "dense", "both", "degrade")
_FORCED: dict[str, tuple[bool, bool]] = {
    "compact": (True, False), "dense": (False, True), "both": (True, True)}
_ITEM_KINDS: tuple[SlideKind, ...] = ("bullets", "bullets_r", "steps_v")
# Злиття розділів (A-6) — лише тези й кроки: таблиця, вікторина, цитата чи число мають свою форму.
_UNMERGED: frozenset[str] = frozenset({"quote", "stats", "stat_callout", "table", "table_chart", "quiz"})
_QUIZ_NOTES_HEAD = "Питання для самоперевірки (без окремого слайда):"


@dataclass(frozen=True, slots=True)
class SectionFit:
    """Розділ змісту в підгонці: слайдів, знаків і скільки знаків уміщує один слайд цього розділу
    на найщільнішій розкладці (18 pt, проміжок `inner_gap`) — від цього рахує бюджет скорочення."""

    title: str
    parts: int
    chars: int
    one_slide_chars: int
    table_rows: int = 0          # таблиця: рядків на одному слайді на щільному кеглі; інакше 0


@dataclass(frozen=True, slots=True)
class FitReport:
    """Підсумок підгонки до названої кількості — без малювання (для скорочення текстом, крок 5a)."""

    total: int
    target: SlideTarget
    sections: tuple[SectionFit, ...]
    extra_sections: int
    quiz_parts: int
    written_sections: int = 0    # розділів змісту, як їх написала модель, — до злиття
    stats: dict[str, int] = field(default_factory=dict)

    @property
    def over(self) -> int:
        return self.stats.get("over", 0)

    @property
    def over_quiz(self) -> int:
        return self.stats.get("over_quiz", 0)

    @property
    def counted(self) -> int:
        """Те, що рахується як N (`count.MODE`): усі слайди файлу чи лише слайди змісту."""
        if policy.MODE == "total":
            return self.total
        return sum(s.parts for s in self.sections) + self.quiz_parts


@dataclass(slots=True)
class _Fitted:
    title_size: int
    laid: list[tuple[SlidePlan, list[_Part]]]
    contents: bool
    closing: bool
    source_lines: list[str]
    quiz_notes: str
    stats: dict[str, int]
    report: FitReport


def fit_report(outline: Outline, sources: Mapping[int, SourceRef], target: SlideTarget) -> FitReport:
    """Скільки слайдів вийде під ціль і чому — тим самим кодом, що й колода, без запису pptx."""
    from app.export.render import cited_sources

    return _fit_to_target(_plan(outline), cited_sources(outline, sources), target).report


def _attempt_parts(kind: SlideKind, plan: SlidePlan, previous: SlideKind | None, title_size: int,
                   attempt: str) -> list[_Part]:
    """Розділ на слайди однією спробою (`_ATTEMPTS`; «splitN» — рівно N частин, крок 4.7) без
    бюджету щільного кроку й без перевірки заповнення ARB-7: з названою кількістю діє лише підлога
    18 pt і проміжки з набору (A-4)."""
    if kind == "quiz":
        return _quiz_parts(plan, title_size, compact=attempt != "normal")
    if kind in ("table", "table_chart"):
        return _table_parts(plan, kind, title_size, previous=previous,
                            force_dense=attempt in ("dense", "both", "degrade"))
    area = _area(plan.title, title_size)
    kind = layout.degrade(kind, previous=previous, fits=lambda k: _fits(k, plan, area))
    numbered = plan.ordered or layout.candidates(plan)[0] in ("steps_h", "steps_v")
    if attempt.startswith("split"):
        return _split_parts(kind, plan, title_size, numbered, int(attempt.removeprefix("split")))
    if attempt == "degrade":
        return _degraded_parts(kind, plan, previous, title_size, numbered)
    if kind in _ITEM_KINDS:
        force = _FORCED.get(attempt, (False, False))
        return _item_parts(kind, plan, title_size, numbered=numbered, force=force)
    return [_Part(kind, plan, numbered=numbered)]


def _degraded_parts(kind: SlideKind, plan: SlidePlan, previous: SlideKind | None, title_size: int,
                    numbered: bool) -> list[_Part]:
    """Інший придатний за змістом макет (`layout.candidates`), що дає найменше слайдів на
    найщільнішій розкладці; нічия — перший за порядком кандидатів."""
    area = _area(plan.title, title_size)
    best = (_item_parts(kind, plan, title_size, numbered=numbered, force=(True, True))
            if kind in _ITEM_KINDS else [_Part(kind, plan, numbered=numbered)])
    for alternative in layout.candidates(plan):
        if alternative in ("bullets", "bullets_r"):
            alternative = layout.bullets_after(previous)
        if alternative == kind or (alternative == previous and alternative not in ("bullets", "bullets_r")):
            continue
        if alternative in _ITEM_KINDS:
            parts = _item_parts(alternative, plan, title_size, numbered=numbered, force=(True, True))
        elif _single(alternative, plan, area):
            parts = [_Part(alternative, plan, numbered=numbered)]
        else:
            continue
        if len(parts) < len(best):
            best = parts
    return best


def _split_parts(kind: SlideKind, plan: SlidePlan, title_size: int, numbered: bool,
                 count_: int) -> list[_Part]:
    """Розділ тез рівно на `count_` частин — цілими одиницями (`_split_units`), найрівніше за вагою
    (крок 4.7: до нижньої межі кількості). Не вийшло — звичайна розкладка."""
    if kind not in _ITEM_KINDS:
        return [_Part(kind, plan, numbered=numbered)]
    area = _tighter(title_size, plan.title, layout.continued_title(plan.title))
    weights, capacity = _item_weights(kind, plan.items, area)
    units, _ = _split_units(plan.items, list(range(len(plan.items))), weights, capacity)
    chunks = _even_split([sum(weights[i] for i in unit) for unit in units], count_)
    if chunks is None:
        return _item_parts(kind, plan, title_size, numbered=numbered)
    plans = layout.continued(plan, kind, [[i for u in chunk for i in units[u]] for chunk in chunks])
    size = min(_part_size(kind, part, title_size) for part in plans)
    return [_Part(kind, part, size=size, numbered=numbered, split=True) for part in plans]


def _even_split(weights: Sequence[float], parts: int) -> list[list[int]] | None:
    """Суміжні групи `weights` рівно на `parts` частин з найменшою найважчою частиною."""
    n = len(weights)
    if parts < 1 or n < parts:
        return None
    best: tuple[float, list[list[int]]] | None = None
    for cuts in itertools.combinations(range(1, n), parts - 1):
        bounds = [0, *cuts, n]
        groups = [list(range(bounds[i], bounds[i + 1])) for i in range(parts)]
        heaviest = max(sum(weights[i] for i in group) for group in groups)
        if best is None or heaviest < best[0] - _EPS:
            best = (heaviest, groups)
    return best[1] if best else None


def _mergeable(plan: SlidePlan) -> bool:
    return plan.table is None and plan.quiz is None and layout.candidates(plan)[0] not in _UNMERGED


def _merged(first: SlidePlan, second: SlidePlan) -> SlidePlan:
    """Два розділи на одному слайді (A-6): назва — першого; назва другого — жирний підзаголовок без
    [n] (маркери переходять у маркери заголовка: колонтитул і нотатки бережуть джерело); нумерація
    — лише якщо нумеровані обидва, і тоді після підзаголовка починається знову."""
    head = f"**{plain(strip_markers(second.title))}**"
    return replace(first, items=[*first.items, head, *second.items], ordered=first.ordered and second.ordered,
                   title_markers=list(dict.fromkeys([*first.title_markers, *second.title_markers])))


def _one_slide_chars(plan: SlidePlan, title_size: int) -> tuple[int, int]:
    """(знаків на одному слайді, рядків таблиці на одному слайді) на найщільнішій розкладці."""
    chars = _chars(plan)
    if plan.table is not None:
        rows = plan.table[1]
        parts = _table_parts(plan, "table", title_size, force_dense=True)
        per_slide = max((len(p.plan.table[1]) for p in parts if p.plan.table is not None), default=len(rows))
        return (chars * per_slide // max(1, len(rows)), per_slide)
    if not plan.items:
        return chars, 0
    area = _tighter(title_size, plan.title, layout.continued_title(plan.title))
    weights, capacity = _item_weights("bullets", plan.items, area, _TYPE.body_dense, _GEO.inner_gap)
    total = sum(weights)
    # Місткість, а не довжина: розділ, що вміщується, теж показує, скільки ввійшло б (злиття, R3-5).
    return (int(chars * capacity / total) if total > _EPS else chars), 0


def _quiz_notes(quiz: SlidePlan | None, sources: Mapping[int, SourceRef], shown: Sequence[int] = ()) -> str:
    """Вікторина без слоту — у нотатках останнього слайда змісту (A-5): питання, відповіді й повні
    назви джерел, на які посилаються питання, крім тих, що вже є в «Джерелах слайда» (`shown`):
    слайда джерел за малої кількості немає, і [n] з вікторини інакше не розв'язався б (SC-C-2)."""
    if quiz is None or not quiz.quiz:
        return ""
    lines = [_QUIZ_NOTES_HEAD]
    for number, (question, answer) in enumerate(quiz.quiz, start=1):
        lines.append(f"{number}. {plain(question)}")
        if answer:
            lines.append(f"Відповідь: {plain(answer)}")
    own = [n for n in _slide_sources(quiz, sources) if n not in shown]
    if own:
        lines += ["", "Джерела питань:", *(f"[{n}] {sources[n].full()}" for n in own)]
    return "\n".join(lines)


def _joined_quiz(quizzes: Sequence[SlidePlan]) -> SlidePlan | None:
    if not quizzes:
        return None
    if len(quizzes) == 1:
        return quizzes[0]
    first = quizzes[0]
    return replace(first, quiz=[pair for q in quizzes for pair in (q.quiz or [])],
                   title_markers=list(dict.fromkeys(n for q in quizzes for n in q.title_markers)))


def _fit_to_target(sections: list[SlidePlan], cited: Sequence[SourceRef], target: SlideTarget) -> _Fitted:
    """Колода під названу кількість слайдів (крок 4): службові слайди за `count.plan_for`; звичайна
    розкладка; якщо слайдів більше за верхню межу — спроби компактності розділів, найважчий
    першим, і вікторини; далі злиття зайвих розділів (A-6); вікторина без слоту — у нотатки
    (A-5); менше за нижню межу — службові слайди й поділ найважчого розділу. Текст не губиться
    ніколи: що не вмістилося, перевищує ціль із причиною в `stats`. Детерміновано."""
    mode = policy.MODE
    plan = policy.plan_for(target)
    floor = _TYPE.title[-1]
    content = [s for s in sections if s.quiz is None]
    quiz = _joined_quiz([s for s in sections if s.quiz is not None])
    quiz_slot = quiz is not None and plan.quiz
    source_lines = [f"**[{s.ordinal}]** {s.full()}" for s in cited]
    services = {"contents": plan.contents, "closing": plan.closing,
                "sources": plan.sources and bool(source_lines)}
    attempts: dict[int, str] = {}

    def on_slides() -> list[SlidePlan]:
        return content + ([quiz] if quiz_slot and quiz is not None else [])

    def counted(laid: list[tuple[SlidePlan, list[_Part]]], size: int) -> int:
        parts = sum(len(p) for _, p in laid)
        if mode != "total":
            return parts
        sources_n = len(_source_parts(source_lines, size)) if services["sources"] else 0
        return 1 + int(services["contents"]) + parts + int(services["closing"]) + sources_n

    laid = _lay_out(on_slides(), floor, attempts)
    # 3. Компактність розділів змісту: проходи, у кожному — найважчий першим, наступна спроба,
    # що зменшує його слайди; доки слайдів більше за верхню межу й щось зменшується.
    changed = True
    while counted(laid, floor) > target.hi and changed:
        changed = False
        order = sorted(range(len(content)), key=lambda i: (-len(laid[i][1]), -_chars(content[i]), i))
        for index in order:
            if counted(laid, floor) <= target.hi:
                break
            current = attempts.get(index, "normal")
            for attempt in _ATTEMPTS[_ATTEMPTS.index(current) + 1:]:
                trial = {**attempts, index: attempt}
                trial_laid = _lay_out(on_slides(), floor, trial)
                if len(trial_laid[index][1]) < len(laid[index][1]):
                    attempts, laid, changed = trial, trial_laid, True
                    break
    quiz_at = len(content)
    if quiz_slot and counted(laid, floor) > target.hi and len(laid[quiz_at][1]) > 1:
        trial = {**attempts, quiz_at: "compact"}
        trial_laid = _lay_out(on_slides(), floor, trial)
        if len(trial_laid[quiz_at][1]) < len(laid[quiz_at][1]):
            attempts, laid = trial, trial_laid
    # 4. Злиття сусідніх розділів, коли модель написала їх більше, ніж просили (A-6).
    while counted(laid, floor) > target.hi and len(content) > plan.sections:
        merged_at = _merge_once(content, attempts, floor)
        if merged_at is None:
            break
        content, attempts = merged_at
        quiz_at = len(content)
        laid = _lay_out(on_slides(), floor, attempts)
    # 7. Менше за нижню межу: службові слайди, яких не було, — лише якщо з ними колода не виходить за
    # верхню межу (джерел може бути два слайди, SC-C-4), — далі поділ найважчого розділу.
    if counted(laid, floor) < target.lo:
        for name in ("sources", "contents", "closing"):
            now = counted(laid, floor)
            if now >= target.lo or mode != "total":
                break
            if services[name] or (name == "sources" and not source_lines):
                continue
            adds = len(_source_parts(source_lines, floor)) if name == "sources" else 1
            if now + adds <= target.hi:
                services[name] = True
        while counted(laid, floor) < target.lo:
            grown = _split_once(content, laid, attempts, floor)
            if grown is None:
                break
            attempts, laid = grown, _lay_out(on_slides(), floor, grown)
    # Кегль заголовків — як без кількості, але не ціною слайда під ціль.
    title_size, final = _titled_layout(on_slides(), attempts)
    if counted(final, title_size) != counted(laid, floor):
        title_size, final = floor, laid
    total = counted(final, title_size)
    written = sum(1 for s in sections if s.quiz is None)
    sections_fit = []
    for section, parts in final[:len(content)]:
        one_slide, rows = _one_slide_chars(section, title_size)
        sections_fit.append(SectionFit(section.title, len(parts), _chars(section), one_slide, rows))
    quiz_parts = len(final[quiz_at][1]) if quiz_slot else 0
    over_n = total > target.hi
    source_n = len(_source_parts(source_lines, title_size)) if services["sources"] else 0
    extra = max(0, len(content) - plan.sections) if over_n else 0
    stats = {
        "total": (1 + int(services["contents"]) + sum(len(p) for _, p in final) + int(services["closing"])
                  + source_n),
        "target_lo": target.lo,
        "target_hi": target.hi,
        "asked": target.asked,
        "over": sum(1 for f in sections_fit if f.parts > 1) if over_n else 0,
        "over_quiz": max(0, quiz_parts - 1) if over_n else 0,
        "over_sources": max(0, source_n - 1) if over_n and mode == "total" else 0,
        "extra": extra,
        "quiz_notes": int(quiz is not None and not quiz_slot),
        # Слоту немає й модель вікторини не написала: картка каже про це, а не мовчить (R4-5).
        "quiz_omitted": int(quiz is None and not plan.quiz),
        "short": int(total < target.lo),
    }
    stats = {k: v for k, v in stats.items() if v}
    report = FitReport(total=total, target=target, sections=tuple(sections_fit), extra_sections=extra,
                       quiz_parts=quiz_parts, written_sections=written, stats=stats)
    last = final[-1][1][-1].plan if final and final[-1][1] else None
    shown = _slide_sources(last, {s.ordinal: s for s in cited}) if last is not None else []
    notes = _quiz_notes(quiz if not quiz_slot else None, {s.ordinal: s for s in cited}, shown)
    return _Fitted(title_size, final, services["contents"], services["closing"],
                   source_lines if services["sources"] else [], notes, stats, report)


def _merge_once(content: list[SlidePlan], attempts: dict[int, str], title_size: int,
                ) -> tuple[list[SlidePlan], dict[int, str]] | None:
    """Одне злиття (A-6): пара сусідніх розділів тез із найменшою сумарною вагою (нічия — раніша),
    якщо злитий розділ уміщується на один слайд на найщільнішій розкладці й має не більше
    `MAX_ITEMS` абзаців. Спроба злитого — перша з `_ATTEMPTS`, що дає один слайд."""
    def weight(plan: SlidePlan) -> float:
        return sum(_item_weights("bullets", plan.items, _area(plan.title, title_size))[0])

    pairs = sorted((weight(content[i]) + weight(content[i + 1]), i) for i in range(len(content) - 1)
                   if _mergeable(content[i]) and _mergeable(content[i + 1]))
    for _, index in pairs:
        merged = _merged(content[index], content[index + 1])
        if len(merged.items) > MAX_ITEMS:
            continue
        numbered = merged.ordered or layout.candidates(merged)[0] in ("steps_h", "steps_v")
        if len(_item_parts("bullets", merged, title_size, numbered=numbered, force=(True, True))) != 1:
            continue
        joined = [*content[:index], merged, *content[index + 2:]]
        moved = {(i if i < index else i - 1): a for i, a in attempts.items() if i not in (index, index + 1)}
        for attempt in _ATTEMPTS[:4]:
            trial = {**moved, index: attempt} if attempt != "normal" else dict(moved)
            if len(_lay_out(joined, title_size, trial)[index][1]) == 1:
                log.debug("count: merged «%s» + «%s» (%s)", content[index].title, content[index + 1].title,
                          attempt)
                return joined, trial
    return None


def _split_once(content: list[SlidePlan], laid: list[tuple[SlidePlan, list[_Part]]], attempts: dict[int, str],
                title_size: int) -> dict[int, str] | None:
    """До нижньої межі (крок 4.7): найважчий розділ тез — на одну частину більше, якщо кожна
    частина заповнена не менше `Fill.min_slide`; інакше None (`short`)."""
    order = sorted(range(len(content)), key=lambda i: (-_chars(content[i]), i))
    for index in order:
        parts = laid[index][1]
        if parts[0].kind not in _ITEM_KINDS or len(content[index].items) <= len(parts):
            continue
        trial = {**attempts, index: f"split{len(parts) + 1}"}
        grown = _lay_out(content + [s for s, _ in laid[len(content):]], title_size, trial)
        new = grown[index][1]
        if len(new) == len(parts) + 1 and all(
                _geometry(p, _area(p.plan.title, title_size)) is not None
                and _dry_used(p, _area(p.plan.title, title_size)) >= _FILL.min_slide for p in new):
            return trial
    return None


# Розділи, яким рисунок може стати поруч: прості тези на одному слайді. Кроки, картки,
# таблиці й вікторини мають власну форму (R3-1) і рисунка не отримують.
_FIGURE_FROM: tuple[SlideKind, ...] = (*layout.PLAIN_KINDS, "bullets_r")


def _with_figures(laid: list[tuple[SlidePlan, list[_Part]]], sources: Mapping[int, SourceRef],
                  title_size: int) -> list[tuple[SlidePlan, list[_Part]]]:
    """Рисунки з процитованих сторінок (A-8): у порядку колоди розділ простих тез на одному
    слайді стає `figure_text`, поки рисунків менше за `FIGURES_PER_DECK`. Слайдів не додає,
    продовження й два такі слайди поспіль — ні; той самий рисунок — раз на колоду."""
    from app.export import figures

    if not figures.available():
        return laid
    eligible = [index for index, (_, parts) in enumerate(laid)
                if len(parts) == 1 and parts[0].kind in _FIGURE_FROM and not parts[0].plan.continuation]
    refs = {index: [sources[n] for n in _slide_sources(laid[index][1][0].plan, sources)]
            for index in eligible}
    figures.prepare([refs[index] for index in eligible if refs[index]])
    out = list(laid)
    used: set[str] = set()
    for index in eligible:
        if len(used) >= theme.FIGURES_PER_DECK:
            break
        if index and out[index - 1][1][-1].kind == "figure_text":
            continue
        part = out[index][1][0]
        figure = figures.find(refs[index], used=used)
        area = _area(part.plan.title, title_size)
        if figure is None or _measure_figure_text(part.plan, area, figure) is None:
            continue
        used.add(figure.key)
        out[index] = (out[index][0], [replace(part, kind="figure_text", figure=figure, size=None,
                                              statement=False)])
    return out


def _single(kind: SlideKind, plan: SlidePlan, area: Box) -> bool:
    """Чи вміщується розділ цим макетом на одному слайді."""
    if kind in ("bullets", "bullets_r"):
        return _measure_bullets(plan, area) is not None
    if kind == "steps_v":
        return _measure_steps_v(plan, area) is not None
    return _fits(kind, plan, area)


def _dry_used(part: _Part, area: Box) -> float:
    """Заповнення слайда до малювання — з тієї самої геометрії, якою він малюватиметься."""
    geom = _geometry(part, area)
    return 0 if geom is None else audit.share_of(_content_box(geom, area), area)


def _geometry(part: _Part, area: Box, *, force: bool = False) -> Any | None:
    kind, plan = part.kind, part.plan
    gaps = (part.gap,) if part.gap is not None else (_GEO.inner_gap,) if part.compact else None
    if kind in ("bullets", "bullets_r"):
        return _measure_bullets(plan, area, sizes=(part.size,) if part.size else None, force=force, gaps=gaps,
                                statement=part.statement)
    if kind == "steps_v":
        return _measure_steps_v(plan, area, force=force, scale=(part.size,) if part.size else None, gaps=gaps)
    if kind in ("table", "table_chart"):
        return _table_geom(part, area)
    if kind == "quiz":
        return _quiz_geom(part.plan, area, gap=_quiz_gap(part))
    if kind == "figure_text":
        return _measure_figure_text(plan, area, part.figure, force=force)
    measure = _MEASURE.get(kind)
    return None if measure is None else measure(plan, area, force=force)


def _fit_parts(kind: SlideKind, plan: SlidePlan, previous: SlideKind | None, title_size: int,
               dense: _Dense | None = None) -> list[_Part]:
    if kind == "quiz":
        return _quiz_parts(plan, title_size)
    if kind in ("table", "table_chart"):
        return _table_parts(plan, kind, title_size, previous=previous, dense=dense)
    area = _area(plan.title, title_size)
    kind = layout.degrade(kind, previous=previous, fits=lambda k: _fits(k, plan, area))
    numbered = plan.ordered or layout.candidates(plan)[0] in ("steps_h", "steps_v")
    if kind in ("bullets", "bullets_r", "steps_v"):
        return _item_parts(kind, plan, title_size, numbered=numbered, dense=dense)
    return [_Part(kind, plan, numbered=numbered)]


def _item_weights(kind: SlideKind, items: Sequence[str], area: Box, floor: int = _TYPE.body[-1],
                  gap: float = _GEO.gap_s) -> tuple[list[float], float]:
    """Вага кожного пункту на кеглі `floor` з проміжком `gap` після нього й місткість слайда
    в тих самих одиницях."""
    if kind == "steps_v":
        width = area.width - _steps_v_offset()
        heights = [max(_GEO.step_circle_v, _block([_Line(_item_text(i))], floor, width)) for i in items]
        return [h + gap for h in heights], area.height + gap
    body_w = _bullets_body_w(area)
    after = gap * 72
    probe = SlidePlan(title="", items=list(items))
    weights = [_para_h(line, floor, body_w, after) for line in _bullet_lines(probe)]
    return weights, area.height - 2 * _GEO.inset_y + after / 72


def _para_h(line: _Line, size: int, width: float, space_after: float) -> float:
    """Висота одного абзацу разом з його spcAft — вага пункту при поділі на слайди."""
    text, level, bold = line.measure()
    return fit.paragraph_height_in(text, level_size(size, level), width, level=level, bold=bold,
                                   space_after_pt=space_after)


def _chunks(weights: Sequence[float], first: float, rest: float, max_items: int,
            lead: Sequence[float] | None = None, counts: Sequence[int] | None = None) -> list[list[int]]:
    """Пункти на слайди. Усе вміщується на першому слайді під власним заголовком розділу —
    один слайд; інакше рівні частини: перша — під власним заголовком (`first`), наступні — під
    «(продовження)» (`rest`, AQ-1). `lead` — вага повтореної голови запису на продовженні,
    `counts` — абзаци кожного пункту в `max_items` (`fit.balanced_chunks`)."""
    total = sum(counts) if counts is not None else len(weights)
    if weights and total <= max_items and sum(weights) <= first + _EPS:
        return [list(range(len(weights)))]
    return fit.balanced_chunks(weights, rest, max_items, first=first, lead=lead, counts=counts)


# Спроби компактності розділу, що ділиться на слайди (R3-11): (проміжок `inner_gap`, щільний кегль).
# Береться перша, що дає менше частин; жодна — звичайна розкладка.
_COMPACT_TRIES: tuple[tuple[bool, bool], ...] = ((True, False), (False, True), (True, True))


def _item_parts(kind: SlideKind, plan: SlidePlan, title_size: int, *, numbered: bool,
                dense: _Dense | None = None, groups: Sequence[int] | None = None,
                force: tuple[bool, bool] | None = None) -> list[_Part]:
    """Розділ тез чи кроків на слайди. `groups` — номер запису таблиці кожного пункту: запис
    не ділиться між слайдами, а запис, вищий за слайд, на продовженні починається з повтору
    своєї голови (AL-C-8).

    Компактність (R3-11): розділ, що ділиться на слайди, пробує проміжок `inner_gap`, потім
    щільний кегль `body_dense` (R3-10, у межах бюджету колоди `dense`), потім обидва — лише
    якщо так виходить менше частин. Один кегль і один проміжок на весь розділ (`_section_gap`,
    AL-C-12). Розділ на одному слайді з 1–2 тезами, нижчими за коло поруч, — «твердження»
    (`_statement`).

    `force` — (проміжок `inner_gap`, щільний кегль) без вибору й без бюджету: спроба під названу
    кількість слайдів (A-4)."""
    own = _area(plan.title, title_size)
    area = _tighter(title_size, plan.title, layout.continued_title(plan.title))
    items = list(plan.items)
    group = list(groups) if groups is not None else list(range(len(items)))
    weights, capacity = _item_weights(kind, items, area)
    if kind != "steps_v" and any(w > capacity + _EPS for w in weights):
        # Пункт, задовгий навіть сам на слайді, — на речення (продовженнями).
        split: list[str] = []
        split_group: list[int] = []
        for item, number, weight in zip(items, group, weights, strict=True):
            prefix = SUB if item.startswith(SUB) else ""
            pieces = _sentences(item.removeprefix(SUB), force=True) if weight > capacity + _EPS else [item]
            split.extend(f"{prefix}{p}" if prefix and not p.startswith(SUB) else p for p in pieces)
            split_group.extend([number] * len(pieces))
        items, group = split, split_group
    heads = _record_heads(items, group) if groups is not None else None

    def build(compact: bool, tight_dense: bool) -> list[_Part]:
        size = _TYPE.body_dense if tight_dense else _TYPE.body[-1]
        gap = _GEO.inner_gap if compact else _GEO.gap_s
        chunks = _group_chunks(kind, items, group, own, area, size, gap=gap, heads=heads)
        its, chunks = _with_heads(items, group, chunks, heads) if heads is not None else (items, chunks)
        plans = layout.continued(replace(plan, items=its), kind, chunks)
        gaps = (_GEO.inner_gap,) if compact else None
        if not tight_dense:
            size = min(_part_size(kind, part, title_size, gaps) for part in plans)
        between = (_section_gap(kind, plans, size, title_size)
                   if len(plans) > 1 and not compact else None)
        return [_Part(kind, part, size=size, numbered=numbered, dense=tight_dense, compact=compact,
                      gap=between)
                for part in plans]

    out = build(*force) if force is not None else build(False, False)
    if len(out) > 1 and force is None:
        for compact, tight_dense in _COMPACT_TRIES:
            if tight_dense and dense is None:
                continue
            candidate = build(compact, tight_dense)
            if _take(plan, out, candidate, title_size, dense if tight_dense else None):
                return candidate
    return [_statement(out[0], title_size)] if len(out) == 1 else out


def _band_dist(value: float) -> float:
    """Відстань частки заповнення до смуги `Fill.band`; усередині смуги — 0."""
    low, high = _FILL.band
    return max(0, low - value, value - high)


def _section_fill(parts: Sequence[_Part], title_size: int) -> float:
    """Медіана заповнення частин розділу до малювання — тими самими вимірами, що й слайди."""
    return statistics.median(_dry_used(part, _area(part.plan.title, title_size)) for part in parts)


def _take(plan: SlidePlan, normal: Sequence[_Part], candidate: Sequence[_Part], title_size: int,
          dense: _Dense | None) -> bool:
    """Чи брати спробу компактності замість звичайної розкладки (R3-11, ARB-7): вона дає
    менше частин і медіана заповнення розділу не далі від смуги `Fill.band`, ніж у звичайній.
    Бюджет щільного кроку (`dense`) — лише для спроби, яку беруть."""
    if len(candidate) >= len(normal):
        return False
    attempt = "+".join(name for name, on in (("compact", candidate[0].compact), ("dense", candidate[0].dense))
                       if on)
    before = _band_dist(_section_fill(normal, title_size))
    after = _band_dist(_section_fill(candidate, title_size))
    if after > before + _EPS:
        log.debug("compact: «%s» %s rejected (fill): %d → %d parts, band distance %.3f → %.3f",
                  plan.title, attempt, len(normal), len(candidate), before, after)
        return False
    if dense is not None and not dense.take(_chars(plan)):
        log.debug("compact: «%s» %s rejected (budget)", plan.title, attempt)
        return False
    log.debug("compact: «%s» %s taken: %d → %d parts, band distance %.3f → %.3f",
              plan.title, attempt, len(normal), len(candidate), before, after)
    return True


def _group_chunks(kind: SlideKind, items: Sequence[str], group: Sequence[int], own: Box, area: Box,
                  size: int, *, gap: float = _GEO.gap_s,
                  heads: Sequence[str] | None = None) -> list[list[int]]:
    """Пункти на слайди на кеглі `size` з проміжком `gap` — цілими одиницями (`_split_units`).
    Частина, що починається посеред запису, несе ще й вагу повтореної голови (`heads`, AL-C-8),
    а сама голова рахується абзацом у `MAX_ITEMS` (AL-C-13)."""
    weights, capacity = _item_weights(kind, items, area, size, gap)
    units, counts = _split_units(items, group, weights, capacity)
    unit_weights = [sum(weights[i] for i in unit) for unit in units]
    lead = None
    if heads is not None:
        starts = {i for i, number in enumerate(group) if i == 0 or group[i - 1] != number}
        lead = [0 if unit[0] in starts or not heads[unit[0]]
                else _item_weights(kind, [heads[unit[0]]], area, size, gap)[0][0] for unit in units]
    first = _item_weights(kind, items, own, size, gap)[1]
    chunks = _chunks(unit_weights, first, capacity, MAX_ITEMS, lead, counts)
    return [[i for u in chunk for i in units[u]] for chunk in chunks]


def _split_units(items: Sequence[str], group: Sequence[int], weights: Sequence[float],
                 capacity: float) -> tuple[list[list[int]], list[int]]:
    """Одиниці поділу розділу на слайди (між ними — і лише між ними — можна різати) і скільки
    абзаців кожна рахується в `MAX_ITEMS`.

    Пункти однієї групи (запис таблиці) — одна одиниця. Група, вища за слайд, ціла не вміститься
    ніде: вона ділиться між пунктами, але перший пункт (голова запису) лишається з наступним, а
    не внизу слайда сам. Підзаголовок чи вступ «…:» (`layout.keeps_with_next`) не закінчує
    частину: він — одна одиниця зі своїм першим пунктом, якщо разом вони вміщуються (MQ-D7).
    Цілий запис рахується одним пунктом, як і раніше; решта — своїми абзацами."""
    spans: list[list[int]] = []
    for index, number in enumerate(group):
        if spans and group[spans[-1][0]] == number:
            spans[-1].append(index)
        else:
            spans.append([index])
    units: list[list[int]] = []
    counts: list[int] = []
    joinable: list[bool] = []                # не цілий запис: до неї можна приєднати наступну
    for span in spans:
        if len(span) == 1 or sum(weights[i] for i in span) <= capacity + _EPS:
            units.append(span)
            counts.append(1)
            joinable.append(len(span) == 1)
            continue
        head = span[:2] if weights[span[0]] + weights[span[1]] <= capacity + _EPS else span[:1]
        for unit in [head] + [[i] for i in span[len(head):]]:
            units.append(unit)
            counts.append(len(unit))
            joinable.append(True)
    out: list[list[int]] = []
    out_counts: list[int] = []
    out_joinable: list[bool] = []
    for unit, count, open_ in zip(units, counts, joinable, strict=True):
        if (out and out_joinable[-1] and layout.keeps_with_next(items[out[-1][-1]])
                and sum(weights[i] for i in out[-1] + unit) <= capacity + _EPS):
            out[-1] = out[-1] + unit
            out_counts[-1] += count
            out_joinable[-1] = open_
            continue
        out.append(unit)
        out_counts.append(count)
        out_joinable.append(open_)
    return out, out_counts


def _section_gap(kind: SlideKind, plans: Sequence[SlidePlan], size: int, title_size: int) -> float:
    """Один проміжок між пунктами на всі частини розділу (R3-11, AL-C-12). З проміжків, з якими
    на кеглі розділу вміщується кожна частина, — той, за якого найменше частин нижче
    `Fill.min_slide` (спільний проміжок не робить частину розрідженою, якщо інший її рятує, GR-2),
    а серед них — найближчий до цільового заповнення в сумі по частинах (критерій `_closest`);
    за рівності — більший."""
    best, best_light, best_cost = _gaps()[-1], len(plans) + 1, float("inf")
    for gap in _gaps():
        light, cost = 0, float(0)
        for plan in plans:
            area = _area(plan.title, title_size)
            geom = _geometry(_Part(kind, plan, size=size, gap=gap), area)
            if geom is None:
                break
            light += audit.share_of(_content_box(geom, area), area) < _FILL.min_slide
            cost += abs(audit.share(geom.ink.width, geom.ink.height, area) - _FILL.target_median)
        else:
            if light < best_light or (light == best_light and cost < best_cost - _EPS):
                best, best_light, best_cost = gap, light, cost
    return best


def _record_heads(items: Sequence[str], group: Sequence[int]) -> list[str]:
    """Для кожного пункту запису — голова, що повторюється на продовженні: «**… (продовження)**»
    без маркерів [n] (вони вже на першому слайді запису). Запис без голови — порожній рядок."""
    first: dict[int, str] = {}
    for item, number in zip(items, group, strict=True):
        first.setdefault(number, item)
    out = []
    for number in group:
        head = first[number]
        text = strip_markers(head.replace("**", "")).strip()
        out.append("" if head.startswith(SUB) or not text else f"**{layout.continued_title(text)}**")
    return out


def _with_heads(items: Sequence[str], group: Sequence[int], chunks: Sequence[Sequence[int]],
                heads: Sequence[str]) -> tuple[list[str], list[list[int]]]:
    """Частина, що починається полем запису без його голови, отримує першою повтор голови (AL-C-8)."""
    out: list[str] = []
    new: list[list[int]] = []
    for number, chunk in enumerate(chunks):
        indices: list[int] = []
        start = chunk[0] if chunk else 0
        if number and chunk and heads[start] and (start == 0 or group[start - 1] == group[start]):
            indices.append(len(out))
            out.append(heads[start])
        for i in chunk:
            indices.append(len(out))
            out.append(items[i])
        new.append(indices)
    return out, new


def _statement(part: _Part, title_size: int) -> _Part:
    """«Твердження» (R3-11, ARB-8, MQ-D6): розділ на одному слайді з 1–2 тезами, чий блок тексту
    на кеглі тексту нижчий за коло поруч (`Geometry.panel_circle`), — найбільшим кеглем висновків
    (`TypeScale.takeaway`), яким вміщується, без маркерів. Макет і сусідство ті самі; підпункти,
    підзаголовки, нумерація й продовження лишаються звичайними тезами, як і тези, що не
    вміщуються жодним кеглем висновків."""
    plan = part.plan
    if (part.kind not in ("bullets", "bullets_r") or part.numbered or plan.continuation
            or not 1 <= len(plan.items) <= 2
            or any(item.startswith(SUB) or layout.is_subheading(item) for item in plan.items)):
        return part
    area = _area(plan.title, title_size)
    geom = _geometry(part, area)
    if geom is None or geom.text_h >= _GEO.panel_circle:
        return part
    candidate = replace(part, size=None, statement=True)
    return candidate if _geometry(candidate, area) is not None else part


def _part_size(kind: SlideKind, plan: SlidePlan, title_size: int, gaps: Sequence[float] | None = None) -> int:
    area = _area(plan.title, title_size)
    geom = (_measure_steps_v(plan, area, gaps=gaps) if kind == "steps_v"
            else _measure_bullets(plan, area, gaps=gaps))
    return geom.size if geom else _TYPE.body[-1]


# ------------------------------------------------------------------ таблиця
def _cell_text(row: Sequence[str], column: int) -> str:
    return row[column] if column < len(row) else ""


def _table_floors(header: list[str], rows: list[list[str]], size: int) -> list[float]:
    """Найменша ширина кожного стовпця: найдовше неподільне слово шапки (жирним) і тіла
    (з маркером [n] через нерозривний пробіл) уміщується в рядок комірки."""
    floors = []
    for column in range(max(1, len(header))):
        widest: float = 0
        for index, row in enumerate([header, *rows]):
            text, _, bold = _Line(_cell_text(row, column), bold=index == 0).measure()
            words = _WORD_BREAK.split(text)
            widest = max(widest, *(fit.text_width_pt(word, size, bold=bold) for word in words))
        floors.append(widest / 72 / _GEO.width_factor + 2 * _GEO.cell_inset_x)
    return floors


def _table_columns(header: list[str], rows: list[list[str]], size: int, total_w: float) -> list[float]:
    """Ширини стовпців — за обсягом тексту, але не вужчі за найдовше слово стовпця:
    інакше «Джерело» ламається на «Джерел / о». Надлишок над шириною таблиці віддають
    стовпці, ширші за свій мінімум; мінімуми разом ширші за таблицю — тоді стискаються всі,
    і слово ріжеться (`_table_cut`: такий кегль не береться, а на останньому — `cut_word`)."""
    count = max(1, len(header))
    weights = [min(_GEO.column_cap, max(_GEO.column_floor,
                                        max(len(plain(_cell_text(r, c))) for r in [header, *rows])))
               for c in range(count)]
    scale = total_w / sum(weights)
    floors = _table_floors(header, rows, size)
    widths = [max(floor, weight * scale) for floor, weight in zip(floors, weights, strict=True)]
    excess, slack = sum(widths) - total_w, sum(widths) - sum(floors)
    if excess > _EPS and slack >= excess:
        return [w - (w - f) * excess / slack for w, f in zip(widths, floors, strict=True)]
    shrink = total_w / sum(widths)
    return [w * shrink for w in widths]


def _table_cut(header: list[str], rows: list[list[str]], size: int, widths: Sequence[float]) -> bool:
    """Чи якийсь стовпець вужчий за своє найдовше слово (PowerPoint розріже його посеред)."""
    floors = _table_floors(header, rows, size)
    return any(floor > width + _EPS for floor, width in zip(floors, widths, strict=True))


def _row_height(row: Sequence[str], widths: Sequence[float], size: int, *, bold: bool = False) -> float:
    return max(_block([_Line(_cell_text(row, c), bold=bold)], size, width) for c, width in enumerate(widths))


def _chart_boxes(area: Box) -> tuple[Box, Box]:
    """Таблиця ліворуч (≈ 55 %), діаграма праворуч (≈ 45 %)."""
    chart_w = area.width * _GEO.chart_share - _GEO.gap_s / 2
    table_w = area.width - chart_w - _GEO.gap_s
    return (Box(area.left, area.top, table_w, area.height),
            Box(area.left + table_w + _GEO.gap_s, area.top, chart_w, area.height))


def _row_heights(measured: Sequence[float], room: float) -> list[float]:
    """Висоти рядків: частка поля в межах `table_row_min`…`table_row_max`, але не менше тексту;
    що не вміщується — назад до виміряних."""
    want = min(_GEO.table_row_max, max(_GEO.table_row_min, room / len(measured)))
    grown = [max(h, want) for h in measured]
    extra = sum(grown) - sum(measured)
    spare = room - sum(measured)
    if extra <= spare + _EPS or extra <= 0:
        return grown
    k = max(0, spare) / extra
    return [h + (g - h) * k for h, g in zip(measured, grown, strict=True)]


@dataclass(frozen=True, slots=True)
class _Table:
    rows: tuple[float, ...]
    width: float
    height: float
    ink: Box
    cut: bool = False


def _table_geom(part: _Part, area: Box) -> _Table:
    assert part.plan.table is not None
    header, rows = part.plan.table
    size = part.size or _TYPE.table[-1]
    box = _chart_boxes(area)[0] if part.kind == "table_chart" else area
    widths = part.widths or _table_columns(header, rows, size, box.width)
    measured = [_row_height(row, widths, size, bold=i == 0) for i, row in enumerate([header, *rows])]
    heights = _row_heights(measured, box.height)
    width = sum(widths) if part.kind == "table" else area.width
    return _Table(tuple(heights), sum(widths), sum(heights), Box(0, 0, width, sum(heights)),
                  _table_cut(header, rows, size, widths))


def _table_parts(plan: SlidePlan, kind: SlideKind, title_size: int, *, previous: SlideKind | None = None,
                 dense: _Dense | None = None, force_dense: bool = False) -> list[_Part]:
    """Таблиця на один слайд на кеглі таблиці; інакше — рядки на слайди, шапка на кожному.
    Щільний крок (R3-11): кегль `body_dense`, якщо так менше слайдів чи вміщується рядок, вищий
    за слайд на нижньому кеглі таблиці, — у бюджеті колоди `dense`. Рядок, вищий за слайд і на
    ньому, — уся таблиця записами (R3-10). `force_dense` — щільний кегль, щойно так менше слайдів,
    без бюджету й без перевірки заповнення: спроба під названу кількість слайдів (A-4)."""
    assert plan.table is not None
    header, rows = plan.table
    area = _area(plan.title, title_size)
    box = _chart_boxes(area)[0] if kind == "table_chart" else area
    for size in _TYPE.table:
        widths = _table_columns(header, rows, size, box.width)
        if _table_cut(header, rows, size, widths):
            continue
        total = sum(_row_height(row, widths, size, bold=i == 0) for i, row in enumerate([header, *rows]))
        if total <= box.height + _EPS:
            return [_Part(kind, plan, size=size, widths=widths)]
    if kind == "table_chart":
        # Поруч із діаграмою не вміщується (чи ріже слово) — таблиця сама, на всю ширину.
        return _table_parts(plan, "table", title_size, previous=previous, dense=dense,
                            force_dense=force_dense)
    room = _tighter(title_size, plan.title, layout.continued_title(plan.title)).height

    def build(size: int) -> list[_Part] | None:
        split = _table_split(header, rows, size, area, room)
        if split is None:
            return None
        widths, chunks = split
        return [_Part(kind, part, size=size, widths=widths, dense=size == _TYPE.body_dense)
                for part in layout.continued(plan, kind, chunks)]

    normal = build(_TYPE.table[-1])
    tight = build(_TYPE.body_dense) if dense is not None or force_dense else None
    if force_dense and tight is not None and (normal is None or len(tight) < len(normal)):
        return tight
    if tight is not None and normal is not None and _take(plan, normal, tight, title_size, dense):
        return tight
    if normal is None:
        # Рядок вищий за слайд на нижньому кеглі таблиці: на щільному він уміщується — таблиця
        # щільна (звичайної розкладки, з якою порівнювати, немає); ні — записами (R3-10).
        if tight is not None and dense is not None and dense.take(_chars(plan)):
            log.debug("compact: «%s» dense taken: a row fits only at %d", plan.title, _TYPE.body_dense)
            return tight
        items, groups = _records(header, rows)
        return _item_parts(layout.bullets_after(previous), replace(plan, items=items, table=None),
                           title_size, numbered=False, dense=dense, groups=groups)
    return normal


def _table_split(header: list[str], rows: list[list[str]], size: int, area: Box,
                 room: float) -> tuple[list[float], list[list[int]]] | None:
    """Ширини стовпців і рядки на слайди на кеглі `size`, шапка на кожному слайді: перший — під
    власним заголовком (`area`), наступні — у полі висотою `room` (з «(продовження)»).
    None — якийсь рядок вищий за слайд навіть сам."""
    widths = _table_columns(header, rows, size, area.width)
    head = max(_GEO.table_row_min, _row_height(header, widths, size, bold=True))
    capacity = room - head
    weights = [max(_GEO.table_row_min, _row_height(row, widths, size)) for row in rows]
    if any(weight > capacity + _EPS for weight in weights):
        return None
    return widths, _chunks(weights, area.height - head, capacity, max(1, len(rows)))


def _records(header: list[str], rows: list[list[str]]) -> tuple[list[str], list[int]]:
    """Таблиця → записи: голова «**шапка 1: комірка 1**», під нею поля «шапка j: комірка j».
    Маркери [n] комірок лишаються; маркери шапки — один раз, у першій мітці свого стовпця
    (AL-C-9). Друге — номер запису кожного пункту: запис не ділиться між слайдами."""
    items: list[str] = []
    groups: list[int] = []
    shown: set[int] = set()

    def label(column: int) -> str:
        text = plain(_cell_text(header, column))
        if column in shown:
            return strip_markers(text)
        shown.add(column)
        return text

    for number, row in enumerate(rows):
        head = plain(_cell_text(row, 0))
        if head:
            name = label(0)
            items.append(f"**{name}: {head}**" if name else f"**{head}**")
            groups.append(number)
        for column in range(1, len(row)):
            cell = row[column].strip()
            if not cell:
                continue
            name = label(column)
            items.append(f"{SUB}{name}: {cell}" if name else f"{SUB}{cell}")
            groups.append(number)
    return items, groups


# ------------------------------------------------------------------ вікторина
def _quiz_circles() -> tuple[float, ...]:
    """Кола значка вікторини: щаблі `circle_ladder`, не менші за `quiz_icon` (від більшого)."""
    return tuple(c for c in _GEO.circle_ladder if c >= _GEO.quiz_icon) or (_GEO.quiz_icon,)


def _quiz_indent(circle: float = _GEO.quiz_icon) -> float:
    return circle + _GEO.card_pad


def _quiz_heights(question: str, answer: str, number: int, sizes: tuple[int, int],
                  area: Box, circle: float = _GEO.quiz_icon) -> tuple[float, float]:
    """Висоти питання й рамки відповіді. Рамка має ширші поля (`inner_gap`), ніж напис."""
    q_size, a_size = sizes
    width = area.width - _quiz_indent(circle)
    q_h = _block([_Line(f"{number}. {question}", bold=True)], q_size, width)
    if not answer:
        return q_h, 0
    pad = _GEO.inner_gap - _GEO.inset_x, _GEO.inner_gap - _GEO.inset_y
    a_h = _block([_Line(f"**Відповідь:** {answer}")], a_size, width - 2 * pad[0]) + 2 * pad[1]
    return q_h, a_h


def _quiz_head(q_h: float, circle: float) -> float:
    """Висота над рамкою відповіді: питання — або коло значка, якщо воно закінчується в
    проміжку між питанням і відповіддю. Тоді `inner_gap` відраховується від кола, і між
    рядом «питання з колом» і відповіддю немає проміжку, меншого за `inner_gap` (MQ-D4)."""
    return circle if q_h + _EPS < circle < q_h + _GEO.inner_gap else q_h


def _quiz_block(q_h: float, a_h: float, circle: float = _GEO.quiz_icon) -> float:
    """Питання з відповіддю під ним; коло зі значком ліворуч — на висоту всього блоку."""
    return max(circle, _quiz_head(q_h, circle) + _GEO.inner_gap + a_h if a_h else q_h)


def _quiz_gap(part: _Part) -> float:
    """Проміжок між питаннями: `gap_s`; компактна вікторина (R3-11) — `inner_gap`."""
    return _GEO.inner_gap if part.compact else _GEO.gap_s


def _quiz_sizes() -> list[tuple[int, int]]:
    return [(q, a) for q in _TYPE.quiz_q for a in _TYPE.quiz_a if a <= q]


@dataclass(frozen=True, slots=True)
class _Quiz:
    sizes: tuple[int, int]
    circle: float
    heights: tuple[tuple[float, float], ...]
    height: float
    ink: Box
    cut: bool = False


def _quiz_whole(plan: SlidePlan, numbers: Sequence[int], sizes: tuple[int, int], area: Box,
                circle: float) -> bool:
    """Кожне слово питань і відповідей уміщується в свій рядок (AL-C-1)."""
    assert plan.quiz is not None
    q_size, a_size = sizes
    width = area.width - _quiz_indent(circle)
    pad = _GEO.inner_gap - _GEO.inset_x
    return all(_whole_words([_Line(f"{number}. {question}", bold=True)], q_size, width)
               and (not answer or _whole_words([_Line(f"**Відповідь:** {answer}")], a_size, width - 2 * pad))
               for (question, answer), number in zip(plan.quiz, numbers, strict=True))


def _quiz_geom(plan: SlidePlan, area: Box, gap: float = _GEO.gap_s) -> _Quiz:
    """Найбільші кеглі, за яких питання слайда вміщуються, і найбільше коло значка (A-19);
    між питаннями — `gap` (`gap_s`, у компактній вікторині `inner_gap`; R3-4, R3-11). Відповідь —
    у рамці з полями `inner_gap` з усіх боків, тож довша відповідь росте рамкою, а не впирається
    в край (G0-4)."""
    assert plan.quiz is not None
    quiz = plan.quiz
    numbers = [plan.start + i for i in range(len(quiz))]

    def per_size() -> Iterable[list[_Quiz]]:
        for sizes in _quiz_sizes():
            cands = []
            for circle in _quiz_circles():
                heights = tuple(_quiz_heights(q, a, n, sizes, area, circle)
                                for (q, a), n in zip(quiz, numbers, strict=True))
                total = sum(_quiz_block(*h, circle) for h in heights) + gap * (len(heights) - 1)
                ink_w = _quiz_ink_w(plan, numbers, sizes, area, circle)
                cut = not _quiz_whole(plan, numbers, sizes, area, circle)
                cands.append(_Quiz(sizes, circle, heights, total, Box(0, 0, ink_w, total), cut))
            yield cands

    return _grow(per_size(), area, force=True)


def _quiz_ink_w(plan: SlidePlan, numbers: Sequence[int], sizes: tuple[int, int], area: Box,
                circle: float) -> float:
    """Ширина чорнила вікторини: до кінця найдовшого рядка питання чи відповіді.
    Заливка рамки відповіді (`surface`) — не чорнило (G0-1)."""
    assert plan.quiz is not None
    q_size, a_size = sizes
    indent = _quiz_indent(circle)
    width = area.width - indent
    pad = _GEO.inner_gap - _GEO.inset_x
    texts = []
    for (question, answer), number in zip(plan.quiz, numbers, strict=True):
        texts.append(_ink_w([_Line(f"{number}. {question}", bold=True)], q_size, width))
        if answer:
            texts.append(pad + _ink_w([_Line(f"**Відповідь:** {answer}")], a_size, width - 2 * pad))
    return min(area.width, indent + max(texts, default=0))


def _quiz_parts(plan: SlidePlan, title_size: int, *, compact: bool = False) -> list[_Part]:
    """Поділ вікторини — на нижніх кеглях і найменшому колі; ріст — уже на слайді. Вікторина
    на кількох слайдах пробує проміжок `inner_gap` між питаннями — лише якщо так менше
    слайдів, а заповнення не далі від смуги (R3-11, ARB-7). `compact` — проміжок `inner_gap`
    без вибору: спроба під названу кількість слайдів (A-4)."""
    assert plan.quiz is not None
    own = _area(plan.title, title_size)
    area = _tighter(title_size, plan.title, layout.continued_title(plan.title))
    floor = _quiz_sizes()[-1]
    blocks = [_quiz_block(*_quiz_heights(q, a, plan.start + i, floor, area))
              for i, (q, a) in enumerate(plan.quiz)]

    def split(gap: float) -> list[list[int]]:
        weights = [block + gap for block in blocks]
        return _chunks(weights, own.height + gap, area.height + gap, QUIZ_PER_SLIDE) or [[]]

    if compact:
        tight = layout.continued(plan, "quiz", split(_GEO.inner_gap))
        return [_Part("quiz", part, compact=True) for part in tight]
    normal = [_Part("quiz", part) for part in layout.continued(plan, "quiz", split(_GEO.gap_s))]
    if len(normal) > 1:
        tight = [_Part("quiz", part, compact=True)
                 for part in layout.continued(plan, "quiz", split(_GEO.inner_gap))]
        if _take(plan, normal, tight, title_size, None):
            return tight
    return normal


# ------------------------------------------------------------------ джерела
def _source_columns(count: int) -> int:
    return 2 if count > SOURCES_PER_COLUMN else 1


def _source_text_w(area: Box, columns: int) -> float:
    left = _GEO.circle_ladder[-1] + _GEO.card_pad
    return (area.width - left - (columns - 1) * _GEO.gap_l) / columns


def _source_halves(lines: Sequence[str]) -> list[list[str]]:
    columns = _source_columns(len(lines))
    half = -(-len(lines) // columns)
    return [list(lines[i:i + half]) for i in range(0, len(lines), half)] or [[]]


def _source_parts(lines: list[str], title_size: int) -> list[_Part]:
    """Список джерел: без панелі, на всю ширину, у дві колонки, коли джерел понад чотири."""
    if not lines:
        return []
    plan = SlidePlan(title="Джерела", items=lines)
    area = _area("Джерела (продовження)", title_size)
    width = _source_text_w(area, 2)
    after = _GEO.space_after_body
    weights = [_para_h(_Line(line, None), _TYPE.body[-1], width, after) for line in lines]
    capacity = 2 * (area.height - 2 * _GEO.inset_y + after / 72)
    chunks = fit.balanced_chunks(weights, capacity, SOURCES_PER_SLIDE)
    parts = layout.continued(plan, "bullets", chunks)
    sizes = []
    for part in parts:
        box = _area(part.title, title_size)
        text_w = _source_text_w(box, _source_columns(len(part.items)))
        sizes.append(next((s for s in _TYPE.body if all(
            _block([_Line(line) for line in half], s, text_w, space_after=after) <= box.height + _EPS
            for half in _source_halves(part.items))), _TYPE.body[-1]))
    return [_Part("bullets", part, size=min(sizes)) for part in parts]


# ------------------------------------------------------------------ колода
class _Deck:
    """Стан колоди під час збирання: нумерація, значки, кегль заголовків, зміст, розміщення."""

    def __init__(self, prs: Any, sources: Mapping[int, SourceRef], *, total: int, title_size: int) -> None:
        self.prs = prs
        self.sources = sources
        self.total = total
        self.title_size = title_size
        self.number = 0
        self.contents: Any = None
        # Скільки разів значок уже був у колоді: штраф за повтор (icons.py).
        self.used: dict[str, int] = {}
        # Що стало на кожному слайді змісту — для аудиту (`audit.py`).
        self.placed: list[audit.Placed] = []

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


@dataclass(slots=True)
class _Drawn:
    """Що намалював макет: цілі кліків і коробку змісту з панелями — для аудиту."""

    targets: list[tuple[int, int | None]]
    content: Box
    panels: list[tuple[Box, bool]] = field(default_factory=list)
    icons: list[str] = field(default_factory=list)
    overflow: bool = False
    cut: bool = False            # слово ширше за рядок навіть на нижньому кеглі (AL-C-1)


def _content_slide(deck: _Deck, part: _Part, *, notes: str = "") -> Any:
    slide = deck.slide(1 if part.kind in ("bullets", "bullets_r") else 5)
    area = _set_title(deck, slide, part.plan.title)
    drawn = _DRAW[part.kind](deck, slide, part, area)
    _footer(slide, part.plan, deck.sources)
    _notes(slide, part.plan, deck.sources, extra=notes)
    if len(drawn.targets) > 1 or (part.kind == "quiz" and drawn.targets):
        _animate(slide, drawn.targets)
    deck.placed.append(audit.Placed(
        kind=part.kind, area=area, content=drawn.content, panels=tuple(drawn.panels),
        icons=tuple(drawn.icons), overflow=drawn.overflow, number=deck.number,
        continuation=part.plan.continuation, exhausted=part.exhausted, split=part.split, cut=drawn.cut,
        dense=part.dense))
    return slide


# ---------------------------------------------------------------- фігури
def _rgb(hex_color: str) -> Any:
    from pptx.dml.color import RGBColor

    return RGBColor.from_string(hex_color)


def _emu(value: float) -> Any:
    from pptx.util import Inches

    return Inches(value)


def _place(shape: Any, box: Box) -> None:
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


def _para(paragraph: Any, *, level: int | None = None, space_after: float = 0, bullet: str = "none",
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
                spacing("spcAft", "spcPts", round(space_after * 100))]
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
           font: str | None = None, glue: bool = False) -> None:
    """Текст із розміткою: жирний/курсив — стилем, маркери [n] — дрібніше й сіріше.

    `shrink_markers=False` — там, де номер і є змістом: список джерел, стовпець
    «Джерело» таблиці. `glue` — маркер [n] не відривається від слова (абзац у кілька рядків).
    """
    from pptx.util import Pt

    for chunk, is_bold, is_italic in runs(_glue(text) if glue else text) or [("", False, False)]:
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


def _wraps(line: _Line, size: int, width: float | None) -> bool:
    """Чи абзац займе кілька рядків — лише тоді маркер [n] приклеюється до слова."""
    if width is None:
        return False
    text, level, bold = line.measure()
    return fit.line_count(text, level_size(size, level), width, level=level, bold=bold) > 1


def _fill(frame: Any, lines: Sequence[_Line], size: int, *, space_after: float, bullet: str = "inherit",
          start: int = 1, color: str | None = None, italic: bool = False,
          shrink_markers: bool = True, width: float | None = None) -> None:
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        if line.level:
            paragraph.level = line.level
        # Підпункт нумерованого списку — з маркером макета, а не з номером.
        own = "inherit" if bullet == "auto" and line.level else bullet
        _para(paragraph, level=line.level, space_after=space_after, bullet=own, start=start)
        _write(paragraph, line.text, level_size(size, line.level), color=color, bold=line.bold,
               italic=italic, shrink_markers=shrink_markers, glue=_wraps(line, size, width))


def _text_box(shapes: Any, box: Box, lines: Sequence[_Line], size: int, *, space_after: float = 0,
              color: str | None = None, italic: bool = False, bullet: str = "none",
              middle: bool = False, align: str = "l", shrink_markers: bool = True) -> Any:
    shape = shapes.add_textbox(_emu(box.left), _emu(box.top), _emu(box.width), _emu(box.height))
    frame = shape.text_frame
    _frame(frame, middle=middle)
    _fill(frame, lines, size, space_after=space_after, bullet=bullet, color=color, italic=italic,
          shrink_markers=shrink_markers, width=box.width)
    if align != "l":
        for paragraph in frame.paragraphs:
            paragraph._p.get_or_add_pPr().set("algn", align)
    return shape


def _plain_shape(shapes: Any, kind: Any, box: Box, fill: str) -> Any:
    shape = shapes.add_shape(kind, _emu(box.left), _emu(box.top), _emu(box.width), _emu(box.height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = _rgb(fill)
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def _rounded(shapes: Any, box: Box, fill: str) -> Any:
    from pptx.enum.shapes import MSO_SHAPE

    shape = _plain_shape(shapes, MSO_SHAPE.ROUNDED_RECTANGLE, box, fill)
    shape.adjustments[0] = min(_GEO.corner / min(box.width, box.height), 1 / 2)
    return shape


def _picture(shapes: Any, icon: Icon, box: Box, color: str) -> Any:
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

    _plain_shape(shapes, MSO_SHAPE.OVAL, Box(left, top, diameter, diameter), fill or _PAL.primary)
    inner = diameter * _GEO.glyph_ratio
    offset = (diameter - inner) / 2
    _picture(shapes, icon, Box(left + offset, top + offset, inner, inner), glyph or _PAL.on_dark)


def _number_circle(shapes: Any, number: int, left: float, top: float, diameter: float) -> None:
    from pptx.enum.shapes import MSO_SHAPE

    circle = _plain_shape(shapes, MSO_SHAPE.OVAL, Box(left, top, diameter, diameter), _PAL.primary)
    frame = circle.text_frame
    _frame(frame, middle=True)
    frame.margin_left = frame.margin_right = 0
    paragraph = frame.paragraphs[0]
    _para(paragraph, align="ctr")
    _write(paragraph, str(number), _TYPE.card_head[0], color=_PAL.on_dark, bold=True)


def _named_icon(name: str) -> Icon:
    """Значок за назвою з каталогу (значок висновків — `circle-check`)."""
    found = next((icon for icon in icons.catalog() if icon.name == name), None)
    return found or icons.fallback()


# --------------------------------------------------------- заголовок і колонтитули
def _set_title(deck: _Deck, slide: Any, text: str) -> Box:
    """Заголовок — у плейсхолдері, ліворуч угорі, кеглем колоди, на всю ширину;
    висота рамки — за його рядками. Повертає поле змісту під ним."""
    lines = _title_lines(text, deck.title_size)
    shape = slide.shapes.title
    _place(shape, Box(_GEO.margin, _GEO.title_top, _GEO.title_w, _GEO.title_h(lines, deck.title_size)))
    frame = shape.text_frame
    frame.clear()
    _frame(frame)
    paragraph = frame.paragraphs[0]
    _para(paragraph)
    _write(paragraph, text, deck.title_size, bold=True, font=THEME.fonts.heading)
    return _area(text, deck.title_size)


def _nav_left() -> float:
    return _GEO.slide_w - _GEO.margin - _GEO.number_w - _GEO.gap_s - _GEO.nav_w


def _nav_button(slide: Any, contents: Any, *, dark: bool = False) -> None:
    """«☰ Зміст» — у рядку колонтитула, перед номером слайда (A-17)."""
    button = _rounded(slide.shapes, Box(_nav_left(), _GEO.footer_top, _GEO.nav_w, _GEO.footer_h),
                      _PAL.primary if dark else _PAL.surface)
    button.click_action.target_slide = contents
    frame = button.text_frame
    _frame(frame, middle=True)
    paragraph = frame.paragraphs[0]
    _para(paragraph, align="ctr")
    _write(paragraph, "☰ Зміст", _TYPE.nav, color=_PAL.on_dark if dark else _PAL.primary, bold=True)


def _slide_number(slide: Any, number: int, total: int, *, dark: bool = False) -> None:
    left = _GEO.slide_w - _GEO.margin - _GEO.number_w
    _text_box(slide.shapes, Box(left, _GEO.footer_top, _GEO.number_w, _GEO.footer_h),
              [_Line(f"{number} / {total}")], _TYPE.footer,
              color=_PAL.on_dark_muted if dark else _PAL.muted, align="r")


def _footer_text(names: Sequence[str], width: float) -> str:
    """«Джерела: …» в один рядок: до трьох джерел; що не вміщується — «…»."""
    for count in range(min(3, len(names)), 0, -1):
        text = "Джерела: " + "; ".join(names[:count]) + ("; …" if count < len(names) else "")
        if fit.line_count(text, _TYPE.footer, width) == 1:
            return text
    text = "Джерела: " + names[0]
    while len(text) > 1 and fit.line_count(text + "…", _TYPE.footer, width) > 1:
        text = text[:-1]
    return text.rstrip() + "…"


def _footer(slide: Any, plan: SlidePlan, sources: Mapping[int, SourceRef]) -> None:
    used = _slide_sources(plan, sources)
    if not used:
        return
    width = _nav_left() - _GEO.gap_s - _GEO.margin
    text = _footer_text([f"[{n}] {sources[n].short()}" for n in used], width)
    _text_box(slide.shapes, Box(_GEO.margin, _GEO.footer_top, width, _GEO.footer_h), [_Line(text)],
              _TYPE.footer, color=_PAL.muted, shrink_markers=False)


def _slide_sources(plan: SlidePlan, sources: Mapping[int, SourceRef]) -> list[int]:
    return [n for n in dict.fromkeys(plan.title_markers + markers(plan.text())) if n in sources]


def _notes(slide: Any, plan: SlidePlan, sources: Mapping[int, SourceRef], *, extra: str = "") -> None:
    """Нотатки доповідача: відповіді вікторини й повні джерела слайда (A-7); `extra` — вікторина
    без власного слайда, коли викладач назвав кількість (A-5)."""
    blocks: list[str] = []
    if plan.quiz:
        answers = [f"{plan.start + i}. {plain(a) or '—'}" for i, (_, a) in enumerate(plan.quiz)]
        blocks.append("Відповіді:\n" + "\n".join(answers))
    used = _slide_sources(plan, sources)
    if used:
        blocks.append("Джерела слайда:\n" + "\n".join(f"[{n}] {sources[n].full()}" for n in used))
    if extra:
        blocks.append(extra)
    if blocks:
        slide.notes_slide.notes_text_frame.text = "\n\n".join(blocks)


# ------------------------------------------------------------ титул і підсумок
def _dark_slide(deck: _Deck, title: str, subtitle: str, icon: Icon, *, kicker: str = "",
                note: str = "") -> Any:
    """Темний слайд: титул чи підсумок — текст ліворуч, велике коло зі значком праворуч."""
    slide = deck.slide(0, dark=True)
    circle_left = _GEO.slide_w - _GEO.cover_left - _GEO.cover_circle
    text_w = circle_left - 2 * _GEO.gap_s - _GEO.cover_left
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
        _text_box(slide.shapes, Box(left, top, text_w, _GEO.kicker_h), [_Line(kicker, bold=True)],
                  _TYPE.kicker, color=_PAL.accent)
        top += kicker_h
    head = slide.shapes.title
    _place(head, Box(left, top, text_w, title_h))
    frame = head.text_frame
    frame.clear()
    _frame(frame)
    _para(frame.paragraphs[0])
    _write(frame.paragraphs[0], title, size, color=_PAL.on_dark, bold=True, font=THEME.fonts.heading)
    top += title_h + _GEO.block_gap
    sub = slide.placeholders[1]
    _place(sub, Box(left, top, text_w, subtitle_h))
    frame = sub.text_frame
    frame.clear()
    _frame(frame)
    _para(frame.paragraphs[0])
    _write(frame.paragraphs[0], subtitle, _TYPE.subtitle, color=_PAL.on_dark_muted)
    if note:
        top += subtitle_h + _GEO.block_gap
        _text_box(slide.shapes, Box(left, top, text_w, note_h), [_Line(note)], _TYPE.provenance,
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


def _cut(text: str, size: int, width: float, lines: int, *, prefix: str = "") -> str:
    """Назва розділу на кнопці — разом із `prefix` (номером) не більше `lines` рядків;
    довша обрізається «…» (лише на кнопці)."""
    def fits(candidate: str) -> bool:
        return fit.line_count(prefix + candidate, size, width, bold=True) <= lines

    if fits(text):
        return text
    words = text.split()
    while len(words) > 1 and not fits(" ".join(words) + "…"):
        words.pop()
    return " ".join(words).rstrip(",;:—–-") + "…"


def _fill_contents(deck: _Deck, slide: Any, entries: list[tuple[str, Any]]) -> None:
    """Кнопки розділів: у режимі показу клік веде на перший слайд розділу.

    Кнопка — одна фігура з дією (номер і назва в ній); значок усередині — окрема
    картинка з тією самою дією: група дії не несе, і клік по значку був би мертвим.
    """
    from pptx.util import Pt

    area = _area("Зміст", deck.title_size)
    columns = 1 if len(entries) <= _GEO.contents_rows else 2
    rows = -(-len(entries) // columns)
    width = (area.width - _GEO.gap_s * (columns - 1)) / columns
    text_w = width - 2 * _GEO.button_pad - _GEO.contents_icon - _GEO.inner_gap + 2 * _GEO.inset_x
    room = (area.height - _GEO.inner_gap * (rows - 1)) / rows
    size, height, labels = _TYPE.contents[-1], room, [title for title, _ in entries]
    for candidate in _TYPE.contents:
        cut = [f"{i + 1}   " + _cut(t, candidate, text_w, 2, prefix=f"{i + 1}   ")
               for i, t in enumerate(labels)]
        need = max(_block([_Line(c, bold=True)], candidate, text_w) for c in cut) + 2 * _GEO.inset_y
        size, height = candidate, min(room, max(_GEO.button_h, need))
        if need <= room + _EPS:
            break
    labels = [_cut(t, size, text_w, 2, prefix=f"{i + 1}   ") for i, t in enumerate(labels)]
    chosen = deck.icons_for([title for title, _ in entries], "")
    top = _optical_top(area, rows * height + (rows - 1) * _GEO.inner_gap)
    for index, ((_, target), label, icon) in enumerate(zip(entries, labels, chosen, strict=True)):
        column, row = divmod(index, rows)
        box = Box(area.left + column * (width + _GEO.gap_s), top + row * (height + _GEO.inner_gap),
                  width, height)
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
        _write(paragraph, label, size)
        side = _GEO.contents_icon
        icon_box = Box(box.left + box.width - _GEO.button_pad - side, box.top + (box.height - side) / 2,
                       side, side)
        picture = _picture(slide.shapes, icon, icon_box, _PAL.primary)
        picture.click_action.target_slide = target
    _text_box(slide.shapes, Box(_GEO.margin, _GEO.footer_top, _GEO.content_w - _GEO.number_w - _GEO.gap_s,
                                _GEO.footer_h),
              [_Line(_CONTENTS_HINT)], _TYPE.hint, color=_PAL.muted)


# ------------------------------------------------------------ слайди змісту
_Targets = list[tuple[int, int | None]]


def _overflow(geom: Any, area: Box) -> bool:
    return geom.height > area.height + _EPS


def _draw_bullets(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """Тези в плейсхолдері й велике коло зі значком поруч — без панелі (A-16)."""
    plan = part.plan
    geom = _geometry(part, area, force=True)
    top = _optical_top(area, geom.height)
    mirrored = part.kind == "bullets_r"
    text_left = area.left + (_GEO.panel_circle + _GEO.gap_l if mirrored else 0)
    body = slide.placeholders[1]
    _place(body, Box(text_left, top + (geom.height - geom.text_h) / 2, geom.body_w, geom.text_h))
    frame = body.text_frame
    frame.clear()
    _frame(frame)
    lines = _statement_lines(plan) if part.statement else _bullet_lines(plan)
    bullet = "none" if part.statement else "auto" if part.numbered else "inherit"
    _fill(frame, lines, geom.size, space_after=geom.gap * 72, bullet=bullet, start=plan.start,
          width=geom.body_w)
    icon = deck.icon(plan.text(), plan.title)
    circle_left = area.left if mirrored else area.left + area.width - _GEO.panel_circle
    circle = _GEO.panel_circle
    _icon_circle(slide.shapes, icon, circle_left, top + (geom.height - circle) / 2, circle)
    return _Drawn([(body.shape_id, index) for index in range(len(lines))], _content_box(geom, area),
                  icons=[icon.name], overflow=_overflow(geom, area), cut=geom.cut)


def _draw_stack(slide: Any, area: Box, geom: _Rows, texts: Sequence[str],
                marker: Callable[[Any, int, float], None]) -> _Targets:
    """Стовпчик рядків: знак рядка (коло, номер) і текст. Рядок — група, клік на рядок."""
    top = _optical_top(area, geom.height)
    targets: _Targets = []
    for index, (text, text_h, row_h) in enumerate(zip(texts, geom.texts, geom.rows, strict=True)):
        group = slide.shapes.add_group_shape()
        marker(group.shapes, index, top)
        text_top = top + max(0, (geom.circle - text_h) / 2)
        _text_box(group.shapes, Box(area.left + geom.offset, text_top, area.width - geom.offset, text_h),
                  [_Line(text)], geom.size)
        targets.append((group.shape_id, None))
        top += row_h + geom.gap
    return targets


def _draw_rows(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """2–4 рядки: значок у колі й текст; термін — жирним."""
    plan = part.plan
    geom = _measure_rows(plan, area, force=True)
    chosen = deck.icons_for(plan.items, plan.title)

    def marker(shapes: Any, index: int, top: float) -> None:
        _icon_circle(shapes, chosen[index], area.left, top, geom.circle)

    targets = _draw_stack(slide, area, geom, [_item_text(i) for i in plan.items], marker)
    return _Drawn(targets, _content_box(geom, area), icons=[i.name for i in chosen],
                  overflow=_overflow(geom, area), cut=geom.cut)


def _draw_takeaways(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """Висновки: коло з галочкою й висновок великим кеглем; клік на висновок (AL-P-13)."""
    plan = part.plan
    geom = _measure_takeaways(plan, area, force=True)
    icon = _named_icon("circle-check")
    deck.use([icon] * len(plan.items))

    def marker(shapes: Any, index: int, top: float) -> None:
        _icon_circle(shapes, icon, area.left, top, geom.circle)

    texts = [layout.unquote(i.removeprefix(SUB)) for i in plan.items]
    targets = _draw_stack(slide, area, geom, texts, marker)
    return _Drawn(targets, _content_box(geom, area), icons=[icon.name], overflow=_overflow(geom, area),
                  cut=geom.cut)


def _draw_steps_v(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """Кроки стовпцем: номер у колі, значок кроку, текст."""
    plan = part.plan
    geom = _geometry(part, area, force=True)
    chosen = deck.icons_for(plan.items, plan.title)

    def marker(shapes: Any, index: int, top: float) -> None:
        _number_circle(shapes, plan.start + index, area.left, top, geom.circle)
        _picture(shapes, chosen[index], Box(area.left + geom.circle + _GEO.inner_gap,
                                            top + (geom.circle - _GEO.step_icon) / 2,
                                            _GEO.step_icon, _GEO.step_icon), _PAL.primary)

    targets = _draw_stack(slide, area, geom, [_item_text(i) for i in plan.items], marker)
    return _Drawn(targets, _content_box(geom, area), icons=[i.name for i in chosen],
                  overflow=_overflow(geom, area), cut=geom.cut)


def _draw_cells(slide: Any, area: Box, geom: _Cells, count: int,
                cell: Callable[[Any, int, float, float], None]) -> tuple[_Targets, list[tuple[Box, bool]]]:
    """Сітка карток: картка — група з тлом `surface`, клік на картку; неповний рядок — по центру."""
    top = _optical_top(area, geom.height)
    targets: _Targets = []
    panels: list[tuple[Box, bool]] = []
    for index in range(count):
        row, column = divmod(index, geom.columns)
        in_row = min(geom.columns, count - row * geom.columns)
        row_w = in_row * geom.cell_w + (in_row - 1) * geom.gap
        left = area.left + (area.width - row_w) / 2 + column * (geom.cell_w + geom.gap)
        cell_top = top + row * (geom.cell_h + geom.gap)
        box = Box(left, cell_top, geom.cell_w, geom.cell_h)
        group = slide.shapes.add_group_shape()
        _rounded(group.shapes, box, _PAL.surface)
        cell(group.shapes, index, left + _GEO.card_pad, cell_top + _GEO.card_pad)
        targets.append((group.shape_id, None))
        panels.append((box, True))
    return targets, panels


def _draw_grid(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """Сітка плиток: коло зі значком угорі й текст нижче — або коло ліворуч і текст поруч."""
    plan = part.plan
    geom = _measure_grid(plan, area, force=True)
    chosen = deck.icons_for(plan.items, plan.title)
    text_w = geom.cell_w - 2 * _GEO.card_pad

    def cell(shapes: Any, index: int, x: float, y: float) -> None:
        text_h = geom.texts[index]
        if geom.stacked:
            _icon_circle(shapes, chosen[index], x, y, geom.circle)
            box = Box(x, y + geom.circle + _GEO.inner_gap, text_w, text_h)
        else:
            row = max(geom.circle, max(geom.texts))
            _icon_circle(shapes, chosen[index], x, y + (row - geom.circle) / 2, geom.circle)
            box = Box(x + geom.circle + _GEO.inner_gap, y + (row - text_h) / 2,
                      text_w - geom.circle - _GEO.inner_gap, text_h)
        _text_box(shapes, box, [_Line(_item_text(plan.items[index]))], geom.size)

    targets, panels = _draw_cells(slide, area, geom, len(plan.items), cell)
    return _Drawn(targets, _content_box(geom, area), panels, [i.name for i in chosen], _overflow(geom, area),
                  geom.cut)


def _head_box(geom: _Cells, index: int, x: float, y: float) -> Box:
    """Рамка заголовка комірки: поруч із колом (по центру кола) чи під ним на всю ширину."""
    head_h = geom.heads[index]
    body_w = geom.cell_w - 2 * _GEO.card_pad
    if geom.stacked:
        return Box(x, y + geom.circle + _GEO.inner_gap, body_w, head_h)
    return Box(x + geom.circle + _GEO.inner_gap, y + max(0, (geom.circle - head_h) / 2),
               body_w - geom.circle - _GEO.inner_gap, head_h)


def _draw_cards(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """Картки «термін — пояснення»: коло зі значком, жирний термін, пояснення."""
    plan = part.plan
    pairs = _card_pairs(plan)
    geom = _measure_cards(plan, area, force=True)
    chosen = deck.icons_for([f"{term} {text}" for term, text in pairs], plan.title)
    body_w = geom.cell_w - 2 * _GEO.card_pad

    def cell(shapes: Any, index: int, x: float, y: float) -> None:
        term, text = pairs[index]
        _icon_circle(shapes, chosen[index], x, y, geom.circle)
        if term:
            _text_box(shapes, _head_box(geom, index, x, y), [_Line(term, bold=True)], geom.head)
        _text_box(shapes, Box(x, y + geom.head_row + _GEO.inner_gap, body_w, geom.texts[index]),
                  [_Line(text)], geom.size)

    targets, panels = _draw_cells(slide, area, geom, len(pairs), cell)
    return _Drawn(targets, _content_box(geom, area), panels, [i.name for i in chosen], _overflow(geom, area),
                  geom.cut)


def _draw_stats(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """Великі числа: плитка зі значком, числом (оливковим) і підписом."""
    plan = part.plan
    pairs = [(_stat_value(pair[0]), pair[1]) if (pair := layout.stat_of(item)) else ("", item)
             for item in plan.items]
    geom = _measure_stats(plan, area, force=True)
    chosen = deck.icons_for(plan.items, plan.title)
    inner_w = geom.cell_w - 2 * _GEO.card_pad
    value_h = geom.head_row - geom.circle - _GEO.inner_gap

    def cell(shapes: Any, index: int, x: float, y: float) -> None:
        value, label = pairs[index]
        _picture(shapes, chosen[index], Box(x, y, geom.circle, geom.circle), _PAL.primary)
        _text_box(shapes, Box(x, y + geom.circle + _GEO.inner_gap, inner_w, value_h),
                  [_Line(value, bold=True)], geom.head, color=_PAL.primary)
        _text_box(shapes, Box(x, y + geom.head_row + _GEO.inner_gap, inner_w, geom.texts[index]),
                  [_Line(label)], geom.size)

    targets, panels = _draw_cells(slide, area, geom, len(pairs), cell)
    return _Drawn(targets, _content_box(geom, area), panels, [i.name for i in chosen], _overflow(geom, area),
                  geom.cut)


def _draw_columns(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """Дві колонки: панель із колом-значком, підзаголовком і його пунктами."""
    plan = part.plan
    groups = _column_groups(plan)
    geom = _measure_columns(plan, area, force=True)
    chosen = deck.icons_for([f"{head} {' '.join(items)}" for head, items in groups], plan.title)
    body_w = geom.cell_w - 2 * _GEO.card_pad

    def cell(shapes: Any, index: int, x: float, y: float) -> None:
        head, items = groups[index]
        _icon_circle(shapes, chosen[index], x, y, geom.circle)
        _text_box(shapes, _head_box(geom, index, x, y), [_Line(head, bold=True)], geom.head)
        _text_box(shapes, Box(x, y + geom.head_row + _GEO.inner_gap, body_w, geom.texts[index]),
                  [_Line(layout.unquote(i), 0) for i in items], geom.size,
                  space_after=_GEO.space_after_body, bullet="char")

    targets, panels = _draw_cells(slide, area, geom, len(groups), cell)
    return _Drawn(targets, _content_box(geom, area), panels, [i.name for i in chosen], _overflow(geom, area),
                  geom.cut)


def _draw_steps_h(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """Кроки в рядок: номер у колі, значок кроку, текст; між кроками — шеврон у проміжку."""
    from pptx.enum.shapes import MSO_SHAPE

    plan = part.plan
    geom = _measure_steps_h(plan, area, force=True)
    chosen = deck.icons_for(plan.items, plan.title)
    top = _optical_top(area, geom.height)
    targets: _Targets = []
    for index, (item, icon) in enumerate(zip(plan.items, chosen, strict=True)):
        left = area.left + index * (geom.column_w + _GEO.gap_l)
        group = slide.shapes.add_group_shape()
        if index:
            chevron = Box(left - (_GEO.gap_l + _GEO.chevron_w) / 2, top + (geom.circle - _GEO.chevron_h) / 2,
                          _GEO.chevron_w, _GEO.chevron_h)
            _plain_shape(group.shapes, MSO_SHAPE.CHEVRON, chevron, _PAL.primary)
        _number_circle(group.shapes, plan.start + index, left, top, geom.circle)
        side = _GEO.step_icon
        _picture(group.shapes, icon, Box(left + geom.circle + _GEO.inner_gap, top + (geom.circle - side) / 2,
                                         side, side), _PAL.primary)
        _text_box(group.shapes,
                  Box(left, top + geom.circle + _GEO.inner_gap, geom.column_w, geom.texts[index]),
                  [_Line(_item_text(item))], geom.size)
        targets.append((group.shape_id, None))
    return _Drawn(targets, _content_box(geom, area), icons=[i.name for i in chosen],
                  overflow=_overflow(geom, area), cut=geom.cut)


def _draw_callout(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """Тези ліворуч, праворуч 1–2 великі числа без панелі. Кліки: тези по черзі, потім числа."""
    plan = part.plan
    left_items, right = _callout_split(plan)
    geom = _measure_callout(plan, area, force=True)
    top = _optical_top(area, geom.height)
    lines = [_Line(layout.unquote(i), 0) for i in left_items]
    body_box = Box(area.left, top + (geom.height - geom.text_h) / 2, geom.body_w, geom.text_h)
    body = _text_box(slide.shapes, body_box, lines, geom.size, space_after=geom.gap * 72, bullet="char")
    targets: _Targets = [(body.shape_id, index) for index in range(len(lines))]
    chosen = deck.icons_for([f"{value} {label}" for value, label in right], plan.title)
    x = area.left + geom.body_w + _GEO.gap_l
    y = top + (geom.height - geom.side_h) / 2
    for (value, label), icon, value_h, label_h in zip(right, chosen, geom.values, geom.labels, strict=True):
        group = slide.shapes.add_group_shape()
        _picture(group.shapes, icon, Box(x, y, _GEO.stat_icon, _GEO.stat_icon), _PAL.primary)
        y += _GEO.stat_icon + _GEO.inner_gap
        _text_box(group.shapes, Box(x, y, geom.side_w, value_h), [_Line(value, bold=True)], geom.value_size,
                  color=_PAL.primary)
        y += value_h + _GEO.inner_gap
        _text_box(group.shapes, Box(x, y, geom.side_w, label_h), [_Line(label)], geom.size)
        y += label_h + _GEO.gap_s
        targets.append((group.shape_id, None))
    return _Drawn(targets, _content_box(geom, area), icons=[i.name for i in chosen],
                  overflow=_overflow(geom, area), cut=geom.cut)


def _draw_figure_text(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """Тези ліворуч, рисунок зі сторінки джерела праворуч і підпис під ним (A-8).
    Кліки: тези по черзі, потім рисунок із підписом."""
    plan, figure = part.plan, part.figure
    geom = _measure_figure_text(plan, area, figure, force=True)
    top = _optical_top(area, geom.height)
    lines = _bullet_lines(plan)
    body_box = Box(area.left, top + (geom.height - geom.text_h) / 2, geom.text_w, geom.text_h)
    body = _text_box(slide.shapes, body_box, lines, geom.size, space_after=geom.gap * 72, bullet="char")
    targets: _Targets = [(body.shape_id, index) for index in range(len(lines))]
    group = slide.shapes.add_group_shape()
    x = area.left + geom.text_w + _GEO.gap_l + (geom.side_w - geom.figure_w) / 2
    y = top + (geom.height - geom.side_h) / 2
    # Байти прочитано ще в `figures.find`: файл кешу не тримається відкритим (R3-3), а `forget()`
    # між пошуком і малюванням колоду не ламає (DT-C-1).
    picture = group.shapes.add_picture(io.BytesIO(figure.data), _emu(x), _emu(y),
                                       _emu(geom.figure_w), _emu(geom.figure_h))
    picture.name = f"Рисунок {figure.page}"
    picture._element.nvPicPr.cNvPr.set("descr", f"Рисунок із джерела: {figure.source.full()}")
    caption_box = Box(x, y + geom.figure_h + _GEO.inner_gap, geom.figure_w, geom.caption_h)
    _text_box(group.shapes, caption_box, [_Line(_figure_caption(figure))], _TYPE.caption[0], color=_PAL.muted)
    targets.append((group.shape_id, None))
    return _Drawn(targets, _content_box(geom, area), overflow=_overflow(geom, area), cut=geom.cut)


def _draw_quote(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """Цитата: значок лапок, текст курсивом на панелі. Без анімації — її читають цілком."""
    plan = part.plan
    quote = _measure_quote(plan, area, force=True)
    top = _optical_top(area, quote.panel_h)
    panel = Box(area.left, top, area.width, quote.panel_h)
    _rounded(slide.shapes, panel, _PAL.surface)
    icon = icons.role_icon("quote")
    deck.use([icon])
    inner_left, inner_top = area.left + _GEO.card_pad, top + _GEO.card_pad
    _picture(slide.shapes, icon, Box(inner_left, inner_top, _GEO.quote_icon, _GEO.quote_icon), _PAL.primary)
    text_left = inner_left + _GEO.quote_icon + _GEO.card_pad
    text_w = _quote_text_w(area)
    _text_box(slide.shapes, Box(text_left, inner_top, text_w, quote.quote_h),
              [_Line(layout.unquote(plan.items[0]))], quote.size, italic=True)
    if len(plan.items) > 1:
        _text_box(slide.shapes,
                  Box(text_left, inner_top + quote.quote_h + _GEO.inner_gap, text_w, quote.extra_h),
                  [_Line(layout.unquote(i)) for i in plan.items[1:]], level_size(quote.size, 1),
                  space_after=_GEO.space_after_body, color=_PAL.muted)
    return _Drawn([], _content_box(quote, area), [(panel, True)], [icon.name], _overflow(quote, area),
                  quote.cut)


def _table_shape(slide: Any, part: _Part, box: Box, heights: Sequence[float]) -> None:
    """Таблиця одним кеглем: шапка оливкова, рядки чергуються; стовпці — за обсягом тексту."""
    from pptx.enum.text import MSO_ANCHOR

    assert part.plan.table is not None
    header, rows = part.plan.table
    size = part.size or _TYPE.table[-1]
    widths = part.widths or _table_columns(header, rows, size, box.width)
    table_rows = [header, *rows]
    shape = slide.shapes.add_table(len(table_rows), len(widths), _emu(box.left), _emu(box.top),
                                   _emu(sum(widths)), _emu(sum(heights)))
    table = shape.table
    for column, width in enumerate(widths):
        table.columns[column].width = _emu(width)
    for r, (row, height) in enumerate(zip(table_rows, heights, strict=True)):
        table.rows[r].height = _emu(height)
        for c, width in enumerate(widths):
            cell = table.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = _rgb(_PAL.primary if r == 0 else
                                            (_PAL.surface if r % 2 == 0 else _PAL.paper))
            cell.margin_left = cell.margin_right = _emu(_GEO.cell_inset_x)
            cell.margin_top = cell.margin_bottom = _emu(_GEO.cell_inset_y)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            frame = cell.text_frame
            frame.clear()
            frame.word_wrap = True
            paragraph = frame.paragraphs[0]
            _para(paragraph)
            text = _cell_text(row, c)
            only_markers = bool(text.strip()) and not strip_markers(text)
            _write(paragraph, text, size, color=_PAL.on_dark if r == 0 else _PAL.ink, bold=r == 0,
                   shrink_markers=not only_markers, glue=_wraps(_Line(text, bold=r == 0), size, width))


def _draw_table(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """Таблиця на ширину поля; висота рядків — частка поля в межах теми (G8)."""
    geom = _table_geom(part, area)
    top = _optical_top(area, geom.height)
    _table_shape(slide, part, Box(area.left, top, geom.width, geom.height), geom.rows)
    return _Drawn([], _content_box(geom, area), overflow=_overflow(geom, area), cut=geom.cut)


def _draw_table_chart(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """Числова таблиця ліворуч, її числовий стовпець — рідною діаграмою PowerPoint праворуч."""
    table_box, chart_box = _chart_boxes(area)
    assert part.plan.table is not None
    header, rows = part.plan.table
    geom = _table_geom(part, area)
    chart_h = min(chart_box.height, max(geom.height, _GEO.chart_bar_h * len(rows)))
    block = max(geom.height, chart_h)
    # Таблиця й діаграма — один блок: спільний верх в оптичному центрі поля.
    top = _optical_top(area, block)
    _table_shape(slide, part, replace(table_box, top=top, height=geom.height), geom.rows)
    _bar_chart(slide, header, rows, replace(chart_box, top=top, height=chart_h))
    content = Box(area.left, top, area.width, block)
    return _Drawn([], content, overflow=block > area.height + _EPS, cut=geom.cut)


def _number(cell: str) -> float | None:
    """«15,3 [1]», «1 200», «−4» → число; інше — порожній стовпчик."""
    text = strip_markers(cell).replace(" ", "").replace(" ", "").replace("−", "-").replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def _bar_chart(slide: Any, header: list[str], rows: list[list[str]], box: Box) -> None:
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


def _draw_quiz(deck: _Deck, slide: Any, part: _Part, area: Box) -> _Drawn:
    """Питання видно одразу, відповідь — на клік: слайд працює як усне опитування.

    Питання й відповідь — окремі фігури верхнього рівня, тож на клік з'являється
    лише відповідь. Між питаннями — `gap_s` (компактна вікторина — `inner_gap`), між питанням
    і відповіддю — `inner_gap`.
    """
    plan = part.plan
    assert plan.quiz is not None
    numbers = [plan.start + i for i in range(len(plan.quiz))]
    gap = _quiz_gap(part)
    geom = _quiz_geom(plan, area, gap)
    q_size, a_size = geom.sizes
    icon = icons.role_icon("quiz")
    deck.use([icon])
    indent = _quiz_indent(geom.circle)
    width = area.width - indent
    left = area.left + indent
    top = _optical_top(area, geom.height)
    answers: _Targets = []
    panels: list[tuple[Box, bool]] = []
    for (question, answer), number, (q_h, a_h) in zip(plan.quiz, numbers, geom.heights, strict=True):
        head = _quiz_head(q_h, geom.circle)
        room = area.top + area.height - top - head - _GEO.inner_gap
        if len(plan.quiz) == 1 and answer and a_h > room:
            # Відповідь не вміщується й сама: рамка — на все місце, що лишилося; текст
            # не обрізається (це дефект переповнення, його ловить перевірка в PowerPoint).
            a_h = room
        _icon_circle(slide.shapes, icon, area.left, top, geom.circle)
        _text_box(slide.shapes, Box(left, top, width, q_h), [_Line(f"{number}. {question}", bold=True)],
                  q_size)
        block = _quiz_block(q_h, a_h if answer else 0, geom.circle)
        if answer:
            box = Box(left, top + head + _GEO.inner_gap, width, a_h)
            shape = _rounded(slide.shapes, box, _PAL.surface)
            frame = shape.text_frame
            _frame(frame)
            margin = _emu(_GEO.inner_gap)
            frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = margin
            pad = _GEO.inner_gap - _GEO.inset_x
            _fill(frame, [_Line(f"**Відповідь:** {answer}")], a_size, space_after=0, bullet="none",
                  width=width - 2 * pad)
            answers.append((shape.shape_id, None))
            panels.append((box, True))
        top += block + gap
    return _Drawn(answers, _content_box(geom, area), panels, [icon.name], _overflow(geom, area), geom.cut)


def _sources_slide(deck: _Deck, part: _Part) -> Any:
    """Список джерел без панелі: коло з книжкою ліворуч, пункти — у одну чи дві колонки (A-16)."""
    slide = deck.slide(5)
    area = _set_title(deck, slide, part.plan.title)
    icon = icons.role_icon("sources")
    deck.use([icon])
    diameter = _GEO.circle_ladder[-1]
    _icon_circle(slide.shapes, icon, area.left, area.top, diameter)
    halves = _source_halves(part.plan.items)
    text_w = _source_text_w(area, len(halves))
    left = area.left + diameter + _GEO.card_pad
    for half in halves:
        _text_box(slide.shapes, Box(left, area.top, text_w, area.height), [_Line(line) for line in half],
                  part.size or _TYPE.body[-1], space_after=_GEO.space_after_body, shrink_markers=False)
        left += text_w + _GEO.gap_l
    return slide


_DRAW: dict[str, Callable[[_Deck, Any, _Part, Box], _Drawn]] = {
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
    "takeaways": _draw_takeaways,
    "stat_callout": _draw_callout,
    "figure_text": _draw_figure_text,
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
