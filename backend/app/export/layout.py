"""Вибір макета слайда зі структури Markdown — детерміновано, без моделі.

Мала модель пише зміст: 3–5 тез на слайд, іноді нумерований список, пари
«термін — пояснення», числа, цитату, таблицю чи питання. Макет обирається тут,
за правилами від найконкретнішого до загального (головний — перший, що підійшов):

  1. питання самоперевірки → `quiz`;
  2. таблиця → `table`;
  3. цитата `> …` → `quote`;
  4. нумерований список чи «Порядок / Етапи …» → кроки (`steps_h` / `steps_v`);
  5. у кожному пункті число з одиницею → великі числа (`stats`);
  6. «Термін — пояснення» → картки (`cards`);
  7. два підзаголовки з пунктами → дві колонки (`two_column`);
  8. прості тези → по колу `icon_rows → icon_grid → bullets`;
  9. підпункти чи інші підзаголовки → тези (`bullets`).

Два сусідні слайди не мають однакового макета: повтор замінюється
альтернативою, а тези — дзеркальним варіантом `bullets_r`. Виняток —
продовження розділу, таблиці й вікторина: їхній вигляд задають дані.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from app.export import theme
from app.export.outline import MARKER_RE, plain, strip_markers

__all__ = [
    "MAX_ITEMS",
    "PLAIN_KINDS",
    "SUB",
    "SlideKind",
    "SlidePlan",
    "candidates",
    "card_of",
    "choose",
    "continued",
    "degrade",
    "is_subheading",
    "numeric_column",
    "stat_of",
    "term_definition",
    "unquote",
]

SlideKind = Literal["bullets", "bullets_r", "icon_rows", "icon_grid", "cards", "steps_h", "steps_v",
                    "stats", "two_column", "quote", "table", "table_chart", "quiz"]

# Позначка підпункту в рядку плану слайда (символу \x00 у тексті моделі не буває).
SUB = "\x00"
# Найбільше пунктів (тез, кроків) на одному слайді; решта — «(продовження)».
MAX_ITEMS = 6

PLAIN_KINDS: tuple[SlideKind, ...] = ("icon_rows", "icon_grid", "bullets")
# Вигляд цих слайдів задають дані, тож повтор поспіль дозволено.
_EXEMPT: frozenset[str] = frozenset({"quiz", "table", "table_chart"})

_STEPS_TITLE = re.compile(r"порядок|етап|послідовн|алгоритм|кроки|стаді|черговіст", re.IGNORECASE)
_SUBHEADING = re.compile(r"^\*\*[^*]+\*\*$")
_NUMBER_CELL = re.compile(r"^[-−]?\d+(?:[  ]\d{3})*(?:[.,]\d+)?$")
# Число на слайді «великих чисел». Не частина позначення (Д-30, 2С1, ДСТУ 3008),
# не номер статті, сторінки, рисунка чи наказу. Рахується, лише якщо має
# одиницю, відсоток, діапазон або щонайменше дві цифри. Одиниці й словами
# («30 хвилин»), щоб на плитці число не втрачало змісту.
_STAT = re.compile(
    r"(?<![\w\-№])(?<!ст\. )(?<!п\. )(?<!с\. )(?<!рис\. )(?<!табл\. )(?<!№ )"
    r"(?P<num>\d{1,3}(?:[  ]\d{3})*(?:[.,]\d+)?)"
    r"(?P<range>\s?[–-]\s?\d+(?:[.,]\d+)?)?"
    r"(?P<unit>\s?(?:%|кілометр(?:ів|и|а)?|метр(?:ів|и|а)?|хвилин[иау]?|годин[иау]?|секунд[иау]?"
    r"|відсотк(?:ів|и|а)|км|мм|см|м|с|хв|год|кг|т|°|тис\.?|млн))?"
    r"(?![\w\-])"
)
# Прийменник чи оцінка просто перед числом — частина значення: «до 15 км», «понад 90 %»,
# «від 2 до 3 хв»; у підписі вони «звисали» б («Дальність до»).
_STAT_LEAD = re.compile(
    r"(?:^|(?<=\s))(?P<lead>(?:не\s+)?(?:менше|більше)|понад|близько|приблизно|майже|протягом|через"
    r"|після|від\s+\d+(?:[.,]\d+)?\s+до|від|до|за|на|по|зі|із|з|у|в)\s+$",
    re.IGNORECASE,
)
# «**Термін** — пояснення», «**Термін**: пояснення», «**Термін:** пояснення».
_BOLD_TERM = re.compile(r"^\*\*(?P<term>[^*]+?)\*\*\s*(?:[—–]\s+|:\s*)(?P<rest>\S.*)$")
_BOLD_TERM_COLON = re.compile(r"^\*\*(?P<term>[^*]+?):\*\*\s*(?P<rest>\S.*)$")
# «Термін — пояснення», «Термін – пояснення», «Термін: пояснення». Тире — лише
# з пробілами: дефіс розірвав би складні слова («військово-технічний»).
_PLAIN_TERM = re.compile(r"^(?P<term>[^—–:*]+?)\s+[—–]\s+(?P<rest>\S.*)$")
_PLAIN_COLON = re.compile(r"^(?P<term>[^—–:*]+?):\s+(?P<rest>\S.*)$")


@dataclass(slots=True)
class SlidePlan:
    """Зміст одного слайда (або цілого розділу — до поділу на слайди)."""

    title: str
    items: list[str] = field(default_factory=list)
    table: tuple[list[str], list[list[str]]] | None = None
    # Пари «питання — відповідь» слайда самоперевірки.
    quiz: list[tuple[str, str]] | None = None
    # Маркери з заголовка розділу: модель ставить їх і туди («Зв'язок [1]»).
    title_markers: list[int] = field(default_factory=list)
    # Пункти прийшли нумерованим списком.
    ordered: bool = False
    # Номер першого пункту (першого питання) — для продовжень.
    start: int = 1
    # Продовження розділу: макет той самий, що й у першого слайда розділу.
    continuation: bool = False
    section_kind: SlideKind | None = None

    def text(self) -> str:
        parts = list(self.items)
        if self.table:
            parts += self.table[0] + [c for row in self.table[1] for c in row]
        if self.quiz:
            parts += [f"{q} {a}" for q, a in self.quiz]
        return "\n".join(parts)


# ------------------------------------------------------------- розбір пункту
def unquote(text: str) -> str:
    """Текст без провідного «>» цитати Markdown."""
    stripped = text.lstrip()
    return stripped.lstrip(">").strip() if stripped.startswith(">") else text


def is_subheading(item: str) -> bool:
    return bool(_SUBHEADING.match(item.strip()))


def _visible(item: str) -> str:
    """Те, що побачить слухач: без «>», маркерів [n] і розмітки."""
    return plain(strip_markers(unquote(item.removeprefix(SUB))))


def term_definition(item: str) -> tuple[str, str] | None:
    """«**Термін** — пояснення» → (термін, пояснення); інакше None."""
    text = unquote(item.removeprefix(SUB)).strip()
    found = (_BOLD_TERM.match(text) or _BOLD_TERM_COLON.match(text)
             or _PLAIN_TERM.match(text) or _PLAIN_COLON.match(text))
    if found is None:
        return None
    term, rest = found.group("term").strip(), found.group("rest").strip()
    visible = plain(strip_markers(term))
    if not visible or visible.endswith("?") or len(visible) > 40 or len(visible.split()) > 6:
        return None
    if not strip_markers(rest):
        return None
    return term, rest


def stat_of(item: str) -> tuple[str, str] | None:
    """«Дальність до 15 км [2]» → («до 15 км», «Дальність [2]»); інакше None.

    Число шукається в тексті без маркерів [n], а з підпису вирізається перше
    входження ПОЗА маркерами: у «[12] … 12 гармат» номер джерела лишається цілим.
    Прийменник просто перед числом («до», «понад», «від 2 до»…) іде в значення.
    """
    text = plain(unquote(item.removeprefix(SUB)))
    clean = strip_markers(text)
    for found in _STAT.finditer(clean):
        digits = re.sub(r"\D", "", found.group("num"))
        if not (found.group("unit") or found.group("range") or len(digits) >= 2):
            continue
        lead = _STAT_LEAD.search(clean, 0, found.start())
        # Якщо між прийменником і числом стоїть маркер, прийменник лишається в підписі.
        for start in [*([lead.start("lead")] if lead else []), found.start()]:
            value = clean[start:found.end()].strip()
            label = _label_without(text, value)
            if label is not None:
                return value, label
    return None


def _label_without(text: str, value: str) -> str | None:
    spans = [m.span() for m in MARKER_RE.finditer(text)]
    start = 0
    while (index := text.find(value, start)) >= 0:
        if not any(a <= index < b for a, b in spans):
            break
        start = index + 1
    else:
        return None
    label = text[:index] + text[index + len(value):]
    label = re.sub(r"\s{2,}", " ", label)
    label = re.sub(r"\s+([,.;:])", r"\1", label)
    # Розділювач, що «звис» перед кінцевими маркерами: «Дальність стрільби — [1]».
    label = re.sub(r"[\s,;:—–-]+((?:\s*\[\d{1,3}\])+)$", r" \1", label).strip(" ,;:—–-")
    return label[:1].upper() + label[1:]


def card_of(item: str, *, stats: bool = False) -> tuple[str, str]:
    """(заголовок, текст) картки: термін і пояснення. Для слайда чисел, що
    став картками (`stats=True`), заголовок — число, а текст — підпис."""
    first, second = (stat_of, term_definition) if stats else (term_definition, stat_of)
    pair = first(item) or second(item)
    if pair is None:
        return "", unquote(item.removeprefix(SUB))
    return pair


def numeric_column(header: list[str], rows: list[list[str]]) -> int | None:
    """Номер першого (не першого в таблиці) стовпця, де ≥ 80 % комірок — числа."""
    for column in range(1, len(header)):
        cells = [strip_markers(row[column]) if column < len(row) else "" for row in rows]
        if cells and sum(bool(_NUMBER_CELL.match(c)) for c in cells) >= 0.8 * len(cells):
            return column
    return None


# ------------------------------------------------------------------ правила
def _is_chart(plan: SlidePlan) -> bool:
    """Невелика таблиця з числовим стовпцем — поруч стовпчикова діаграма (крок 7)."""
    assert plan.table is not None
    header, rows = plan.table
    return (theme.CHARTS_ENABLED and 3 <= len(rows) <= 6 and len(header) <= 3
            and numeric_column(header, rows) is not None)


def _is_quote(plan: SlidePlan) -> bool:
    if not 1 <= len(plan.items) <= 2 or not plan.items[0].lstrip().startswith(">"):
        return False
    return len(_visible(plan.items[0]).strip("«»\"“”„ ")) <= 300


def _is_steps(plan: SlidePlan) -> bool:
    return len(plan.items) >= 3 and (plan.ordered or bool(_STEPS_TITLE.search(plan.title)))


def _steps_kind(plan: SlidePlan) -> SlideKind:
    short = len(plan.items) <= 4 and all(len(_visible(i)) <= 90 for i in plan.items)
    return "steps_h" if short else "steps_v"


def _is_stats(plan: SlidePlan) -> bool:
    return 2 <= len(plan.items) <= 4 and all(
        len(_visible(i)) <= 140 and stat_of(i) is not None for i in plan.items)


def _is_cards(plan: SlidePlan) -> bool:
    terms = sum(term_definition(i) is not None for i in plan.items)
    return 2 <= len(plan.items) <= 6 and terms * 3 >= 2 * len(plan.items)


def _is_two_column(plan: SlidePlan) -> bool:
    heads = [index for index, item in enumerate(plan.items) if is_subheading(item)]
    if len(heads) != 2 or heads[0] != 0:
        return False
    first, second = heads[1] - 1, len(plan.items) - heads[1] - 1
    return 1 <= first <= 4 and 1 <= second <= 4


def _plain_eligible(kind: SlideKind, plan: SlidePlan) -> bool:
    if kind == "bullets":
        return True
    sizes = [len(_visible(i)) for i in plan.items]
    if kind == "icon_rows":
        return 2 <= len(sizes) <= 4 and max(sizes) <= 160
    if kind == "icon_grid":
        return 3 <= len(sizes) <= 6 and max(sizes) <= 200
    return False


def candidates(plan: SlidePlan) -> list[SlideKind]:
    """Придатні за змістом макети, найкращий першим; `bullets` — завжди останній."""
    if plan.quiz is not None:
        return ["quiz"]
    if plan.table is not None:
        return ["table_chart", "table"] if _is_chart(plan) else ["table"]
    if any(item.startswith(SUB) for item in plan.items):
        # Ієрархію пунктів передають лише тези з відступами.
        return ["bullets"]
    if any(is_subheading(item) for item in plan.items):
        # Підзаголовок — не теза: у рядок чи плитку зі значком він не йде.
        return ["two_column", "bullets"] if _is_two_column(plan) else ["bullets"]
    out: list[SlideKind] = []
    if _is_quote(plan):
        out.append("quote")
    if _is_steps(plan):
        out.append(_steps_kind(plan))
    if _is_stats(plan):
        out.append("stats")
    if _is_cards(plan):
        out.append("cards")
    out += [kind for kind in PLAIN_KINDS if _plain_eligible(kind, plan)]
    return out


# ------------------------------------------------------------- вибір і заміна
def _alternate(kind: SlideKind, plan: SlidePlan) -> SlideKind | None:
    """Альтернатива структурного макета, що повторив би сусіда (A-14); None — тези."""
    if kind == "cards":
        rows: SlideKind = "icon_rows" if len(plan.items) <= 4 else "icon_grid"
        return rows if _plain_eligible(rows, plan) else None
    if kind == "steps_h":
        return "steps_v"
    if kind == "steps_v":
        return "steps_h" if _steps_kind(plan) == "steps_h" else None
    if kind == "stats":
        return "cards"
    return None


def _bullets_after(previous: SlideKind | None) -> SlideKind:
    return "bullets_r" if previous == "bullets" else "bullets"


def choose(plan: SlidePlan, *, previous: SlideKind | None,
           last_plain: SlideKind | None = None) -> SlideKind:
    """Макет слайда з урахуванням сусіда: два однакові поспіль не стоять.

    `previous` — макет попереднього слайда змісту; `last_plain` — останній
    «простий» макет у колоді: коло простих тез іде з наступного після нього.
    """
    if plan.continuation and plan.section_kind is not None:
        return plan.section_kind
    found = candidates(plan)
    primary = found[0]
    if primary in _EXEMPT:
        return primary
    if primary not in PLAIN_KINDS:
        if primary != previous:
            return primary
        alternate = _alternate(primary, plan)
        return alternate if alternate is not None else _bullets_after(previous)
    last = "bullets" if last_plain == "bullets_r" else last_plain
    begin = PLAIN_KINDS.index(last) + 1 if last in PLAIN_KINDS else 0
    for kind in PLAIN_KINDS[begin:] + PLAIN_KINDS[:begin]:
        if kind in found and kind != previous:
            return kind
    return _bullets_after(previous)


# Що брати, коли текст не вміщується в макет навіть на нижньому кеглі.
_CHAIN: dict[str, tuple[SlideKind, ...]] = {
    "cards": ("icon_grid", "bullets"),
    "icon_rows": ("icon_grid", "bullets"),
    "icon_grid": ("bullets",),
    "steps_h": ("steps_v", "bullets"),
    "steps_v": ("bullets",),
    "stats": ("cards", "bullets"),
    "two_column": ("bullets",),
    "quote": ("bullets",),
    "table_chart": ("table",),
}
# Ці макети вміщують будь-що: зайве переходить на «(продовження)».
_ALWAYS_FIT: frozenset[str] = frozenset({"bullets", "bullets_r", "table", "quiz"})


def degrade(kind: SlideKind, *, previous: SlideKind | None,
            fits: Callable[[SlideKind], bool]) -> SlideKind:
    """Перший макет ланцюжка, що вміщує текст і не повторює сусіда.

    Ланцюжок пропускає макет попереднього слайда; якщо лишилися тільки тези,
    а сусід — теж тези, беруться дзеркальні `bullets_r`.
    """
    if kind in _ALWAYS_FIT or fits(kind):
        return kind
    for candidate in _CHAIN.get(kind, ("bullets",)):
        if candidate == previous and candidate not in _EXEMPT:
            continue
        if candidate in _ALWAYS_FIT or fits(candidate):
            return candidate
    return _bullets_after(previous)


# ------------------------------------------------------------------ поділ
def continued(plan: SlidePlan, kind: SlideKind, chunks: Sequence[Sequence[int]]) -> list[SlidePlan]:
    """Розділ → слайди за готовими групами (пунктів, рядків таблиці чи питань).

    Наступні слайди — «(продовження)» з тим самим макетом, маркерами заголовка
    й наскрізною нумерацією (`start`).
    """
    out: list[SlidePlan] = []
    for index, chunk in enumerate(chunks):
        part = replace(plan, items=[], table=None, quiz=None, continuation=index > 0,
                       section_kind=kind, title_markers=list(plan.title_markers))
        if index:
            part.title = f"{plan.title} (продовження)"
        first = chunk[0] if chunk else 0
        if plan.quiz is not None:
            part.quiz = [plan.quiz[i] for i in chunk]
            part.start = plan.start + first
        elif plan.table is not None:
            header, rows = plan.table
            part.table = (header, [rows[i] for i in chunk])
        else:
            part.items = [plan.items[i] for i in chunk]
            part.start = plan.start + sum(not item.startswith(SUB) for item in plan.items[:first])
        out.append(part)
    return out
