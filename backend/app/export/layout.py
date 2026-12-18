"""Вибір макета слайда зі структури Markdown — детерміновано, без моделі.

Мала модель пише зміст: 3–5 тез на слайд, іноді нумерований список, пари
«термін — пояснення», числа, цитату, таблицю чи питання. Макет обирається тут,
за правилами від найконкретнішого до загального (головний — перший, що підійшов):

  1. питання самоперевірки → `quiz`;
  2. таблиця → `table`;
  3. «Головне», «Висновки», «Підсумки» з 2–5 пунктами → висновки (`takeaways`);
  4. цитата `> …` → `quote`;
  5. нумерований список чи «Порядок / Етапи …» → кроки (`steps_h` / `steps_v`);
  6. у кожному пункті число з одиницею → великі числа (`stats`);
  7. одне-два числа з одиницею чи діапазоном серед тез → тези й велике число (`stat_callout`);
  8. «Термін — пояснення» → картки (`cards`);
  9. два підзаголовки з пунктами → дві колонки (`two_column`);
 10. прості тези → по колу `icon_rows → icon_grid → bullets`;
 11. підпункти чи інші підзаголовки → тези (`bullets`).

Рисунок поруч із текстом (`figure_text`) обирає не цей модуль, а рендерер: лише
там, де для процитованої сторінки є придатний рисунок.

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
    "bullets_after",
    "candidates",
    "card_of",
    "choose",
    "continued",
    "continued_title",
    "degrade",
    "family_alternatives",
    "glue_references",
    "is_subheading",
    "is_takeaways",
    "keeps_with_next",
    "numeric_column",
    "stat_of",
    "term_definition",
    "unquote",
]

SlideKind = Literal["bullets", "bullets_r", "icon_rows", "icon_grid", "cards", "steps_h", "steps_v",
                    "stats", "two_column", "quote", "table", "table_chart", "quiz", "takeaways",
                    "stat_callout", "figure_text"]

# Позначка підпункту в рядку плану слайда (символу \x00 у тексті моделі не буває).
SUB = "\x00"
# Найбільше пунктів (тез, кроків) на одному слайді; решта — «(продовження)».
MAX_ITEMS = 6

PLAIN_KINDS: tuple[SlideKind, ...] = ("icon_rows", "icon_grid", "bullets")
# Вигляд цих слайдів задають дані, тож повтор поспіль дозволено.
_EXEMPT: frozenset[str] = frozenset({"quiz", "table", "table_chart", "takeaways"})

_STEPS_TITLE = re.compile(r"порядок|етап|послідовн|алгоритм|кроки|стаді|черговіст", re.IGNORECASE)
# Заголовок слайда висновків (A-6): можна з «:» наприкінці чи в **…**.
_TAKEAWAYS_TITLE = re.compile(r"^\**\s*(?:головне|висновки|підсумки|ключові\s+висновки)\s*:?\s*\**\s*:?$",
                              re.IGNORECASE)
_SUBHEADING = re.compile(r"^\*\*[^*]+\*\*$")
_NUMBER_CELL = re.compile(r"^[-−]?\d+(?:[  ]\d{3})*(?:[.,]\d+)?$")
# Тире й дефіси, якими пишуть діапазон: дефіс, U+2010, U+2011, «–», «—», мінус. Один клас — і для
# пошуку числа, і для посилання, і для шва підпису (AL-C-15).
_DASHES = "\u2010\u2011\u2013\u2014\u2212-"
_DASH = f"[{_DASHES}]"
# Число на слайді «великих чисел». Не частина позначення (Д-30, 2С1, ДСТУ 3008) і не друга половина
# діапазону (число просто після тире чи дефіса): діапазон береться з першого числа. Номери статей,
# сторінок, рисунків, наказів — це посилання (`_REF`), а не показник. Рахується, лише якщо має
# одиницю, відсоток, діапазон або щонайменше дві цифри. Одиниці й словами («30 хвилин»), щоб на
# плитці число не втрачало змісту; складена одиниця — ціла («90 км/год»). Знак, що стоїть просто
# перед числом («±5 %», «+10 °C», «−5», «~5 м»), і весь діапазон зі знаками («−5 – +10 °C», «−5…+10»)
# — частина значення, а не підпису (AQ-5): у підписі він «звисав» би («Допуск ±»).
_SIGN = "[±+~≈−-]"
# Число: одна–три цифри, далі групи тисяч через пробіл чи NBSP, і дробова частина: «15», «1 000»,
# «2,5», «12 500,5». Один опис для `_STAT` і `_STAT_LEAD` (разом з одиницею), щоб межа «від N до» і
# саме число не розходились (AQ-7). Межа діапазону — ще й число без розділювача тисяч («500–1000 м»,
# «від 1000 до 15 км»): саме по собі воно, як рік, показником не стає.
_NUMBER = r"\d{1,3}(?:[ \u00a0]\d{3})*(?:[.,]\d+)?"
_BOUND = rf"(?:{_NUMBER}|\d+(?:[.,]\d+)?)"
_UNIT = (r"\s?(?:%|кілометр(?:ів|и|а)?|метр(?:ів|и|а)?|хвилин[иау]?|годин[иау]?|секунд[иау]?"
         r"|відсотк(?:ів|и|а)|км|мм|см|м|с|хв|год|кг|т|°[CС]?|тис\.?|млн)(?:/[^\W\d_]{1,6})?")
_STAT = re.compile(
    rf"(?<![\w№{_DASHES}])"
    rf"(?P<num>{_SIGN}?{_NUMBER})"
    rf"(?P<range>\s?(?:{_DASH}|…|\.\.\.)\s?{_SIGN}?{_BOUND})?"
    rf"(?P<unit>{_UNIT})?"
    rf"(?![\w{_DASHES}])"
)
# Посилання на джерело: скорочення й номер чи діапазон — «(с. 217–218)», «с. 45», «стор. 12‑13»,
# «pp. 7–9», «п. 45–47», «ст. 12», «рис. 10–12», «табл. 3», «№ 12–13», «розд. 2», «гл. 3», «ч. 2»,
# «с. 12, 15», «п. 4.2.1»; і словом — «на сторінці 45», «page 7». Число з нього — не показник,
# а саме посилання лишається дослівним (MQ-D9, AL-C-15, AL-C-16). «30 с. 12» — це секунди, а не
# сторінка: перед «с.» не стоїть число з однієї–трьох цифр («2020 № 376», «2020 с. 44» — посилання).
_REF_NUMBER = rf"\d+(?:\.\d+)*(?:\s?{_DASH}\s?\d+(?:\.\d+)*)?"
_SECONDS = r"(?<!(?<!\d)\d\s)(?<!(?<!\d)\d\d\s)(?<!(?<!\d)\d\d\d\s)"
_REF = re.compile(
    r"(?<![\w.])"
    rf"(?:(?:сс|стор|стр|pp|p|пп|п|ст|рис|табл|розд|гл|ч|{_SECONDS}с)\.\s?|№\s?"
    r"|(?:сторін(?:ка|ки|ку|ці|ках|ок|кою)|pages?)\s)"
    rf"{_REF_NUMBER}(?:\s?,\s?{_REF_NUMBER}(?![\w%]|\s[^\W\d_]))*",
    re.IGNORECASE,
)
# Джерело в дужках із роком: «(Бойовий статут, 2019)», «(2019)». Рік — не показник (AL-C-16).
# Рік поза такими дужками («у 2023 р.») лишається звичайним числом.
_CITED_YEAR = re.compile(r"\((?:[^()]*,\s?)?(?:1[89]|20)\d{2}(?:,[^()]*)?\)")
# Цитата в лапках лишається дослівною: число з неї великим не стає (MQ-D9).
_QUOTED = re.compile(r"«[^«»]*»|\"[^\"]*\"|“[^“”]*”|„[^„“”]*[“”]")
# Прийменник чи оцінка просто перед числом — частина значення: «до 15 км», «понад 90 %»,
# «від 2 до 3 хв», «від −5 до +10 °C», «від 1 000 до 2 000 м», «від 15 м до 20 м», «(до 15 км)», «≈ 5 м»;
# у підписі вони «звисали» б («Дальність до», «Дальність (до)», «Похибка ≈»).
_STAT_LEAD = re.compile(
    r"(?:^|(?<=[\s(]))(?P<lead>(?:не\s+)?(?:менше|більше)|понад|близько|приблизно|майже|протягом|через"
    rf"|після|від\s+{_SIGN}?{_BOUND}(?:{_UNIT})?\s+до|від|до|за|на|по|зі|із|з|у|в|[±~≈])\s+$",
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


def keeps_with_next(item: str) -> bool:
    """Підзаголовок чи вступ до переліку («…:») не закінчує частину розділу: він переходить на
    наступний слайд разом зі своїм першим пунктом (MQ-D7)."""
    return is_subheading(item) or _visible(item).rstrip().endswith(":")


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


def stat_of(item: str, *, strict: bool = False) -> tuple[str, str] | None:
    """«Дальність до 15 км [2]» → («до 15 км», «Дальність [2]»); інакше None.

    Число шукається в тексті без маркерів [n] і поза `_kept`: маркерами, посиланнями на джерело
    («(с. 217–218)», «п. 45–47», «на сторінці 45»), джерелом із роком у дужках і цитатами (MQ-D9,
    AL-C-15, AL-C-16). Прийменник просто перед числом («до», «понад», «від 2 до»…) іде в значення.
    Підпис — пункт без значення (`_label_around`); якщо без значення речення лишається
    неповним («для гармат —; для БМР…», «має гармат», «Тривалість. 15 гармат»), пункт числом не
    стає (MQ-D10).
    `strict=True` — лише число з одиницею чи діапазоном: рік («у 2022 році») чи
    кількість без одиниці («10 бійців») великим числом не стає.
    """
    text = plain(unquote(item.removeprefix(SUB)))
    clean = strip_markers(text)
    kept = _kept(clean)
    for found in _STAT.finditer(clean):
        if _overlaps(kept, found.start(), found.end()):
            continue
        measured = bool(found.group("unit") or found.group("range"))
        digits = re.sub(r"\D", "", found.group("num"))
        if strict and not measured:
            continue
        if not (measured or len(digits) >= 2):
            continue
        if _RANGE_START.search(clean, 0, found.start()) and _RANGE_END.match(clean, found.end()):
            continue                                    # «від −15 до −20 °C»: значення — увесь діапазон
        lead = _STAT_LEAD.search(clean, 0, found.start())
        if lead and lead.group("lead").lower() == "до" and _RANGE_FROM.search(clean, 0, lead.start("lead")):
            return None                                 # «від N …» без «до M»: діапазон розірвано (AQ-7)
        # Якщо між прийменником і числом стоїть маркер, прийменник лишається в підписі.
        for start in [*([lead.start("lead")] if lead else []), found.start()]:
            value = clean[start:found.end()].strip()
            span = _whole(text, value)
            if span is not None:
                label = _label_around(text, *span, bare=not measured)
                return None if label is None else (value, label)
    return None


def _kept(text: str) -> list[tuple[int, int]]:
    """Проміжки, з яких число не береться і які підпис лишає дослівно: маркери [n], посилання
    на джерело, джерело з роком у дужках і цитати в лапках (MQ-D9, AL-C-15, AL-C-16)."""
    patterns = (MARKER_RE, _REF, _CITED_YEAR, _QUOTED)
    return [m.span() for pattern in patterns for m in pattern.finditer(text)]


def _overlaps(spans: Sequence[tuple[int, int]], start: int, end: int) -> bool:
    return any(a < end and start < b for a, b in spans)


def _whole(text: str, value: str) -> tuple[int, int] | None:
    """Перше входження значення цілими словами й поза `_kept`; такого немає — None."""
    spans = _kept(text)
    start = 0
    while (index := text.find(value, start)) >= 0:
        end = index + len(value)
        whole = not (text[index - 1:index].isalnum() or text[end:end + 1].isalnum())
        if whole and not _overlaps(spans, index, end):
            return index, end
        start = index + 1
    return None


# Перша межа діапазону «від X до Y» — не окреме значення: діапазон береться з другої межі разом із
# прийменником (`_STAT_LEAD`).
_RANGE_START = re.compile(r"(?:^|(?<=[\s(]))від\s+$", re.IGNORECASE)
_RANGE_END = re.compile(rf"\s+до\s+{_SIGN}?\d", re.IGNORECASE)
# «від N» з одиницею чи словом просто перед прийменником «до» значення: «від» лишився б у підписі, а
# діапазон — розірваним («Час від 15 пострілів до 20 хв» у строгому режимі, AQ-7). Такий пункт числом
# не стає.
_RANGE_FROM = re.compile(rf"(?:^|(?<=[\s(]))від\s+{_SIGN}?{_BOUND}(?:\s?[^\W\d_]+\.?)?\s+$", re.IGNORECASE)
# Після значення лише маркери й кінцевий знак: «… 15 км [1].»
_TAIL = re.compile(r"(?:[\s.!?…]|\[\d{1,3}\])*")
# Розділювачі, що «звисають» на краю підпису: «Дальність стрільби — [1]».
_SEPARATORS = " ,;:/" + _DASHES


def _label_around(text: str, start: int, end: int, *, bare: bool) -> str | None:
    """Підпис — пункт без значення `text[start:end]`. Шов чиститься лише на місці значення, тож
    решта пункту, зокрема посилання й цитати, лишається як була. None — без значення речення
    неповне (MQ-D10): тире, двокрапка чи скісна риска перед ним при тексті далі; «;» чи «/»
    одразу після; кінець речення одразу після, а далі ще текст («Тривалість. 15 гармат»);
    число без одиниці, за яким іде слово («має гармат», «на прицілі подається»)."""
    left, right = text[:start].rstrip(), text[end:].lstrip()
    if left.endswith("(") and right.startswith(")"):         # значення — уся дужка: «Дальність (до 15 км)»
        left, right = left[:-1].rstrip(), right[1:].lstrip()
    if left.endswith(("±", "+", "~", "≈")):                  # знак без числа звисав би: «Допуск ±» (AQ-5)
        return None
    if _TAIL.fullmatch(right):
        left = left.rstrip(_SEPARATORS)
        label = f"{left} {right}" if left and right.startswith("[") else left + right
    elif (bare and right[0].isalpha()) or right[0] in ";/.!?…":
        return None
    elif not left:
        label = right.lstrip(_SEPARATORS)
    elif left[-1] in ":/" + _DASHES:
        return None
    else:
        label = left + right if right[0] in ",:)" or left.endswith("(") else f"{left} {right}"
    # Підпис, що починається посиланням, лишається як є: «стор.» не стає «Стор.».
    return label if _REF.match(label) else label[:1].upper() + label[1:]


def glue_references(text: str) -> str:
    """Посилання на джерело — одним словом для переносу: пробіли в ньому нерозривні, тож «(с. 217»
    не рветься після «с.» (MQ-D11). Видимі знаки ті самі."""
    return _REF.sub(lambda m: re.sub(r"\s", "\u00a0", m.group()), text)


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


def is_takeaways(plan: SlidePlan) -> bool:
    """«Головне» з 2–5 пунктами; підпункт стає окремим рядком — висновки пласкі (AL-P-23)."""
    return bool(_TAKEAWAYS_TITLE.match(plan.title.strip())) and 2 <= len(plan.items) <= 5


def _is_stat_callout(plan: SlidePlan) -> bool:
    """3–6 тез, з яких рівно одна-дві мають число з одиницею чи діапазоном (AL-P-12)."""
    if not 3 <= len(plan.items) <= 6:
        return False
    found = sum(stat_of(item, strict=True) is not None for item in plan.items)
    return 1 <= found <= 2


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
    if is_takeaways(plan):
        # Раніше за підпункти й підзаголовки: «Головне» з підпунктом — однаково висновки.
        return ["takeaways"]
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
    elif _is_stat_callout(plan):
        out.append("stat_callout")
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
    if kind == "stat_callout":
        return "icon_rows" if _plain_eligible("icon_rows", plan) else None
    return None


def bullets_after(previous: SlideKind | None) -> SlideKind:
    """Тези, що не повторюють сусіда: після `bullets` — дзеркальні `bullets_r`."""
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
        return alternate if alternate is not None else bullets_after(previous)
    last = "bullets" if last_plain == "bullets_r" else last_plain
    begin = PLAIN_KINDS.index(last) + 1 if last in PLAIN_KINDS else 0
    for kind in PLAIN_KINDS[begin:] + PLAIN_KINDS[:begin]:
        if kind in found and kind != previous:
            return kind
    return bullets_after(previous)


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
    "stat_callout": ("bullets",),
    "figure_text": ("bullets",),
    "takeaways": ("bullets",),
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
    return bullets_after(previous)


def family_alternatives(kind: SlideKind, plan: SlidePlan) -> list[SlideKind]:
    """Чим замінити розріджений слайд, не змінюючи його форми (R3-1).

    Кроки лишаються кроками (`steps_h` ↔ `steps_v`), числа можуть стати картками
    (значення — заголовок картки), а прості тези йдуть по колу простих макетів.
    Фіксовані форми — картки, цитата, висновки, дві колонки, число з тезами,
    таблиця, вікторина, рисунок — не замінюються: такий слайд позначається
    `sparse_unavoidable`. Прості тези беруть лише макет, придатний за змістом
    (`candidates`): тези з підпунктами чи підзаголовками й записи таблиці лишаються
    тезами, бо рядки й плитки зі значками ієрархії не передають.
    """
    if kind == "steps_h":
        return ["steps_v"]
    if kind == "steps_v":
        return ["steps_h"] if _steps_kind(plan) == "steps_h" else []
    if kind == "stats":
        return ["cards"]
    if kind in (*PLAIN_KINDS, "bullets_r"):
        own = "bullets" if kind == "bullets_r" else kind
        begin = PLAIN_KINDS.index(own) + 1
        rotation = PLAIN_KINDS[begin:] + PLAIN_KINDS[:begin]
        allowed = candidates(plan)
        return [k for k in rotation if k != own and k in allowed]
    return []


# ------------------------------------------------------------------ поділ
def continued_title(title: str) -> str:
    """Заголовок слайда-продовження: «… (продовження)». Заголовок, що вже закінчується дужкою,
    продовжує її: «… (приклади, продовження)», без другої пари дужок (MQ-D3)."""
    stripped = title.rstrip()
    if stripped.endswith(")") and "(" in stripped:
        return f"{stripped[:-1]}, продовження)"
    return f"{title} (продовження)"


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
            part.title = continued_title(plan.title)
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
