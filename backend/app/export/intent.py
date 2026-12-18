"""Розпізнати прохання «зроби презентацію / документ / таблицю».

ЧОМУ ПРАВИЛАМИ, А НЕ ВИКЛИКОМ ІНСТРУМЕНТІВ МОДЕЛІ
Перевірено 23.11.2026 на живій Gemma 4 E4B: інструменти (tool calling) вона
викликає правильно. Але маршрутизація моделлю коштує ~500 токенів схеми в
КОЖНОМУ запиті, недоступна заглушці й CI без моделі, а її помилку не видно:
відповідь просто приходить текстом. Прохання про файл має сталу форму —
дієслово-наказ і назва формату («склади таблицю», «зроби презентацію»,
«збережи у Word»), тож правило миттєве, детерміноване й перевіряється тестом.

Ціни помилок різні, і правила під них підібрані. Зайве спрацювання коштує
мало: викладач однаково бачить зміст у чаті, просто з файлом поруч. Тому
досить наказу з назвою формату. А от питання «Як скласти таблицю поправок?»
файлом ставати не мусить — інфінітив у питальному реченні не є проханням.

ЩО ПОВЕРТАЄТЬСЯ
Формат і ТЕМА — те, що шукати в матеріалах. Командні слова з теми прибрано:
«зроби презентацію на 5 слайдів» у пошуковому запиті лише шуміло б у BM25.
Порожня тема («зроби з цього презентацію») означає «тема попереднього
питання» — її підставляє чат, бо лише він знає історію.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "FORMATS",
    "MAX_SLIDES",
    "MIN_SLIDES",
    "DocumentFormat",
    "DocumentRequest",
    "SlideTarget",
    "detect_document_request",
]

DocumentFormat = Literal["pptx", "docx", "xlsx"]
FORMATS: tuple[DocumentFormat, ...] = ("pptx", "docx", "xlsx")

# Межі кількості слайдів. Верхня — від вікна моделі: 8K контексту мінус
# джерела лишають ~2,5 тис. токенів на вивід, тобто ~12 слайдів по 4 тези.
MIN_SLIDES = 2
MAX_SLIDES = 12


@dataclass(frozen=True, slots=True)
class SlideTarget:
    """Скільки слайдів назвав викладач: межі [lo, hi] у межах MIN_SLIDES…MAX_SLIDES.

    «на 4 слайди» → [4, 4]; «5–7» → [5, 7]; «не більше 6» → [2, 6]; «не менше 5» → [5, 12];
    «приблизно 6» → [5, 7]; «не менше 5 і не більше 8» → [5, 8]. `asked` — число, як його
    написали, до обмеження межами: за ним картка файлу пояснює, чому вийшло 12, а не 40 чи 100.
    `open_hi` — лише нижня межа («не менше 5», «щонайменше 5», «at least 5»): верхню викладач не
    називав. У `stats` не зберігається — рендерові й картці вона не потрібна, лише промптові
    (`count.prompt_sections`).
    """

    lo: int
    hi: int
    asked: int
    open_hi: bool = False


@dataclass(frozen=True, slots=True)
class DocumentRequest:
    format: DocumentFormat
    # Що шукати в матеріалах. "" — тема не названа («зроби з цього таблицю»).
    topic: str
    # Скільки слайдів назвав викладач; None — на розсуд моделі (5–7).
    slides: SlideTarget | None = None
    # Просили саме ТАБЛИЦЮ. Для xlsx це завжди так; для docx — «таблицю у
    # Word»: документ, головне в якому таблиця, а не розділи з абзацами.
    table: bool = False


# ------------------------------------------------------------------ словник
_W = r"[\w'-]"   # символ слова разом з апострофом і дефісом («п'ять», «план-конспект»)

# Накази (і майбутній час «зробиш?» як ввічливе прохання).
_IMPERATIVES = (
    "зроби", "зробіть", "зробиш", "створи", "створіть", "створиш",
    "склади", "складіть", "складеш", "сформуй", "сформуйте", "сформуєш",
    "підготуй", "підготуйте", "підготуєш", "згенеруй", "згенеруйте",
    "оформи", "оформіть", "оформиш", "експортуй", "експортуйте",
    "збережи", "збережіть", "перетвори", "перетворіть", "переведи", "переведіть",
    "конвертуй", "конвертуйте", "напиши", "напишіть", "розроби", "розробіть",
    "виведи", "виведіть", "запиши", "запишіть", "упорядкуй", "систематизуй",
)
_INFINITIVES = (
    "зробити", "створити", "скласти", "сформувати", "підготувати", "згенерувати",
    "оформити", "експортувати", "зберегти", "перетворити", "перевести",
    "конвертувати", "написати", "розробити", "вивести", "записати",
)
# Слова, після яких інфінітив стає проханням: «можеш скласти таблицю?».
_MODALS = (
    "можеш", "можете", "зможеш", "зможете", "прошу", "просимо", "треба", "потрібно",
    "необхідно", "хочу", "хочемо", "хотів би", "хотіла б", "допоможи", "допоможіть",
    "можна", "варто", "слід",
)
# «Потрібна презентація про …» — прохання без дієслова.
_NEEDS = r"потрібн[аеоийі]|потрібен|необхідн[аеоийі]"

# Питальне речення — не прохання, навіть з інфінітивом після «можна».
_QUESTION_START = re.compile(
    r"^\s*(?:як|яким\s+чином|що|чому|навіщо|коли|де|куди|звідки|хто|який|яка|яке|які|"
    r"якого|якої|яких|скільки|чим|чи|в\s+чому|у\s+чому|для\s+чого)(?![\w'-])",
    re.IGNORECASE,
)
# …крім звертання до самого асистента: «Чи можеш скласти таблицю?» — прохання,
# а «Чи можна скласти таблицю без …?» — питання про можливість.
_ASKS_ASSISTANT = re.compile(r"^\s*чи\s+(?:можеш|можете|зможеш|зможете)(?![\w'-])", re.IGNORECASE)

# Назви форматів-ПРЕДМЕТІВ (те, що просять створити).
# Правопис — поблажливий: «ПРИЗЕНТАЦІЮ», «презинтація», «презентацию» — живі
# написання викладачів (перше — з першого ж прохання в застосунку, 23.11.2026,
# і тоді воно мовчки стало звичайною відповіддю без файлу).
_NOUNS: tuple[tuple[DocumentFormat, str], ...] = (
    ("pptx", r"пр[еиі]з[еиі]нтац[іи](?:я|ю|ї|єю|и)|слайд(?:и|ів|ами)?"),
    ("xlsx", r"(?:електронн\w*\s+)?таблиц(?:я|ю|і|ею|у)"),
    ("docx", r"документ(?:а|і|ом)?|конспект(?:а|у|ом)?(?:\s+(?:заняття|уроку|лекції|семінару))?"
             r"|план(?:-конспект)?\s+(?:заняття|уроку|лекції|семінару)|реферат(?:у)?"
             r"|доповід(?:ь|і)|довідк(?:а|у|и)|пам'ятк(?:а|у|и)|методичк(?:а|у|и)"
             r"|методичн\w*\s+(?:розробк|рекомендаці)\w*"),
)
# Назви ПРОГРАМ мають пріоритет: «зроби таблицю у Word» — це документ Word.
_APPS: tuple[tuple[DocumentFormat, str], ...] = (
    ("pptx", r"power\s*point|павер\s*поінт\w*|пауер\s*поінт\w*|pptx"),
    ("xlsx", r"excel|ексел\w*|ексель|xlsx"),
    ("docx", r"word|ворд\w*|docx"),
)
# Прикметники перед назвою формату («коротку презентацію») — частина команди,
# а не теми.
_ADJECTIVES = (
    r"(?:(?:коротк|стисл|детальн|докладн|невелик|прост|повн|загальн|навчальн|окрем|"
    r"гарн|зручн|підсумков|порівняльн|зведен|нов|електронн)\w*\s+){0,2}"
)
# Прийменник перед назвою формату робить її ДЖЕРЕЛОМ чи темою, а не
# предметом: «зроби висновок з таблиці», «конспект про документ».
_NOT_OBJECT = {"з", "із", "зі", "від", "до", "про", "по", "щодо", "для", "без", "після"}

# Скільки слів після наказу шукаємо назву формату. Вісім покривають
# «Зроби, будь ласка, для курсантів другого курсу коротку презентацію».
_WINDOW_WORDS = 8

_NUMBER_WORDS = {
    "два": 2, "дві": 2, "три": 3, "чотири": 4, "п'ять": 5, "шість": 6, "сім": 7,
    "вісім": 8, "дев'ять": 9, "десять": 10, "одинадцять": 11, "дванадцять": 12,
}
_NUMBER = r"(?:\d{1,3}(?:\s*[-–—]\s*\d{1,3})?|" + "|".join(_NUMBER_WORDS) + r")"
_SLIDES_COUNT = re.compile(
    rf"(?:(?:на|з|із|зі|у|в)\s+)?({_NUMBER})\s+слайд\w*", re.IGNORECASE,
)


# Слова, що відсилають до попереднього ходу, а не називають тему.
_DEICTIC = {
    "з", "із", "зі", "у", "в", "на", "це", "цього", "цієї", "цю", "ця", "цей", "цим", "цими",
    "оце", "оцього", "того", "те", "та", "ту", "усе", "все", "всього", "усього", "її", "його",
    "їх", "неї", "нього", "них", "відповідь", "відповіді", "відповіддю", "попередню",
    "попередньої", "останню", "останньої", "вище", "вищенаведене", "вищенаведеного",
    "наведене", "наведеного", "мені", "нам", "для", "мене", "нас", "будь", "ласка",
    "тему", "теми", "свою", "свого", "мою", "моєї", "текст", "тексту", "матеріал",
    "матеріалу", "відповідно", "також", "ще", "раз", "один", "формат", "форматі",
    "вигляді", "файл", "файлі", "файлом", "файлу", "як", "і", "й", "а", "але",
    "тепер", "зараз", "знову", "заново", "теж", "так", "само",
}

_TOPIC_MARKERS = re.compile(
    r"(?:на\s+тему|за\s+темою|по\s+темі|з\s+теми|тема)\s*[:—–-]?\s*", re.IGNORECASE,
)
_LEADING_CONNECTORS = re.compile(
    r"^(?:\s|[,.:;—–\-«»\"“”„']|про(?![\w'-])|щодо(?![\w'-])|стосовно(?![\w'-])|"
    r"відносно(?![\w'-])|по(?![\w'-])|з\s+питання(?![\w'-])|будь\s+ласка|будь-ласка|"
    # Адресат — не тема: «конспект для курсантів про …» шукає «…».
    r"для\s+(?:курсант|студент|слухач|учн|викладач|офіцер|сержант|солдат|військовослужбовц)\w*"
    r"(?:\s+\d+(?:-?го)?\s+курсу)?(?![\w'-]))+",
    re.IGNORECASE,
)
_POLITE = re.compile(r"будь[\s-]+ласка|(?<![\w'-])(?:мені|нам)(?![\w'-])", re.IGNORECASE)
_QUOTES = str.maketrans({c: " " for c in "«»\"“”„"})
_APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'", "`": "'", "‘": "'"})
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def _alternation(words: tuple[str, ...]) -> str:
    # Довші першими: «хотів би» не має програвати «хочу».
    return "|".join(
        re.escape(w).replace("\\ ", " ").replace(" ", r"\s+")
        for w in sorted(words, key=len, reverse=True)
    )


_IMPERATIVE_RE = re.compile(
    rf"(?<![\w'-])(?<!не\s)({_alternation(_IMPERATIVES)})(?![\w'-])", re.IGNORECASE,
)
_MODAL_RE = re.compile(
    rf"(?<![\w'-])(?:{_alternation(_MODALS)})\s+(?:{_W}+\s+){{0,2}}?"
    rf"({_alternation(_INFINITIVES)})(?![\w'-])",
    re.IGNORECASE,
)
_NEEDS_RE = re.compile(rf"(?<![\w'-])(?:{_NEEDS})(?![\w'-])", re.IGNORECASE)


def _bounded(pattern: str) -> str:
    return rf"(?<![\w'-])(?:{pattern})(?![\w'-])"


_NOUN_RES = [(fmt, re.compile(_bounded(p), re.IGNORECASE)) for fmt, p in _NOUNS]
_APP_RES = [(fmt, re.compile(_bounded(p), re.IGNORECASE)) for fmt, p in _APPS]
_TABLE_NOUN_RE = re.compile(dict(_NOUNS)["xlsx"], re.IGNORECASE)
# Те, що стоїть ПЕРЕД назвою формату й належить команді, а не темі:
# «у вигляді таблиці», «у форматі Word», «коротку презентацію», «10 слайдів».
_FORMAT_PREFIX_RE = re.compile(
    r"(?:(?<![\w'-])(?:у|в|як)\s+(?:(?:форматі|вигляді|файл\w*)\s+)?)?"
    # «файл презентації» — «файл» теж частина команди.
    + r"(?:(?<![\w'-])файл\w*\s+)?"
    + rf"(?:{_NUMBER}\s+)?" + _ADJECTIVES + rf"(?:{_NUMBER}\s+)?$",
    re.IGNORECASE,
)
# Назви програм у темі не бувають ніколи — їх вирізаємо всюди.
_APP_PHRASE_RE = re.compile(
    r"(?<![\w'-])(?:(?:у|в|як)\s+(?:(?:форматі|вигляді|файл\w*)\s+)?)?(?:"
    + "|".join(p for _, p in _APPS) + r")(?![\w'-])",
    re.IGNORECASE,
)


# ------------------------------------------------------- кількість слайдів
# Число рахується, лише якщо стоїть ПЕРЕД «слайд…» (впритул чи через один прикметник:
# «на 5 коротких слайдів») або всередині складного прикметника («п'ятислайдову»). Після
# «слайд…» число — це номер слайда («слайд 3», «на слайді 3»), а «3-й слайд», «третій
# слайд», «4 питання», «з 3 розділів» кількістю слайдів не є.
def _cardinal_forms() -> dict[str, int]:
    """Числівники 1–20 у всіх відмінках і родах."""
    forms: dict[str, int] = {}
    irregular = {
        1: "один одна одне одного одному одним одну однієї одній одною",
        2: "два дві двох двом двома",
        3: "три трьох трьом трьома",
        4: "чотири чотирьох чотирьом чотирма",
        6: "шість шести шістьох шістьом шістьма шістьома",
        7: "сім семи сімох сімом сьома сімома",
        8: "вісім восьми вісьмох вісьмом вісьмома восьма",
    }
    for value, words in irregular.items():
        forms.update(dict.fromkeys(words.split(), value))
    stems = {5: "п'ят", 9: "дев'ят", 10: "десят", 11: "одинадцят", 12: "дванадцят", 13: "тринадцят",
             14: "чотирнадцят", 15: "п'ятнадцят", 16: "шістнадцят", 17: "сімнадцят", 18: "вісімнадцят",
             19: "дев'ятнадцят", 20: "двадцят"}
    for value, stem in stems.items():
        forms.update(dict.fromkeys((f"{stem}ь", f"{stem}и", f"{stem}ьох", f"{stem}ьом", f"{stem}ьма",
                                    f"{stem}ьома"), value))
    return forms


_CARDINALS = _cardinal_forms()
# Перша частина складного прикметника: «п'ятислайдову», «двослайдова».
_COMPOUND_STEMS = {
    "одно": 1, "дво": 2, "три": 3, "чотири": 4, "п'яти": 5, "шести": 6, "семи": 7, "восьми": 8,
    "дев'яти": 9, "десяти": 10, "одинадцяти": 11, "дванадцяти": 12, "тринадцяти": 13,
    "чотирнадцяти": 14, "п'ятнадцяти": 15, "шістнадцяти": 16, "сімнадцяти": 17, "вісімнадцяти": 18,
    "дев'ятнадцяти": 19, "двадцяти": 20,
}
_ENGLISH = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}
# До трьох цифр: «на 100 слайдів» — теж названа кількість (ціль 12 і пояснення в картці), а не тиша.
_UK_NUM = rf"(?:\d{{1,3}}|{_alternation(tuple(_CARDINALS))})(?![\w'])"
_EN_NUM = rf"(?:\d{{1,3}}|{_alternation(tuple(_ENGLISH))})(?![\w'])"
# Один прикметник між числом і «слайд…»: «5 коротких слайдів», «4 нові слайди».
_ONE_ADJECTIVE = r"(?:[^\W\d_]+(?:их|іх|і|ий|ій|ого|ому|ими|им)\s+)?"
# «на 3 слайді», «слайду», «слайдом» — однина, тобто номер слайда, а не їх кількість.
_UK_SLIDES = r"(?P<noun>слайд(?:и|ів|а|ах|ами)?)(?![\w'-])"
_EN_SLIDES = r"(?P<noun>slides?)(?![\w'-])"
_START = r"(?<![\w'\-–—])"
_PREPOSITION = r"(?:(?<![\w'-])(?:на|з|із|зі|у|в|по|for|with|in)\s+)?"
_RANGE_SEP_UK = r"(?:\s*[-–—]\s*|\s+(?:до|або|чи)\s+)"
_RANGE_SEP_EN = r"(?:\s*[-–—]\s*|\s+(?:to|or)\s+)"
_AT_MOST_UK = r"не\s+більше(?:\s+(?:ніж|за))?|не\s+більш\s+як|не\s+понад|щонайбільше|максимум|до"
_AT_LEAST_UK = r"не\s+менше(?:\s+(?:ніж|за))?|не\s+менш\s+як|щонайменше|мінімум|принаймні|від"
_ABOUT_UK = r"приблизно|близько|орієнтовно|десь|[~≈]"
# «максимум на 6 слайдів», «щонайменше з 5 слайдів».
_INNER = r"(?:(?:на|з|із|у|в)\s+)?"
_AT_MOST_EN = r"up\s+to|at\s+most|no\s+more\s+than|max(?:imum)?(?:\s+of)?"
_AT_LEAST_EN = r"at\s+least|no\s+(?:fewer|less)\s+than|min(?:imum)?(?:\s+of)?"
_ABOUT_EN = r"about|around|approximately|roughly|~"

_CountKind = Literal["exact", "range", "at_most", "at_least", "about"]


def _count_re(body: str) -> re.Pattern[str]:
    return re.compile(_PREPOSITION + body, re.IGNORECASE)


_WORD_START = r"(?<![\w'-])"
_UK_TAIL = rf"\s+{_ONE_ADJECTIVE}{_UK_SLIDES}"
_EN_TAIL = rf"\s+{_EN_SLIDES}"
_COMPOUND = _alternation(tuple(_COMPOUND_STEMS))

_COUNT_RES: tuple[tuple[_CountKind, re.Pattern[str]], ...] = (
    ("range", _count_re(rf"{_START}(?:від\s+)?(?P<a>{_UK_NUM}){_RANGE_SEP_UK}(?P<b>{_UK_NUM}){_UK_TAIL}")),
    ("at_most", _count_re(rf"{_WORD_START}(?:{_AT_MOST_UK})\s+{_INNER}(?P<a>{_UK_NUM}){_UK_TAIL}")),
    ("at_least", _count_re(rf"{_WORD_START}(?:{_AT_LEAST_UK})\s+{_INNER}(?P<a>{_UK_NUM}){_UK_TAIL}")),
    ("about", _count_re(rf"{_WORD_START}(?:{_ABOUT_UK})\s*{_INNER}(?P<a>{_UK_NUM}){_UK_TAIL}")),
    ("exact", _count_re(rf"{_START}(?P<a>{_UK_NUM}){_UK_TAIL}")),
    ("exact", _count_re(rf"{_WORD_START}(?:(?P<a>\d{{1,3}})\s*[-–]\s*|(?P<stem>{_COMPOUND}))слайдов\w*")),
    ("range", _count_re(rf"{_START}(?P<a>{_EN_NUM}){_RANGE_SEP_EN}(?P<b>{_EN_NUM}){_EN_TAIL}")),
    ("at_most", _count_re(rf"{_WORD_START}(?:{_AT_MOST_EN})\s+(?P<a>{_EN_NUM}){_EN_TAIL}")),
    ("at_least", _count_re(rf"{_WORD_START}(?:{_AT_LEAST_EN})\s+(?P<a>{_EN_NUM}){_EN_TAIL}")),
    ("about", _count_re(rf"{_WORD_START}(?:{_ABOUT_EN})\s*(?P<a>{_EN_NUM}){_EN_TAIL}")),
    ("exact", _count_re(rf"{_START}(?P<a>{_EN_NUM}){_EN_TAIL}")),
    ("exact", _count_re(rf"{_START}(?P<a>{_EN_NUM})-slide(?![\w'-])")),
)

# Друга межа без «слайд…» (R4-7.4): «не менше 5 слайдів, але до 8», «не менше 5 і не більше 8 слайдів».
# Після її числа — «слайд…», розділовий знак, що закінчує число, тире з пробілами, сполучник, початок
# теми («… до 8 про КСП») або кінець тексту. Інший іменник («до 3 питань», «до 8 години»), час, дата
# чи дріб («до 8:30», «до 8.30», «до 8-го», «до 8,5 км») — ні, тоді це не кількість слайдів (SC-C-11, 15).
_TOPIC_START = r"про|щодо|стосовно|на\s+тему|з\s+теми|за\s+темою"
_BOUND_END = (rf"(?=\s*(?:[;!?)…]|[,.:](?!\d)|$)|\s+[—–-]\s|\s+(?:але|і|й|та|а|{_TOPIC_START})(?![\w'-])"
              rf"|{_UK_TAIL})")
_BARE_BOUND = {
    "at_most": re.compile(rf"{_WORD_START}(?:{_AT_MOST_UK})\s+{_INNER}(?P<a>{_UK_NUM}){_BOUND_END}",
                          re.IGNORECASE),
    "at_least": re.compile(rf"{_WORD_START}(?:{_AT_LEAST_UK})\s+{_INNER}(?P<a>{_UK_NUM}){_BOUND_END}",
                           re.IGNORECASE),
}
# Дві межі — в одному реченні й не далі ніж за шість слів одна від одної.
_BOUNDS_GAP_WORDS = 6
# Сполучник перед другою межею — частина фрази кількості, а не теми: «…, але до 8», «… і не більше 8».
_BOUNDS_JOINER = re.compile(r"(?:\s*(?:[,;]|\s[—–-]))?\s*(?:(?<![\w'-])(?:але|і|й|та|а)\s+)?$", re.IGNORECASE)

# ------------------------------------------------------------------ розбір
def detect_document_request(message: str) -> DocumentRequest | None:
    """Прохання про файл або None, якщо це звичайне питання."""
    text = (message or "").translate(_APOSTROPHES)
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()]
    for index, sentence in enumerate(sentences):
        hit = _match(sentence)
        if hit is None:
            continue
        fmt, trigger_end, span = hit
        topic = _topic(sentence, trigger_end, span)
        if not topic:
            # «Що таке СОБ? Зроби про це презентацію.» — тема в сусідньому реченні.
            others = [s for j, s in enumerate(sentences) if j != index and _match(s) is None]
            topic = _clean_topic(" ".join(others))
        slides = _slides(text) if fmt == "pptx" else None
        named = sentence[trigger_end:][span[0]:span[1]]
        table = fmt == "xlsx" or (fmt == "docx" and bool(_TABLE_NOUN_RE.fullmatch(named)))
        return DocumentRequest(format=fmt, topic=topic, slides=slides, table=table)
    return None


_Span = tuple[int, int]
# Фраза кількості: початок, кінець, ціль і шматки, які вирізаються з теми.
_CountHit = tuple[int, int, SlideTarget, tuple[_Span, ...]]


def _match(sentence: str) -> tuple[DocumentFormat, int, _Span] | None:
    """(формат, кінець тригера, межі назви формату в хвості) — якщо речення
    просить файл."""
    triggers: list[re.Match[str]] = list(_IMPERATIVE_RE.finditer(sentence))
    if _ASKS_ASSISTANT.search(sentence) or not _QUESTION_START.search(sentence):
        triggers += list(_MODAL_RE.finditer(sentence))
        triggers += list(_NEEDS_RE.finditer(sentence))
    for trigger in sorted(triggers, key=lambda m: m.start()):
        tail = sentence[trigger.end():]
        noun = _object_format(tail)
        app = _app_format(tail)
        if app is not None:
            # Програма визначає формат, але вирізати з теми треба й предмет:
            # «склади таблицю у Word» — тема без «таблицю».
            return app[0], trigger.end(), noun[1] if noun is not None else app[1]
        if noun is not None:
            return noun[0], trigger.end(), noun[1]
    return None


def _app_format(tail: str) -> tuple[DocumentFormat, _Span] | None:
    """Назва програми будь-де після наказу: «склади список … в Excel»."""
    found = [(m.start(), m.end(), fmt) for fmt, rx in _APP_RES for m in rx.finditer(tail)]
    if not found:
        return None
    start, end, fmt = min(found)
    return fmt, (start, end)


def _object_format(tail: str) -> tuple[DocumentFormat, _Span] | None:
    """Перша назва формату-предмета у вікні з кількох слів після наказу."""
    window = _first_words(tail, _WINDOW_WORDS)
    found: list[tuple[int, int, DocumentFormat]] = []
    for fmt, rx in _NOUN_RES:
        for m in rx.finditer(window):
            before = window[: m.start()].split()
            if before and before[-1].strip(",.:;—–-«»\"").lower() in _NOT_OBJECT:
                continue
            found.append((m.start(), m.end(), fmt))
    if not found:
        return None
    start, end, fmt = min(found)
    return fmt, (start, end)


def _first_words(text: str, count: int) -> str:
    matches = list(re.finditer(rf"{_W}+", text))
    if len(matches) <= count:
        return text
    return text[: matches[count - 1].end()]


def _topic(sentence: str, trigger_end: int, span: _Span) -> str:
    # Усе, що до тригера, — звертання й увічливість («Будь ласка, зроби …»),
    # а не тема: тема йде ПІСЛЯ наказу. Назву формату вирізаємо лише ту, що
    # визначила формат: «конспект про таблиці стрільби» мусить шукати таблиці.
    rest = sentence[trigger_end:]
    hits = _count_spans(rest)
    for start, end in (piece for hit in hits for piece in hit[3]):
        # «зроби не більше 6 слайдів»: назва формату («слайдів») — у фразі кількості, і
        # вирізається вся фраза, а не лише назва з числом.
        if start < span[1] and span[0] < end:
            span = (min(span[0], start), max(span[1], end))
    # Дві межі вирізаємо одразу, поки обидві на місці: без першої («зроби не менше 5 слайдів» іде
    # разом із назвою формату) друга («…, але до 8») вже не впізнається (SC-C-14).
    rest = _blank(rest, (piece for hit in hits if len(hit[3]) > 1 for piece in hit[3]))
    head = _FORMAT_PREFIX_RE.sub("", rest[: span[0]])
    rest = f"{head} {rest[span[1]:]}"
    rest = _APP_PHRASE_RE.sub(" ", rest)
    rest = _strip_counts(rest)
    rest = _SLIDES_COUNT.sub(" ", rest)
    return _clean_topic(rest)


def _clean_topic(raw: str) -> str:
    text = raw.translate(_APOSTROPHES)
    found = list(_TOPIC_MARKERS.finditer(text))
    if found:
        # «конспект для курсантів на тему «Вогнева позиція»» — тема після маркера.
        text = text[found[-1].end():]
    text = _POLITE.sub(" ", text)
    text = text.translate(_QUOTES)
    text = _LEADING_CONNECTORS.sub("", text)
    text = re.sub(r"\s+", " ", text).strip(" ,.;:!?—–-")
    meaningful = [
        w for w in re.findall(rf"{_W}+", text)
        # Абревіатура з двох літер — теж тема: «ВП», «БК».
        if (w.lower() not in _DEICTIC and len(w.strip("'-")) >= 3) or (len(w) >= 2 and w.isupper())
    ]
    return text if meaningful else ""


def _slides(text: str) -> SlideTarget | None:
    """Перша за порядком фраза кількості; за однакового початку — довша («від 5 до 7»)."""
    found = _count_spans(text)
    if not found:
        return None
    return min(found, key=lambda hit: (hit[0], hit[0] - hit[1]))[2]


def _count_spans(text: str) -> list[_CountHit]:
    found: list[_CountHit] = []
    for kind, pattern in _COUNT_RES:
        for m in pattern.finditer(text):
            target = _target(kind, m)
            if target is not None:
                found.append((m.start(), m.end(), target, ((m.start(), m.end()),)))
                if kind in ("at_most", "at_least"):
                    found += _both_bounds(text, kind, m.start(), m.end(), target.asked)
    return found


def _both_bounds(text: str, kind: _CountKind, start: int, end: int, number: int) -> list[_CountHit]:
    """Нижня й верхня межі разом (R4-7.4): «не менше 5 слайдів, але до 8» → [5, 8]. Друга межа —
    протилежного виду, у тому самому реченні, не далі ніж за `_BOUNDS_GAP_WORDS` слів. Шматки — самі
    межі: тема між ними («не менше 5 слайдів про КСП, але до 8») лишається темою (SC-C-14)."""
    other = _BARE_BOUND["at_least" if kind == "at_most" else "at_most"]
    found: list[_CountHit] = []
    for m in other.finditer(text):
        if m.start() < end and start < m.end():
            continue
        between = text[end:m.start()] if m.start() >= end else text[m.end():start]
        if re.search(r"[.!?\n]", between) or len(re.findall(rf"{_W}+", between)) > _BOUNDS_GAP_WORDS:
            continue
        low, high = sorted((number, _number(m.group("a"))))
        first, second = sorted(((start, end), (m.start(), m.end())))
        joiner = _BOUNDS_JOINER.search(text, first[1], second[0])
        if joiner is not None:
            second = (joiner.start(), second[1])
        found.append((first[0], second[1], SlideTarget(_clamp(low), _clamp(high), high), (first, second)))
    return found


def _clamp(value: int) -> int:
    """Межі MIN_SLIDES…MAX_SLIDES; `asked` лишається як написали."""
    return max(MIN_SLIDES, min(MAX_SLIDES, value))


def _strip_counts(text: str) -> str:
    """Тема без фраз кількості разом із прийменником: «на 4 слайди», «не більше 6 слайдів»."""
    out, last = [], 0
    pieces = [piece for hit in _count_spans(text) for piece in hit[3]]
    # За однакового початку — довший шматок: «…, але не більше 8 слайдів», а не «…, але не більше 8».
    for start, end in sorted(pieces, key=lambda piece: (piece[0], -piece[1])):
        if start < last:
            continue
        out.append(text[last:start])
        out.append(" ")
        last = end
    out.append(text[last:])
    return "".join(out)


def _blank(text: str, pieces: Iterable[_Span]) -> str:
    """Шматки → пробіли тієї самої довжини: позиції решти тексту не зсуваються."""
    chars = list(text)
    for start, end in pieces:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


def _number(raw: str) -> int:
    word = raw.lower()
    if word.isdigit():
        return int(word)
    return _CARDINALS.get(word) or _ENGLISH.get(word) or _COMPOUND_STEMS[word]


def _target(kind: _CountKind, m: re.Match[str]) -> SlideTarget | None:
    groups = m.groupdict()
    first = _number(groups.get("a") or groups["stem"])
    noun = (groups.get("noun") or "").lower()
    if noun in ("слайд", "slide") and (first % 10 != 1 or first % 100 == 11):
        # «3 слайд» — номер слайда; кількість в однині — лише 1, 21…: «1 слайд», «one slide».
        return None
    if kind == "range":
        low, high = sorted((first, _number(groups["b"])))
        return SlideTarget(_clamp(low), _clamp(high), high)
    if kind == "at_most":
        return SlideTarget(MIN_SLIDES, _clamp(first), first)
    if kind == "at_least":
        return SlideTarget(_clamp(first), MAX_SLIDES, first, open_hi=True)
    if kind == "about":
        return SlideTarget(_clamp(first - 1), _clamp(first + 1), first)
    return SlideTarget(_clamp(first), _clamp(first), first)
