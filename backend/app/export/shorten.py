"""Одне скорочення тексту моделлю, коли зміст не вміщується в названу кількість слайдів.

Рендерер уже зробив усе детерміноване (`render_pptx._fit_to_target`): ущільнив розділи до
18 pt, злив зайві. Якщо й так слайдів більше, модель ОДИН раз переписує текст коротше
(відповідь користувача на Q2, 13.12.2026). Тут — лише слова: інструкція з виміряних
бюджетів і правила, за якими новий текст приймається. Мережі, моделі й рендерера модуль
не знає: виклик і збирання — в `app/api/document_fit.py`.

Бюджет — у тезах і словах, а не в знаках: знаки мала модель не рахує, а кількість тез і
довжину речення тримає (SC-P-13). Знаки — лише в дужках, як орієнтир.

Ще дві детерміновані страховки (R4-1, R4-2): заголовок вікторини, який модель понизила до
жирного рядка, повертається на місце (`repair_quiz_heading`), а службові речення моделі про
слайди й нестачу матеріалів не потрапляють на слайди (`drop_meta_lines`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from app.export import count
from app.export.count import CountPlan, plural
from app.export.intent import SlideTarget
from app.export.outline import parse_markdown

__all__ = [
    "CHARS_PER_WORD",
    "REWRITE_SYSTEM_UK",
    "WORDS_PER_THESIS",
    "Verdict",
    "accept",
    "drop_meta_lines",
    "instruction",
    "repair_quiz_heading",
]

# Системний промпт скорочення (SC-C-1, R4-6) — власний, а не RAG-правила чату: уривків у цьому
# запиті немає, є лише готовий текст, а правило «якщо уривків недостатньо — напиши про це»
# провокувало речення на кшталт «Надані уривки достатньо…». Дослівно з плану, rev 4.
REWRITE_SYSTEM_UK = (
    "1. Ти — навчальний асистент викладача Національної академії сухопутних військ.\n"
    "2. Ти скорочуєш готовий текст презентації, який надіслав користувач. Нових фактів не додавай: "
    "усе бери лише з цього тексту.\n"
    "3. Маркери джерел [n] лишай лише ті, що вже є в тексті, і там, де вони стоять. "
    "Інших номерів не вигадуй.\n"
    "4. Не коментуй текст і не пиши про джерела, уривки, матеріали чи кількість слайдів. "
    "Поверни лише Markdown презентації.\n"
    "5. Пиши українською."
)

# Знаків на слово з пробілом. Замір на TOPO_USER — у нотатці розробника (крок 0.5).
CHARS_PER_WORD = 7.5
WORDS_PER_THESIS = 8
_MIN_THESES, _MAX_THESES = 2, 5
_QUIZ_ANSWER_CHARS = 80


class _Section(Protocol):
    @property
    def title(self) -> str: ...
    @property
    def parts(self) -> int: ...
    @property
    def one_slide_chars(self) -> int: ...
    @property
    def table_rows(self) -> int: ...


class _Report(Protocol):
    """Те, що потрібно від `render_pptx.FitReport`."""

    @property
    def total(self) -> int: ...
    @property
    def sections(self) -> Sequence[_Section]: ...
    @property
    def extra_sections(self) -> int: ...
    @property
    def quiz_parts(self) -> int: ...
    @property
    def written_sections(self) -> int: ...


@dataclass(frozen=True, slots=True)
class Verdict:
    accepted: bool
    reason: str = ""


def _budget(one_slide_chars: int) -> int:
    """Знаків на розділ: місткість слайда із запасом `REWRITE_SHRINK`, униз до десятка."""
    return int(math.floor(one_slide_chars * count.REWRITE_SHRINK) // 10 * 10)


def _theses(budget: int) -> int:
    per_thesis = WORDS_PER_THESIS * CHARS_PER_WORD
    return max(_MIN_THESES, min(_MAX_THESES, int(budget // per_thesis)))


def _items_budget(lead: str, one_slide_chars: int) -> str:
    budget = _budget(one_slide_chars)
    theses = _theses(budget)
    return (f"{lead} — до {theses} {plural(theses, 'тези', 'тез', 'тез')}, кожна ≈ {WORDS_PER_THESIS} слів "
            f"(разом до ≈ {budget} знаків).")


def _table_budget(title: str, rows: int) -> str:
    return (f"Розділ «{title}» — до {rows} {plural(rows, 'рядка', 'рядків', 'рядків')} таблиці, у клітинці "
            f"≈ {WORDS_PER_THESIS} слів.")


def _sections_word(number: int) -> str:
    return plural(number, "розділ", "розділи", "розділів")


def instruction(first_markdown: str, report: _Report, target: SlideTarget) -> str:
    """Інструкція скорочення українською (R3-5, R4-1). Сам перший Markdown іде окремим
    повідомленням після неї; звідси з нього береться лише те, чи є в ньому вікторина."""
    plan = count.plan_for(target)
    slides = target.hi
    slides_word = plural(slides, "слайд", "слайди", "слайдів")
    head = f"Скороти цю презентацію, щоб вона вмістилася на {slides} {slides_word}."
    # Розділів більше, ніж слотів, — навіть якщо рендерер їх уже злив: модель бачить свої назви.
    if report.extra_sections > 0 or report.written_sections > plan.sections:
        wanted = plan.sections
        sections = (f"Залиш перший рядок «# …» без змін. Зроби рівно {wanted} {_sections_word(wanted)} "
                    "змісту «## …»: об'єднай близькі за змістом, назву об'єднаного розділу склади з наявних "
                    "назв.")
        capacities = [s.one_slide_chars for s in report.sections if not s.table_rows]
        budgets = [_items_budget("Кожен розділ", min(capacities))] if capacities else []
    else:
        kept = len(report.sections)
        sections = (f"Залиш перший рядок «# …» без змін і рівно {kept} {_sections_word(kept)} змісту «## …» "
                    "з тими самими назвами.")
        budgets = [_table_budget(s.title, s.table_rows) if s.table_rows
                   else _items_budget(f"Розділ «{s.title}»", s.one_slide_chars)
                   for s in report.sections if s.parts > 1]
    markers_rule = ("Маркери [n] лишай лише ті, що вже є в тексті, і там, де вони стоять; нових фактів "
                    "і нових маркерів не додавай.")
    if not plan.quiz or report.quiz_parts == 0:
        quiz = "Питань для самоперевірки не додавай."
    elif report.quiz_parts > 1:
        quiz = f"Питання для самоперевірки — 3, відповіді до {_QUIZ_ANSWER_CHARS} знаків."
    else:
        quiz = "Питання для самоперевірки лиши без змін."
    # «Рівно S розділів» інакше читається й про вікторину: модель понижувала її до жирного рядка (R4-1).
    keep_quiz = ([_QUIZ_APART] if plan.quiz and report.quiz_parts > 0 and _quiz_heading(first_markdown)
                 else [])
    parts = [head, sections, *keep_quiz, markers_rule, *budgets,
             "Кожна теза — одне речення без вступних слів.", quiz, "Поверни лише Markdown."]
    return " ".join(parts)


_QUIZ_APART = ("Розділ «## Питання для самоперевірки» до них не входить: лиши його окремим заголовком "
               "«## Питання для самоперевірки» після розділів змісту.")
_HEADING_LINE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_BULLET_LINE = re.compile(r"^(?:[-*+•]|\d+[.)])\s+")
_THEMATIC_BREAK = re.compile(r"^([*_-])(?:\s*\1){2,}$")
_MARKER = re.compile(r"\[\s*\d")
_WRAPPERS = ("**", "__", "*")


def _quiz_heading(markdown: str) -> str | None:
    """Рядок заголовка вікторини — рівня ≤ 2, текст за `count.QUIZ_HEADING` (як у рендерера);
    перший «# » — назва документа, не розділ. None — вікторини немає."""
    title_seen = False
    for line in markdown.splitlines():
        m = _HEADING_LINE.match(line.strip())
        if m is None:
            continue
        level = len(m.group(1))
        if level == 1 and not title_seen:
            title_seen = True
            continue
        if level <= 2 and count.QUIZ_HEADING.search(m.group(2)):
            return line.strip()
    return None


def _quiz_title(line: str) -> bool:
    """Рядок — сама назва вікторини: «**Питання для самоперевірки**», «**…:**», «### …», «…:».
    Після зняття «#», «**», «__», «*» і двокрапки — повний збіг із `count.QUIZ_TITLE_FULL`
    (R4-7.3). Пункт списку, рядок таблиці чи цитата — ніколи."""
    text = line.strip()
    if not text or _BULLET_LINE.match(text) or text.startswith(("|", ">")):
        return False
    text = re.sub(r"^#+\s*", "", text).rstrip(":").strip()
    for _ in range(2):
        for wrapper in _WRAPPERS:
            if text.startswith(wrapper) and text.endswith(wrapper) and len(text) > 2 * len(wrapper):
                text = text[len(wrapper):-len(wrapper)].strip()
        text = text.rstrip(":").strip()
    return count.QUIZ_TITLE_FULL.fullmatch(text) is not None


def _quiz_phrase(lines: Sequence[str], at: int) -> bool:
    """Понижена моделлю назва вікторини: рядок `at` — сама назва (`_quiz_title`), і далі, до
    наступного заголовка, є хоч одне питання («?»). «Самоконтроль особового складу» чи назва без
    питань під нею — ні (R4-7.3)."""
    if not _quiz_title(lines[at]):
        return False
    for line in lines[at + 1:]:
        stripped = line.strip()
        if _HEADING_LINE.match(stripped):
            return False
        if "?" in stripped:
            return True
    return False


def repair_quiz_heading(first_clean: str, second_clean: str, plan: CountPlan) -> tuple[str, bool]:
    """Повернути заголовок вікторини, який модель у скороченні понизила до жирного чи простого
    рядка (R4-1). Лише коли: для вікторини є слот; у першому тексті вона є; у другому заголовка
    рівня ≤ 2 немає; після останнього «## » рівно ОДИН рядок — сама назва вікторини. Цей рядок
    стає заголовком першого тексту дослівно. Інакше — текст без змін."""
    heading = _quiz_heading(first_clean) if plan.quiz else None
    if heading is None or _quiz_heading(second_clean) is not None:
        return second_clean, False
    lines = second_clean.split("\n")
    last = max((i for i, line in enumerate(lines) if re.match(r"^##\s", line.strip())), default=None)
    if last is None:
        return second_clean, False
    found = [i for i in range(last + 1, len(lines)) if _quiz_phrase(lines, i)]
    if len(found) != 1:
        return second_clean, False
    at = found[0]
    lines[at:at + 1] = ["", heading] if lines[at - 1].strip() else [heading]
    return "\n".join(lines), True


# Службові речення моделі (R4-7.1, замість R4-2 (c)): лише про НАДАНІ матеріали чи сам файл, а не
# про тему. Втратити зміст гірше, ніж лишити службовий рядок, тож правила вузькі.
# M1 — надані матеріали (з прийменником) разом із нестачею чи будовою файлу. Між словами — лише
# займенник («у ваших наданих матеріалах», «у наданих вами документах»), а не будь-яке слово:
# «В наданих штабом документах відсутні дані…» — зміст (SC-C-12).
_CORPUS_PRONOUN_BEFORE = r"цих|тих|моїх|твоїх|ваших|наших|цьому|цій|моєму|моїй|вашому|вашій"
_CORPUS_PRONOUN_AFTER = r"вами|мені|нам|вам|тобою"
_META_CORPUS = re.compile(
    rf"\b(?:у|в|з|із|зі)\s+(?:(?:{_CORPUS_PRONOUN_BEFORE})\s+)?(?:надан|завантажен)\w*"
    rf"(?:\s+(?:{_CORPUS_PRONOUN_AFTER}))?\s+"
    r"(?:уривк|фрагмент(?!ац)|матеріал|джерел|документ|текст)\w*|\bуривк\w*",
    re.IGNORECASE,
)
_META_LACK = re.compile(
    r"\b(?:достатньо|недостатньо|немає|нема|бракує|відсутн\w*|не\s+містя?т\w*|не\s+містить)\b",
    re.IGNORECASE,
)
_META_STRUCT = re.compile(r"\b(?:слайд|розділ|презентаці)\w*", re.IGNORECASE)
# M2 — слайд із номером: «третього слайда», «4 слайдів», «слайд 3». Саме «слайд» — ні («Слайд-проектор»).
_META_SLIDE_NO = re.compile(
    r"\b(?:\d{1,2}|перш|друг|трет|четверт|п['’ʼ]?ят|шост|сьом|восьм|дев['’ʼ]?ят|десят|одинадцят|дванадцят)"
    r"\w*\s+слайд\w*|\bслайд\w*\s+\d{1,2}\b",
    re.IGNORECASE,
)
# M3 — скарга на покриття теми на початку речення: «Недостатньо джерел для розкриття теми».
_META_COMPLAINT = re.compile(
    r"^\W*(?:недостатньо|бракує|немає|нема|відсутн\w*)\s+(?:\S+\s+)?"
    r"(?:джерел|матеріал|інформаці|даних|відомост)\w*",
    re.IGNORECASE,
)
# «відповідь» — лише іменник у відмінках: «відповідно», «відповідальний» — слова уроку (SC-C-12).
# «питання» — лише «на (це) питання»: «… — це питання розвідки» — зміст (ітерація 3d).
_META_QUESTION = r"на\s+(?:(?:це|ці|ваше|ваші|дане|дані|поставлене|поставлені|твоє|твої)\s+)?питання"
_META_TOPIC = re.compile(
    rf"\b(?:тем(?:а|и|і|у|ою)?|{_META_QUESTION}|розкритт\w*|презентаці\w*|відповід(?:ь|і|дю|ей|ям|ями|ях))\b",
    re.IGNORECASE,
)


def _meta(line: str) -> bool:
    """Службове речення: M1 ∨ M2 ∨ M3 (R4-7.1) на рядку без «*» і «_»; рядок із [n] — ніколи."""
    bare = line.replace("*", "").replace("_", "")
    if _MARKER.search(bare):
        return False
    corpus = _META_CORPUS.search(bare) is not None and (
        _META_LACK.search(bare) is not None or _META_STRUCT.search(bare) is not None)
    complaint = _META_COMPLAINT.search(bare) is not None and _META_TOPIC.search(bare) is not None
    return corpus or complaint or _META_SLIDE_NO.search(bare) is not None


def drop_meta_lines(markdown: str) -> tuple[str, int]:
    """Прибрати службові речення моделі («Надані уривки достатньо для 4 слайдів…», «У завантажених
    матеріалах немає інформації для третього слайда…») — лише з названою кількістю слайдів (R4-2).
    Рядок іде, коли це пункт списку чи абзац поза вікториною, таблицею й цитатою, без жодного [n],
    і `_meta` (M1–M3, R4-7.1) його впізнає. Вікторина — від заголовка будь-якого рівня з її назвою
    або від пониженої назви (`_quiz_phrase`) до наступного «#»/«##» (R4-7.2). Разом із рядком —
    розділювач «***» / «---» просто перед ним; розділ, що через це спорожнів, — разом із
    заголовком. Повертає текст і скільки речень прибрано; нічого не прибрано — той самий рядок."""
    lines = markdown.split("\n")
    drop: set[int] = set()
    meta = 0
    sections: list[tuple[int, list[int]]] = []     # (рядок заголовка «## », рядки його тіла)
    title_seen = in_quiz = fence = False
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```"):
            fence = not fence
            continue
        if fence:
            continue
        heading = _HEADING_LINE.match(stripped)
        if heading is not None:
            level = len(heading.group(1))
            if level == 1 and not title_seen:
                title_seen = True
            elif level <= 2:
                in_quiz = count.QUIZ_HEADING.search(heading.group(2)) is not None
                sections.append((index, []))
            else:
                # Вікторина, понижена до «### …», теж захищена — і тоді, коли ремонт не спрацював.
                in_quiz = in_quiz or count.QUIZ_HEADING.search(heading.group(2)) is not None
                if sections:
                    sections[-1][1].append(index)
            continue
        if sections and stripped:
            sections[-1][1].append(index)
        if not in_quiz and _quiz_phrase(lines, index):
            in_quiz = True
        if (not stripped or in_quiz or stripped.startswith(("|", ">")) or _THEMATIC_BREAK.match(stripped)
                or not _meta(stripped)):
            continue
        drop.add(index)
        meta += 1
        before = index - 1
        while before >= 0 and not lines[before].strip():
            before -= 1
        if before >= 0 and _THEMATIC_BREAK.match(lines[before].strip()):
            drop.add(before)
    if not meta:
        return markdown, 0
    for heading_at, body in sections:
        left = [i for i in body if i not in drop and not _THEMATIC_BREAK.match(lines[i].strip())]
        if any(i in drop for i in body) and not left:
            drop.add(heading_at)
            drop.update(body)
    kept = "\n".join(line for index, line in enumerate(lines) if index not in drop)
    return re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", kept).strip(), meta


_SPACES = re.compile(r"\s+")


def _title_line(text: str) -> str | None:
    first = next((line for line in text.splitlines() if line.strip()), "")
    if not first.startswith("# "):
        return None
    return _SPACES.sub(" ", first[2:]).strip()


def accept(
    first_clean: str,
    second_clean: str,
    first_report: _Report,
    second_report: _Report | None,
    plan: CountPlan,
    *,
    unresolved: Sequence[str],
    first_ords: set[int] | frozenset[int],
    second_ords: set[int] | frozenset[int],
) -> Verdict:
    """Чи брати скорочений текст замість першого (R3-1, R3-4). Усі правила мусять виконатися:
    1) жодного нерозв'язаного маркера й лише номери з першого тексту; 2) розбирається, перший рядок
    «# »; 3) та сама назва; 4) слайдів СУВОРО менше; 5) розділів не менше за min(S, M першого);
    6) якщо для вікторини є слайд — вона є тоді й лише тоді, коли була в першому тексті.
    `second_report` None — текст не розібрався в колоду."""
    if unresolved:
        return Verdict(False, "unresolved")
    if not second_ords <= first_ords:
        return Verdict(False, "new_marker")
    # Перший текст без «# » (назва — із запасної, SC-C-8): правило 2 — лише «розбирається», 3 — немає.
    first_title = _title_line(first_clean)
    second_title = _title_line(second_clean)
    if (second_report is None or (first_title is not None and second_title is None)
            or not parse_markdown(second_clean).has_content):
        return Verdict(False, "parse")
    if first_title is not None and second_title != first_title:
        return Verdict(False, "title")
    if second_report.total >= first_report.total:
        return Verdict(False, "not_shorter")
    if second_report.written_sections < min(plan.sections, first_report.written_sections):
        return Verdict(False, "sections")
    if plan.quiz and (second_report.quiz_parts > 0) != (first_report.quiz_parts > 0):
        return Verdict(False, "quiz")
    return Verdict(True, "accepted")
