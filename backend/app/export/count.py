"""Скільки службових слайдів дає названа викладачем кількість — одне місце, один перемикач.

Викладач пише «презентацію на 4 слайди» й рахує ВСІ слайди у файлі, з титулом (відповідь
користувача, 13.12.2026). Тож за малої кількості службові слайди поступаються змістом: титул
є завжди, вікторина з'являється з 5 слайдів, джерела — з 7, зміст — з 8, підсумок — з 10.
Без слайда джерел вони лишаються в колонтитулі кожного слайда (до трьох) і в нотатках
доповідача (усі): звідки кожне твердження, видно й так.

`MODE = "content"` — інше прочитання «N слайдів» (лише слайди змісту, службові — як без
кількості). Його не відвантажено, але реалізовано й перевірено тестами, щоб зміна відповіді
була зміною одного рядка.

Модуль чистий: без python-pptx і без моделі — його читають і чат, і рендерер, і тести.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from app.export.intent import SlideTarget

__all__ = [
    "MODE",
    "QUIZ_HEADING",
    "QUIZ_TITLE_FULL",
    "REWRITE_ENABLED",
    "REWRITE_SHRINK",
    "REWRITE_TIMEOUT_S",
    "CountPlan",
    "Mode",
    "counted_total",
    "plan_for",
    "plural",
    "prompt_sections",
    "service_count",
]

Mode = Literal["total", "content"]

MODE: Mode = "total"

# Одне скорочення тексту моделлю, коли зміст не вміщується навіть шрифтом 18 pt (`document_fit`).
REWRITE_ENABLED = True
REWRITE_TIMEOUT_S = 45.0
# Запас на виміряну місткість слайда в інструкції скорочення: модель пише трохи довше, ніж просять.
REWRITE_SHRINK = 0.85

# Заголовок вікторини (рівня ≤ 2) — одне визначення для рендерера, скорочення й правила прийняття.
QUIZ_HEADING = re.compile(
    r"питання\s+для\s+самоперевірки|контрольні\s+питання|перевір(?:те)?\s+себе|самоконтрол",
    re.IGNORECASE,
)
# Рядок, що є САМОЮ назвою вікторини (без «#», «**», двокрапки): лише так понижений заголовок
# лагодиться й захищає питання під ним (R4-7.3). `QUIZ_HEADING` — пошук у тексті заголовка.
QUIZ_TITLE_FULL = re.compile(
    r"^(?:питання\s+для\s+самоперевірки|контрольні\s+питання|перевір(?:те)?\s+себе|самоконтроль)$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class CountPlan:
    """Що буде у файлі: розділів змісту й які службові слайди."""

    sections: int
    quiz: bool
    sources: bool
    contents: bool
    closing: bool


# Верхня межа H → (розділи змісту, вікторина, джерела, зміст, підсумок); титул — завжди.
_TOTAL: Mapping[int, tuple[int, bool, bool, bool, bool]] = {
    2: (1, False, False, False, False),
    3: (2, False, False, False, False),
    4: (3, False, False, False, False),
    5: (3, True, False, False, False),
    6: (4, True, False, False, False),
    7: (4, True, True, False, False),
    8: (4, True, True, True, False),
    9: (5, True, True, True, False),
    10: (5, True, True, True, True),
    11: (6, True, True, True, True),
    12: (7, True, True, True, True),
}
# Режим "content": зміст і підсумок — як без кількості, джерела — завжди.
_CONTENTS_FROM = 3


def plan_for(target: SlideTarget, mode: Mode | None = None) -> CountPlan:
    """Службові слайди за верхньою межею цілі."""
    high = target.hi
    if (mode or MODE) == "total":
        return CountPlan(*_TOTAL[high])
    quiz = high >= 3
    sections = high - int(quiz)
    return CountPlan(sections, quiz, sources=True, contents=sections >= _CONTENTS_FROM, closing=True)


def service_count(plan: CountPlan, mode: Mode | None = None) -> int:
    """Скільки слайдів понад розділи змісту рахується в N."""
    if (mode or MODE) == "total":
        return 1 + int(plan.quiz) + int(plan.sources) + int(plan.contents) + int(plan.closing)
    return int(plan.quiz)


def prompt_sections(target: SlideTarget, mode: Mode | None = None) -> int | None:
    """Скільки розділів просити в моделі; None — лише нижня межа («не менше 5»): промпт як без
    кількості, а до нижньої межі доводить рендерер. «10–12» чи «приблизно 12» — звичайна ціль."""
    if target.open_hi:
        return None
    return plan_for(target, mode).sections


def counted_total(stats: Mapping[str, int], mode: Mode | None = None) -> int:
    """Те, що рахується як N: усі слайди файлу чи лише слайди змісту."""
    if (mode or MODE) == "total":
        return int(stats.get("total", 0))
    return int(stats.get("slides", 0))


def plural(number: int, one: str, few: str, many: str) -> str:
    """Форма слова за числом: 1 слайд, 2 слайди, 5 слайдів, 11 слайдів, 21 слайд."""
    if number % 10 == 1 and number % 100 != 11:
        return one
    if 2 <= number % 10 <= 4 and not 12 <= number % 100 <= 14:
        return few
    return many
