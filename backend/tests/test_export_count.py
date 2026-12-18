"""Скільки службових слайдів дає названа кількість (`app/export/count.py`, TASK-20261213).

Обидва прочитання «N слайдів» перевіряються однаково: відвантажено "total" (відповідь
користувача на Q1 — усі слайди файлу, з титулом), "content" лишається зміною одного рядка.
"""

from __future__ import annotations

import pytest

from app.export import count
from app.export.count import CountPlan, counted_total, plan_for, plural, prompt_sections, service_count
from app.export.intent import MAX_SLIDES, MIN_SLIDES, SlideTarget, detect_document_request

# H → (розділи, вікторина, джерела, зміст, підсумок) — таблиця A-2 плану.
TOTAL = {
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
CONTENT = {
    2: (2, False, True, False, True),
    3: (2, True, True, False, True),
    4: (3, True, True, True, True),
    **{h: (h - 1, True, True, True, True) for h in range(5, 13)},
}
EXPECTED = {"total": TOTAL, "content": CONTENT}


@pytest.fixture(params=["total", "content"])
def mode(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> count.Mode:
    monkeypatch.setattr(count, "MODE", request.param)
    return request.param


def test_відвантажено_прочитання_всі_слайди_файлу() -> None:
    assert count.MODE == "total"
    assert count.REWRITE_ENABLED is True
    assert count.REWRITE_TIMEOUT_S == 45.0
    assert count.REWRITE_SHRINK == 0.85


@pytest.mark.parametrize("high", range(MIN_SLIDES, MAX_SLIDES + 1))
def test_таблиця_службових_слайдів(mode: count.Mode, high: int) -> None:
    plan = plan_for(SlideTarget(high, high, high))
    assert plan == CountPlan(*EXPECTED[mode][high])
    # Явний `mode` і перемикач модуля дають те саме.
    assert plan_for(SlideTarget(high, high, high), mode) == plan


@pytest.mark.parametrize("high", range(MIN_SLIDES, MAX_SLIDES + 1))
def test_розділи_й_службові_разом_дають_рівно_n(mode: count.Mode, high: int) -> None:
    plan = plan_for(SlideTarget(high, high, high))
    assert plan.sections + service_count(plan) == high


def test_межі_беруть_верхню_межу(mode: count.Mode) -> None:
    assert plan_for(SlideTarget(5, 7, 7)) == plan_for(SlideTarget(7, 7, 7))
    assert plan_for(SlideTarget(2, 6, 6)) == plan_for(SlideTarget(6, 6, 6))


def test_розділів_у_промпті(mode: count.Mode) -> None:
    assert prompt_sections(SlideTarget(4, 4, 4)) == EXPECTED[mode][4][0]
    assert prompt_sections(SlideTarget(2, 6, 6)) == EXPECTED[mode][6][0]
    assert prompt_sections(SlideTarget(12, 12, 40)) == EXPECTED[mode][12][0]
    # Лише нижня межа («не менше 5»): промпт як без кількості, до межі доводить рендерер.
    assert prompt_sections(SlideTarget(5, MAX_SLIDES, 5, open_hi=True)) is None


@pytest.mark.parametrize(
    ("message", "bounds", "sections"),
    [
        # Діапазон, що закінчується на 12, — звичайна ціль, а не «лише нижня межа» (SC-C-3).
        ("Зроби презентацію на 10–12 слайдів про КСП", (10, 12), "plan"),
        ("Зроби презентацію приблизно на 12 слайдів про КСП", (11, 12), "plan"),
        ("Зроби презентацію не менше 5 слайдів про КСП", (5, MAX_SLIDES), None),
    ],
)
def test_лише_нижня_межа_лише_для_не_менше(mode: count.Mode, message: str, bounds: tuple[int, int],
                                           sections: str | None) -> None:
    request = detect_document_request(message)
    assert request is not None and request.slides is not None
    assert (request.slides.lo, request.slides.hi) == bounds
    expected = plan_for(request.slides).sections if sections == "plan" else None
    assert prompt_sections(request.slides) == expected


def test_що_рахується_як_n(mode: count.Mode) -> None:
    stats = {"slides": 3, "questions": 3, "total": 5}
    assert counted_total(stats) == (5 if mode == "total" else 3)
    assert counted_total({}) == 0


@pytest.mark.parametrize(
    ("number", "word"),
    [(1, "слайд"), (2, "слайди"), (4, "слайди"), (5, "слайдів"), (11, "слайдів"), (12, "слайдів"),
     (14, "слайдів"), (21, "слайд"), (22, "слайди"), (25, "слайдів")],
)
def test_форма_слова_за_числом(number: int, word: str) -> None:
    assert plural(number, "слайд", "слайди", "слайдів") == word
