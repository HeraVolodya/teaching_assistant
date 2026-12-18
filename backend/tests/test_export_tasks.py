"""Правила моделі під кожну форму файлу — і заглушка, що їх розуміє.

Заглушка (`ASISTENT_STUB=1`) — несуча конструкція: CI й машина без моделі
проходять увесь шлях «прохання → файл». Для цього вона мусить упізнати форму
з тих самих маркерів, що стоять у правилах, — розбіжність рядків тихо
перетворила б презентацію в заглушці на суцільний абзац.
"""

from __future__ import annotations

import hashlib

import pytest

from app.backends import stub_backend
from app.backends.stub_backend import compose_stub_answer
from app.export.intent import DocumentRequest, SlideTarget
from app.export.outline import parse_markdown
from app.export.tasks import (
    SHAPE_MARKERS,
    THESES_A,
    THESES_B,
    counted_slides_rules,
    document_task,
    shape_of,
)
from app.generation.prompt_builder import build_prompt_bundle
from tests.helpers_llm import evidence_two_documents


def test_stub_knows_every_shape_marker() -> None:
    assert {marker: shape for shape, marker in SHAPE_MARKERS.items()} == stub_backend._DOCUMENT_SHAPES


def test_rules_carry_the_marker_and_start_like_tier_b() -> None:
    """«ПРАВИЛА:» на початку — заглушка ріже по ньому хвіст промпту від тіла
    останнього джерела."""
    for request in (DocumentRequest("pptx", "т"), DocumentRequest("docx", "т"),
                    DocumentRequest("xlsx", "т", table=True), DocumentRequest("docx", "т", table=True)):
        task = document_task(request)
        assert task.rules.startswith("ПРАВИЛА:")
        assert SHAPE_MARKERS[shape_of(request)] in task.rules
        assert "[n]" in task.rules
        # Модель має знати, що файл збирає застосунок: інакше вона відповідала
        # «я не можу створити файл PPTX, бо генерую лише текст».
        assert "збере застосунок" in task.rules


def test_slide_count_and_budget() -> None:
    # «На 5 слайдів» — усі слайди файлу (TASK-20261213): титул і вікторина + 3 слайди змісту.
    five = document_task(DocumentRequest("pptx", "т", slides=SlideTarget(5, 5, 5)))
    assert "рівно 3 слайди змісту" in five.rules
    assert "5–7 слайдів" in document_task(DocumentRequest("pptx", "т")).rules
    twelve = document_task(DocumentRequest("pptx", "т", slides=SlideTarget(12, 12, 12)))
    assert five.max_tokens < twelve.max_tokens <= 2900
    # Презентація просить таблицю (де доречно) і питання для самоперевірки.
    assert "таблицею" in five.rules and "Питання для самоперевірки" in five.rules
    assert "таблицею" in document_task(DocumentRequest("docx", "т")).rules


def test_table_in_word_is_asked_as_a_table() -> None:
    assert shape_of(DocumentRequest("docx", "т", table=True)) == "table"
    assert shape_of(DocumentRequest("docx", "т")) == "text"


def _stub_outline(request: DocumentRequest):
    bundle = build_prompt_bundle("Зроби файл про деривацію", evidence_two_documents(),
                                 task=document_task(request))
    return parse_markdown(compose_stub_answer(bundle.messages))


def test_stub_returns_slides_for_a_presentation() -> None:
    outline = _stub_outline(DocumentRequest("pptx", "деривація"))
    assert outline.title.startswith("Матеріали за запитом")
    assert [b.kind for b in outline.blocks][:2] == ["heading", "bullets"]
    assert "[1]" in outline.blocks[1].items[0]
    # Тіло останнього джерела не захопило правил і повтору питання.
    assert all("ПРАВИЛА" not in item for b in outline.blocks for item in b.items)


def test_stub_returns_a_table_for_a_table() -> None:
    outline = _stub_outline(DocumentRequest("xlsx", "деривація", table=True))
    table = outline.blocks[0]
    assert table.kind == "table" and table.header == ["Положення", "Джерело"]
    assert [row[1] for row in table.rows] == ["[1]", "[2]", "[3]", "[4]"]


def test_stub_returns_sections_for_a_document() -> None:
    outline = _stub_outline(DocumentRequest("docx", "деривація"))
    kinds = [b.kind for b in outline.blocks]
    assert kinds[:2] == ["heading", "paragraph"] and outline.has_content


# ------------------------------------------------- кількість слайдів (TASK-20261213)
# sha256 правил без кількості — знімок кроку 0 (golden\prompts.json) до зміни.
_GOLDEN = {
    ("pptx", False): (2420, "52b1e3f29ba140b8a4597d9c553cd95c6f9ad3e11bcab6ae3f7aa77124ff91cc"),
    ("docx", False): (2400, "56fb38f5909bdc20594e1d31a7ea58b7d9b66b0bed75b21f80dbedc9c20ca883"),
    ("docx", True): (2400, "55c56f9c7e78e484d4baf36224ef67a06fa7aa20656c9417d7f258974eb1c2a5"),
    ("xlsx", False): (2400, "31e8524dddf57af3582c5a2d0d504a89c76a631d54b5f0d04ace3148da841331"),
    ("xlsx", True): (2400, "10632f3b972a2a2fa5a995f9e3229f416dfaef355961523b5889a6787ef9fd99"),
}


@pytest.mark.parametrize(("fmt", "table"), list(_GOLDEN))
def test_без_кількості_правила_байт_у_байт_як_були(fmt: str, table: bool) -> None:
    task = document_task(DocumentRequest(fmt, "т", table=table))  # type: ignore[arg-type]
    assert (task.max_tokens, hashlib.sha256(task.rules.encode()).hexdigest()) == _GOLDEN[(fmt, table)]


def test_дослівне_прохання_просить_три_слайди_змісту_без_вікторини() -> None:
    # «на 4 слайди» = титул + 3 слайди змісту; вікторині слайда немає (count._TOTAL).
    task = document_task(DocumentRequest("pptx", "т", slides=SlideTarget(4, 4, 4)))
    assert "Далі рівно 3 слайди змісту" in task.rules
    assert "Питань для самоперевірки не додавай." in task.rules
    assert "## Питання для самоперевірки" not in task.rules
    assert "Не нумеруй слайди словом «Слайд»." in task.rules
    assert "5–7" not in task.rules
    assert task.max_tokens == 300 + 260 * 3


@pytest.mark.parametrize(("sections", "quiz"), [(3, False), (4, True)])
def test_плечі_a_і_b_різняться_рівно_одним_реченням(sections: int, quiz: bool) -> None:
    a = counted_slides_rules(sections, quiz, theses=THESES_A)
    b = counted_slides_rules(sections, quiz, theses=THESES_B)
    assert a.count(THESES_A) == 1 and THESES_B not in a
    assert a.replace(THESES_A, THESES_B) == b
    # Відвантажене — плече B (A/B кроку 8: перший прохід 0,278 проти 0,056).
    assert counted_slides_rules(sections, quiz) == b


@pytest.mark.parametrize(
    ("target", "budget"),
    [(SlideTarget(2, 2, 2), 300 + 260), (SlideTarget(6, 6, 6), 300 + 260 * 4 + 300),
     (SlideTarget(12, 12, 40), 300 + 260 * 7 + 300)],
)
def test_бюджет_з_кількістю(target: SlideTarget, budget: int) -> None:
    assert document_task(DocumentRequest("pptx", "т", slides=target)).max_tokens == min(2900, budget)


def test_лише_нижня_межа_промпт_як_без_кількості() -> None:
    lower = document_task(DocumentRequest("pptx", "т", slides=SlideTarget(5, 12, 5, open_hi=True)))
    assert lower == document_task(DocumentRequest("pptx", "т"))
    # «10–12» — звичайна ціль: 7 розділів змісту, як і «на 12» (SC-C-3).
    ranged = document_task(DocumentRequest("pptx", "т", slides=SlideTarget(10, 12, 12)))
    assert ranged == document_task(DocumentRequest("pptx", "т", slides=SlideTarget(12, 12, 12)))
    assert ranged != document_task(DocumentRequest("pptx", "т"))
