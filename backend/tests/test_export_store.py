"""Картка файлу й завантаження з названою кількістю слайдів (`app/export/store.py`, TASK-20261213).

Пояснення на картці — з `stats` на момент створення файлу; завантаження збирає ту саму колоду з
тексту й збереженої цілі й ніколи не кличе модель (R3-8).
"""

from __future__ import annotations

import hashlib
import io
import zipfile

import pytest
from pptx import Presentation

from app.export.intent import SlideTarget
from app.export.store import StoredDocument, document_note, stored_target
from tests.helpers_api import api_client, make_settings
from tests.test_api_document_fit import ASK, FIRST, SECOND, _ready, _Rewriter


def _stats(**reasons: int) -> dict[str, int]:
    total = reasons.pop("total", 6)
    return {"slides": 5, "total": total, "target_lo": 4, "target_hi": 4, "asked": 4, **reasons}


_ONE = "1 розділ не вміщується на один слайд навіть шрифтом 18 pt"


@pytest.mark.parametrize(
    ("stats", "note"),
    [
        (_stats(total=4, rewritten=1), "Текст скорочено, щоб уміститися в 4 слайди."),
        (_stats(over=1), f"Вийшло 6 слайдів замість 4: {_ONE}."),
        (_stats(over=2),
         "Вийшло 6 слайдів замість 4: 2 розділи не вміщуються на один слайд навіть шрифтом 18 pt."),
        (_stats(over_quiz=1), "Вийшло 6 слайдів замість 4: питання для самоперевірки займають 2 слайди."),
        (_stats(over_sources=1), "Вийшло 6 слайдів замість 4: список джерел займає 2 слайди."),
        (_stats(extra=2), "Вийшло 6 слайдів замість 4: 2 розділи не вдалося об'єднати з сусідніми."),
        (_stats(over=1, extra=1),
         f"Вийшло 6 слайдів замість 4: {_ONE}; ще 1 розділ не вдалося об'єднати з сусідніми."),
        (_stats(total=3, short=1),
         "Вийшло 3 слайди замість 4: у знайдених матеріалах замало змісту на більше."),
        (_stats(total=4, quiz_notes=1),
         "Питання для самоперевірки — у нотатках доповідача останнього слайда змісту."),
        # Слоту вікторини немає, і модель її не написала (R4-5).
        (_stats(total=4, quiz_omitted=1), "Питань для самоперевірки немає: на 4 слайди для них немає місця."),
        ({"total": 3, "target_lo": 3, "target_hi": 3, "asked": 3, "quiz_omitted": 1},
         "Питань для самоперевірки немає: на 3 слайди для них немає місця."),
        (_stats(total=5, over=1, quiz_omitted=1),
         f"Вийшло 5 слайдів замість 4: {_ONE}. "
         "Питань для самоперевірки немає: на 4 слайди для них немає місця."),
        # Понад 12 — ціль 12, а вийти може й інше число (SC-C-7).
        ({"total": 12, "target_lo": 12, "target_hi": 12, "asked": 40},
         "Найбільше можна 12 слайдів, тому ціль — 12."),
        ({"total": 10, "target_lo": 12, "target_hi": 12, "asked": 40, "short": 1},
         "Вийшло 10 слайдів замість 12: у знайдених матеріалах замало змісту на більше. "
         "Найбільше можна 12 слайдів, тому ціль — 12."),
        ({"total": 13, "target_lo": 12, "target_hi": 12, "asked": 40, "over": 1},
         f"Вийшло 13 слайдів замість 12: {_ONE}. Найбільше можна 12 слайдів, тому ціль — 12."),
        ({"total": 2, "target_lo": 2, "target_hi": 2, "asked": 1},
         "Найменше — 2 слайди: титульний і один слайд змісту."),
        # «на 100» і «на 0» (R4-7.4) — ті самі речення, що й для 40 і 1.
        ({"total": 12, "target_lo": 12, "target_hi": 12, "asked": 100},
         "Найбільше можна 12 слайдів, тому ціль — 12."),
        ({"total": 2, "target_lo": 2, "target_hi": 2, "asked": 0},
         "Найменше — 2 слайди: титульний і один слайд змісту."),
        ({"total": 9, "target_lo": 5, "target_hi": 7, "asked": 7, "over": 1},
         f"Вийшло 9 слайдів замість 5–7: {_ONE}."),
        (_stats(total=5, rewritten=1, over=1),
         f"Текст скорочено, щоб уміститися в 4 слайди. Вийшло 5 слайдів замість 4: {_ONE}."),
    ],
)
def test_пояснення_на_картці(stats: dict[str, int], note: str) -> None:
    assert document_note("pptx", stats) == note
    assert StoredDocument("m", "pptx", "Т", stats).payload()["note"] == note


@pytest.mark.parametrize(
    ("fmt", "stats"),
    [("pptx", {"slides": 5, "questions": 3}),                     # давній рядок, без кількості
     ("pptx", _stats(total=4)),                                   # кількість дотримано — пояснювати нічого
     ("docx", {"sections": 4, "target_hi": 4})],
)
def test_без_пояснення_картка_та_сама(fmt: str, stats: dict[str, int]) -> None:
    payload = StoredDocument("m", fmt, "Т", stats).payload()      # type: ignore[arg-type]
    assert "note" not in payload
    assert set(payload) == {"format", "title", "filename", "stats"}


def test_ціль_відновлюється_з_підсумку() -> None:
    assert stored_target({"slides": 5, "questions": 3}) is None
    assert stored_target({"total": 9, "target_lo": 5, "target_hi": 7, "asked": 7}) == SlideTarget(5, 7, 7)
    clamped = {"total": 12, "target_lo": 12, "target_hi": 12, "asked": 40}
    assert stored_target(clamped) == SlideTarget(12, 12, 40)


def _digest(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return hashlib.sha256(b"".join(z.read(n) for n in sorted(z.namelist())
                                       if not n.startswith("docProps/"))).hexdigest()


class _Counting(_Rewriter):
    """Модель, яку завантаження не мусить кликати ніколи."""

    def __init__(self) -> None:
        super().__init__("", None)

    def chat_stream(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("завантаження файлу покликало модель")


async def test_завантаження_ніколи_не_кличе_модель(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings(tmp_path, worker_mode="inline")
    async with api_client(settings) as (client, application):
        session = await _ready(client)
        # Хід 1: скорочення прийнято (rewritten = 1). Хід 2: скорочення вимкнено — перевищення (over = 1).
        application.state.services._backend = _Rewriter(FIRST, SECOND)
        rewritten = (await client.post("/api/chat", json={"sessionId": session["id"], "message": ASK}))
        from app.export import count

        monkeypatch.setattr(count, "REWRITE_ENABLED", False)
        application.state.services._backend = _Rewriter(FIRST, None)
        over = (await client.post("/api/chat", json={"sessionId": session["id"], "message": ASK}))
        counting = _Counting()
        application.state.services._backend = counting
        files: dict[str, list[bytes]] = {}
        for response in (rewritten, over):
            message_id = response.headers["x-message-id"]
            url = f"/api/messages/{message_id}/file"
            files[message_id] = [(await client.get(url)).content for _ in range(2)]
        history = (await client.get(f"/api/sessions/{session['id']}/messages")).json()

    assert counting.calls == []
    documents = {m["id"]: m["document"] for m in history if m.get("document")}
    first_id, second_id = files
    assert documents[first_id]["stats"]["rewritten"] == 1 and documents[second_id]["stats"]["over"] == 1
    for message_id, (one, two) in files.items():
        assert _digest(one) == _digest(two)
        # Ціль збережено: колода з завантаження має стільки слайдів, скільки показала картка.
        assert len(Presentation(io.BytesIO(one)).slides) == documents[message_id]["stats"]["total"]
