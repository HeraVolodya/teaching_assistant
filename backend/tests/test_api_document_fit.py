"""Одне скорочення тексту під названу кількість слайдів (`app/api/document_fit.py`, TASK-20261213).

Модель тут — підставна: перший потік віддає текст, що не вміщується на 4 слайди, другий —
скорочення (або нічого, або вигаданий маркер, або зависає). Перевіряється те, що бачить викладач:
кадри чату, текст в історії, картка й файл — і що вони завжди описують один і той самий текст.
"""

from __future__ import annotations

import asyncio
import gc
import io
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import pytest
from pptx import Presentation

from app.api import document_fit
from app.backends.base import BackendHealth, ChatParams, LoadConfig, Messages, ModelInfo
from app.export import count, render_pptx, shorten
from app.export.intent import DocumentRequest, SlideTarget
from app.export.outline import parse_markdown
from app.generation import generator
from app.generation.prompt_builder import SYSTEM_RULES_UK, estimate_tokens_uk
from tests.helpers_api import (
    SAMPLE_TEXT,
    api_client,
    create_assistant,
    make_settings,
    read_sse,
    upload_text,
    wait_for_status,
)
from tests.test_export_render_count import TOPO_USER

# Корпус на чотири фрагменти: номери [1]…[4] існують, перший текст посилається лише на [1] і [2].
_CORPUS = {
    "balistyka.txt": SAMPLE_TEXT,
    "derivatsiia.txt": "Деривація снаряда — це відхилення снаряда від площини стрільби внаслідок його "
                       "обертання. Деривацію враховують поправкою за таблицями стрільби гаубиці.",
    "pozytsii.txt": "Вогнева позиція батареї обладнується з урахуванням маскування. Деривація снаряда на "
                    "вогневій позиції враховується старшим офіцером батареї під час підготовки установок.",
    "pryviazka.txt": "Топогеодезична прив'язка вогневої позиції визначає координати основної гармати. "
                     "Поправки на деривацію снаряда вносять у дані для стрільби разом із поправками "
                     "на вітер.",
}
ASK = "Зроби презентацію на 4 слайди про деривацію снаряда"
TITLE = "# Топогеодезична прив'язка вогневих позицій"
FIRST = TOPO_USER                     # на 4 слайди — 6: розділ не вміщується, зайвий розділ не зливається
SECOND = f"""{TITLE}

## Визначення та елементи
- Прив'язка дає вихідні топогеодезичні дані [1].
- Визначають координати й висоту основної гармати [1].

## Порядок постановки завдання
- Старший офіцер батареї вказує точки стояння й наводки [1].
- Він визначає спосіб контролю й час роботи [1].

## Документування
- Результати заносять у картку топогеодезичної прив'язки [2].
- Контроль фіксують у картці контролю [2].
"""
_LONG = ("Старший офіцер батареї зазначає точки стояння основної гармати та бусолі, порядок їх закріплення "
         "на місцевості, точки наводки, орієнтирні напрямки й спосіб контролю виконаної роботи [1].")
SECOND_LONG = SECOND.replace("- Він визначає спосіб контролю й час роботи [1].",
                             "\n".join([f"- {_LONG}"] * 7))


def _total(text: str, n: int = 4) -> int:
    return render_pptx.fit_report(parse_markdown(text, fallback_title="т"), {}, SlideTarget(n, n, n)).total


class _Rewriter:
    """Підставна модель: перший потік — `first`, другий — `second` (скорочення)."""

    name = "rewriter"

    def __init__(self, first: str, second: str | None = None, *, delay: float = 0.0,
                 after_first: Callable[[], Awaitable[Any]] | None = None) -> None:
        self.first, self.second = first, second
        self.delay = delay
        self.after_first = after_first
        self.calls: list[tuple[Messages, ChatParams | None]] = []
        self.closed: list[int] = []

    async def health(self) -> BackendHealth:
        return BackendHealth(ok=True, api_version="stub")

    async def list_models(self) -> list[ModelInfo]:
        return []

    async def load_model(self, cfg: LoadConfig) -> ModelInfo:
        return ModelInfo(key="rewriter", loaded=True)

    async def chat_stream(self, messages: Messages, *, params: ChatParams | None = None,
                          model: str | None = None, cancel: Any = None,
                          warm: bool = True) -> AsyncIterator[str]:
        index = len(self.calls)
        self.calls.append((list(messages), params))
        try:
            if index == 0:
                for piece in self.first.split(" "):
                    yield piece + " "
                return
            if self.delay:
                await asyncio.sleep(self.delay)
            for number, piece in enumerate((self.second or "").split(" ")):
                yield piece + " "
                if number == 0 and self.after_first is not None:
                    await self.after_first()
        finally:
            self.closed.append(index)


async def _ready(client: Any) -> dict[str, Any]:
    assistant = await create_assistant(client, "Артилерія")
    collection_id = assistant["collections"][0]["id"]
    for name, text in _CORPUS.items():
        document = await upload_text(client, collection_id, name=name, text=text)
        await wait_for_status(client, collection_id, document["id"])
    return (await client.post("/api/sessions", json={"assistantId": assistant["id"]})).json()


def _frames(body: str, kind: str) -> list[dict[str, Any]]:
    return [json.loads(data) for event, data in read_sse(body) if event == kind]


def _rows(application: Any, message_id: str) -> tuple[str, dict[str, int] | None]:
    with application.state.services.db.connection() as con:
        content = con.execute("SELECT content FROM chat_messages WHERE id=?", (message_id,)).fetchone()
        doc = con.execute("SELECT stats_json FROM message_documents WHERE message_id=?",
                          (message_id,)).fetchone()
    return content["content"], (json.loads(doc["stats_json"]) if doc is not None else None)


def _rewrite_events(application: Any, name: str = "document_rewrite") -> list[dict[str, Any]]:
    with application.state.services.db.connection() as con:
        rows = con.execute("SELECT meta_json FROM events WHERE name=? ORDER BY id", (name,)).fetchall()
    return [json.loads(r["meta_json"]) for r in rows]


async def _turn(tmp_path: Any, backend: _Rewriter, message: str = ASK) -> dict[str, Any]:
    settings = make_settings(tmp_path, worker_mode="inline")
    async with api_client(settings) as (client, application):
        session = await _ready(client)
        application.state.services._backend = backend
        response = await client.post("/api/chat", json={"sessionId": session["id"], "message": message})
        message_id = response.headers["x-message-id"]
        file_response = await client.get(f"/api/messages/{message_id}/file")
        history = (await client.get(f"/api/sessions/{session['id']}/messages")).json()
        content, stats = _rows(application, message_id)
        events = _rewrite_events(application)
        generated = _rewrite_events(application, "document_generated")
    return {"body": response.text, "events": [e for e, _ in read_sse(response.text)], "file": file_response,
            "stored": next(m for m in history if m["id"] == message_id), "content": content, "stats": stats,
            "telemetry": events, "generated": generated}


def _slides(file_response: Any) -> int:
    return len(Presentation(io.BytesIO(file_response.content)).slides)


def test_передумови_фікстур() -> None:
    assert _total(FIRST) == 6
    assert _total(SECOND) == 4
    assert 4 < _total(SECOND_LONG) < 6


# ------------------------------------------------------------------ 1–2
async def test_без_кількості_кадри_як_були(tmp_path) -> None:
    backend = _Rewriter(FIRST, SECOND)
    turn = await _turn(tmp_path, backend, "Зроби презентацію про деривацію снаряда")
    assert "chat.rewrite" not in turn["events"] and len(backend.calls) == 1
    events = turn["events"]
    assert events[-2:] == ["chat.file", "chat.done"]
    assert events.index("chat.citations") < events.index("chat.file")
    assert set(events) == {"chat.progress", "chat.debug", "chat.token", "chat.citations", "chat.file",
                           "chat.done"}
    stats = turn["stored"]["document"]["stats"]
    assert "total" not in stats and "target_hi" not in stats and "note" not in turn["stored"]["document"]
    assert turn["telemetry"] == []


async def test_з_кількістю_що_вміщується_скорочення_немає(tmp_path) -> None:
    backend = _Rewriter(SECOND, FIRST)
    turn = await _turn(tmp_path, backend)
    assert "chat.rewrite" not in turn["events"] and len(backend.calls) == 1
    document = turn["stored"]["document"]
    assert document["stats"]["total"] == 4 == _slides(turn["file"])
    # Кількість дотримано; пояснення лише одне — вікторини на 4 слайди немає (R4-5).
    assert document["note"] == "Питань для самоперевірки немає: на 4 слайди для них немає місця."
    assert "meta_dropped" not in turn["generated"][0]


# ------------------------------------------------------------------ 3–4
async def test_одне_скорочення_і_файл_з_другого_тексту(tmp_path) -> None:
    backend = _Rewriter(FIRST, SECOND)
    turn = await _turn(tmp_path, backend)
    assert len(backend.calls) == 2
    starts = [f for f in _frames(turn["body"], "chat.rewrite") if f["phase"] == "start"]
    assert [f["phase"] for f in _frames(turn["body"], "chat.rewrite")] == ["start", "done"]
    assert (starts[0]["target"], starts[0]["total"]) == (4, 6)
    events = turn["events"]
    rewrite_at = events.index("chat.rewrite")
    # Після «start» — токени скорочення, потім цитати другого тексту, «done», файл, кінець.
    assert events[rewrite_at + 1] == "chat.token"
    tail = [e for e in events[rewrite_at + 1:] if e != "chat.token"]
    assert tail == ["chat.citations", "chat.rewrite", "chat.file", "chat.done"]
    assert turn["content"] == SECOND.strip()
    assert turn["stats"]["rewritten"] == 1 and turn["stats"]["total"] == 4
    assert _slides(turn["file"]) == 4
    assert turn["stored"]["document"]["note"] == (
        "Текст скорочено, щоб уміститися в 4 слайди. "
        "Питань для самоперевірки немає: на 4 слайди для них немає місця.")
    # Виклик скорочення: без міркувань, бюджет від довжини першого тексту, інструкція в системному.
    messages, params = backend.calls[1]
    assert params is not None and params.reasoning == "off"
    stored_first = turn["telemetry"][0]
    assert stored_first["accepted"] is True and stored_first["reason"] == "accepted"
    assert stored_first["total_before"] == 6 and stored_first["total_after"] == 4
    assert params.max_tokens == min(2900, estimate_tokens_uk(messages[1]["content"]) + 100)
    assert messages[0]["role"] == "system" and "Скороти цю презентацію, щоб вона вмістилася на 4 слайди." \
        in messages[0]["content"]
    # Власні правила скорочення, а не RAG-правила чату про «уривки» (SC-C-1).
    assert messages[0]["content"].startswith(shorten.REWRITE_SYSTEM_UK)
    assert SYSTEM_RULES_UK not in messages[0]["content"]
    assert stored_first["repaired"] == 0
    # Користувацьке повідомлення — перший текст, без контексту пошуку (вікно 8K).
    assert messages[1]["role"] == "user" and messages[1]["content"].startswith(TITLE)
    assert "Порядок постановки завдання на прив'язку" in messages[1]["content"] and len(messages) == 2


async def test_скорочення_ще_не_вміщується_другого_немає(tmp_path) -> None:
    backend = _Rewriter(FIRST, SECOND_LONG)
    turn = await _turn(tmp_path, backend)
    assert len(backend.calls) == 2
    assert turn["stats"]["rewritten"] == 1 and turn["stats"]["over"] == 1
    note = turn["stored"]["document"]["note"]
    assert note.startswith("Текст скорочено, щоб уміститися в 4 слайди. Вийшло 5 слайдів замість 4: 1 розділ")


# ------------------------------------------------------------------ 5–6, 8
async def test_вигаданий_маркер_лишає_перший_текст(tmp_path) -> None:
    backend = _Rewriter(FIRST, SECOND.replace("[2].\n- Контроль", "[3].\n- Контроль"))
    turn = await _turn(tmp_path, backend)
    kept = [f for f in _frames(turn["body"], "chat.rewrite") if f["phase"] == "kept"]
    assert len(kept) == 1 and kept[0]["text"] == turn["content"]
    assert turn["content"].startswith(TITLE) and "Порядок постановки завдання на прив'язку" in turn["content"]
    assert "rewritten" not in turn["stats"] and turn["stats"]["total"] == 6 == _slides(turn["file"])
    assert turn["telemetry"][0]["reason"] == "new_marker"
    assert "chat.file" in turn["events"]


async def test_тайм_аут_лишає_перший_текст_і_закриває_потік(tmp_path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(count, "REWRITE_TIMEOUT_S", 0.2)
    backend = _Rewriter(FIRST, SECOND, delay=5.0)
    started = time.perf_counter()
    turn = await _turn(tmp_path, backend)
    assert time.perf_counter() - started < 5.0
    assert [f["phase"] for f in _frames(turn["body"], "chat.rewrite")] == ["start", "kept"]
    assert "rewritten" not in turn["stats"] and turn["stats"]["over"] == 1
    assert 1 in backend.closed                                   # потік скорочення закрито
    assert turn["telemetry"][0]["timed_out"] is True and turn["telemetry"][0]["reason"] == "timeout"


async def test_тайм_аут_рахується_на_кожен_фрагмент(monkeypatch: pytest.MonkeyPatch) -> None:
    """Сам цикл скорочення: дедлайн спрацьовує за ≈ REWRITE_TIMEOUT_S, а не за 5 с сну моделі."""
    monkeypatch.setattr(count, "REWRITE_TIMEOUT_S", 0.2)
    backend = _Rewriter("", SECOND, delay=5.0)
    backend.calls.append(([], None))                             # наступний виклик — «другий»
    first = _kept(FIRST)

    class _Request:
        async def is_disconnected(self) -> bool:
            return False

    started = time.perf_counter()
    out = [item async for item in _rewrite(backend, first, _Request(), generator.CancelToken())]
    assert time.perf_counter() - started < 0.2 + 0.5
    assert 1 in backend.closed
    assert '"phase": "kept"' in out[-1] or '"phase":"kept"' in out[-1]


async def test_скорочення_вимкнено_перевищення_з_поясненням(tmp_path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(count, "REWRITE_ENABLED", False)
    backend = _Rewriter(FIRST, SECOND)
    turn = await _turn(tmp_path, backend)
    assert "chat.rewrite" not in turn["events"] and len(backend.calls) == 1
    assert turn["stats"]["total"] == 6 == _slides(turn["file"])
    assert turn["stored"]["document"]["note"].startswith("Вийшло 6 слайдів замість 4: 1 розділ не вміщується")


# ------------------------------------------------------------------ 9: посилання (R3-1)
async def test_групований_маркер_з_невідомим_номером_відкидається(tmp_path) -> None:
    backend = _Rewriter(FIRST, SECOND.replace("контролю [2].", "контролю [2, 14]."))
    turn = await _turn(tmp_path, backend)
    assert "rewritten" not in turn["stats"] and turn["telemetry"][0]["reason"] == "unresolved"


async def test_групований_маркер_розгортається_в_збереженому_тексті(tmp_path) -> None:
    backend = _Rewriter(FIRST, SECOND.replace("контролю [2].", "контролю [1, 2]."))
    turn = await _turn(tmp_path, backend)
    assert turn["stats"]["rewritten"] == 1
    assert "[1][2]" in turn["content"] and "[1, 2]" not in turn["content"]
    citations = _frames(turn["body"], "chat.citations")[-1]
    assert {c["ordinal"] for c in citations["citations"]} == {1, 2} and citations["unresolved"] == []


async def test_вступ_перед_скороченням_відрізається(tmp_path) -> None:
    backend = _Rewriter(FIRST, f"Ось скорочений варіант:\n\n{SECOND}")
    turn = await _turn(tmp_path, backend)
    assert turn["stats"]["rewritten"] == 1 and turn["content"] == SECOND.strip()


# ------------------------------------------------------------------ 7: обрив і «Стоп» (R3-2)
async def test_стоп_посеред_скорочення_лишає_перший_текст_і_файл(tmp_path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    tokens: list[generator.CancelToken] = []

    class _Token(generator.CancelToken):
        def __init__(self) -> None:
            super().__init__()
            tokens.append(self)

    async def press_stop() -> None:
        tokens[-1].cancel()

    monkeypatch.setattr(generator, "CancelToken", _Token)
    backend = _Rewriter(FIRST, SECOND, after_first=press_stop)
    turn = await _turn(tmp_path, backend)
    assert [f["phase"] for f in _frames(turn["body"], "chat.rewrite")] == ["start", "kept"]
    assert turn["events"][-2:] == ["chat.file", "chat.done"]
    assert "rewritten" not in turn["stats"] and turn["content"].startswith(TITLE)
    assert "Порядок постановки завдання на прив'язку" in turn["content"]
    assert 1 in backend.closed
    assert turn["telemetry"][0]["cancelled"] is True


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
async def test_закрита_вкладка_посеред_скорочення(tmp_path, monkeypatch: pytest.MonkeyPatch,
                                                 spec: str) -> None:
    """Справжній обрив на рівні ASGI: застосунок мусить завершитися сам, а текст і файл — бути
    записані для ПЕРШОГО тексту. 2.3 — Starlette слухає `http.disconnect` і скасовує стрім;
    2.4 — не слухає, і застосунок дізнається про обрив лише на наступному `send` (OSError): тоді
    скорочення, що зависло, закінчує дедлайн на фрагмент."""
    if spec == "2.4":
        monkeypatch.setattr(count, "REWRITE_TIMEOUT_S", 1.0)
    never = asyncio.Event()
    backend = _Rewriter(FIRST, SECOND, after_first=never.wait)
    settings = make_settings(tmp_path, worker_mode="inline")
    async with api_client(settings) as (client, application):
        session = await _ready(client)
        application.state.services._backend = backend
        body = json.dumps({"sessionId": session["id"], "message": ASK}).encode()
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": spec}, "http_version": "1.1",
            "method": "POST", "scheme": "http", "path": "/api/chat", "raw_path": b"/api/chat",
            "query_string": b"", "root_path": "",
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
            "server": ("127.0.0.1", 7262), "client": ("127.0.0.1", 5000),
        }
        disconnected = asyncio.Event()
        delivered = False
        chunks: list[str] = []
        headers: dict[str, str] = {}

        async def receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            if disconnected.is_set() and spec == "2.4":
                raise OSError("клієнт пішов")
            if message["type"] == "http.response.start":
                headers.update({k.decode(): v.decode() for k, v in message.get("headers", [])})
                return
            chunks.append(message.get("body", b"").decode("utf-8"))
            events = [e for e, _ in read_sse("".join(chunks))]
            if "chat.rewrite" in events and "chat.token" in events[events.index("chat.rewrite"):]:
                disconnected.set()

        task = asyncio.create_task(application(scope, receive, send))
        done, _ = await asyncio.wait({task}, timeout=10.0)
        assert task in done, "застосунок не завершився сам після обриву"
        assert disconnected.is_set()
        if not task.cancelled() and task.exception() is not None:
            assert type(task.exception()).__name__ == "ClientDisconnect"
        del task, done
        message_id = headers["x-message-id"]
        # У 2.4 генератор стріму закриває збирач сміття: даємо йому кілька обертів циклу.
        for _ in range(100):
            gc.collect()
            content, stats = _rows(application, message_id)
            if stats is not None:
                break
            await asyncio.sleep(0.05)
        file_response = await client.get(f"/api/messages/{message_id}/file")
        telemetry = _rewrite_events(application)

    assert content.startswith(TITLE) and "Порядок постановки завдання на прив'язку" in content
    assert stats is not None and "rewritten" not in stats and stats["total"] == 6
    assert file_response.status_code == 200 and _slides(file_response) == 6
    assert 1 in backend.closed                                   # потік скорочення закрито
    assert [e["reason"] for e in telemetry] == ["disconnected" if spec == "2.3" else "timeout"]


# ------------------------------------------------------------------ допоміжне
def _kept(text: str) -> document_fit.Kept:
    outline = parse_markdown(text, fallback_title="т")
    target = SlideTarget(4, 4, 4)
    return document_fit.Kept(content=text.strip(), title=outline.title, format="pptx", stats={},
                             report=render_pptx.fit_report(outline, {}, target))


async def _rewrite(backend: _Rewriter, first: document_fit.Kept, request: Any,
                   cancel: generator.CancelToken,
                   persona: str = "") -> AsyncIterator[str | document_fit.Kept]:
    from app.domain import AssistantConfig

    class _Silent:
        def event(self, name: str, **kw: Any) -> None:
            pass

    async for item in document_fit.rewrite(
        request, backend=backend, model_id=None, config=AssistantConfig(instructions=persona), first=first,
        target=SlideTarget(4, 4, 4), evidence=[], build=lambda text: None, cancel=cancel, message_id="m",
        frame=lambda event, data: f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n",
        telemetry=_Silent(),
    ):
        yield item


# ------------------------------------------------------- rev 4: промпт, вікторина, службові речення
_ROLE = "Ти — викладач артилерії."


@pytest.mark.parametrize("persona", ["", "   "])
def test_системне_скорочення_без_порожнього_блоку_ролі(persona: str) -> None:
    expected = f"{shorten.REWRITE_SYSTEM_UK}\n\nІнструкція."
    assert document_fit._system_message(persona, "Інструкція.") == expected


def test_системне_скорочення_роль_з_тим_самим_обрізанням() -> None:
    system = document_fit._system_message(_ROLE, "Інструкція.")
    assert system == f"{shorten.REWRITE_SYSTEM_UK}\n\nРОЛЬ АСИСТЕНТА:\n{_ROLE}\n\nІнструкція."
    long_role = document_fit._system_message("Опис ролі. " * 200, "І.")
    assert "(Опис ролі обрізано до ліміту 250 токенів.)" in long_role


async def test_виклик_скорочення_несе_роль_а_не_правила_чату() -> None:
    """SC-C-1: правила чату («лише за наданими нижче уривками», «якщо уривків недостатньо — напиши»)
    провокували «Надані уривки достатньо…»; у скороченні їх немає, «уривк» — лише в забороні правила 4."""
    backend = _Rewriter("", SECOND)
    backend.calls.append(([], None))                             # наступний виклик — «другий»

    class _Request:
        async def is_disconnected(self) -> bool:
            return False

    _ = [item async for item in _rewrite(backend, _kept(FIRST), _Request(), generator.CancelToken(), _ROLE)]
    system = backend.calls[1][0][0]["content"]
    assert system.startswith(f"{shorten.REWRITE_SYSTEM_UK}\n\nРОЛЬ АСИСТЕНТА:\n{_ROLE}\n\n"
                             "Скороти цю презентацію, щоб вона вмістилася на 4 слайди.")
    assert SYSTEM_RULES_UK not in system and "наданими нижче уривками" not in system
    assert "уривк" not in system.replace(shorten.REWRITE_SYSTEM_UK, "")


ASK6 = "Зроби презентацію на 6 слайдів про деривацію снаряда"
SECOND6 = f"""{TITLE}

## Визначення
- Прив'язка дає вихідні топогеодезичні дані [1].

## Елементи
- Визначають координати й висоту основної гармати [1].

## Порядок постановки завдання
- Старший офіцер батареї вказує точки стояння й наводки [1].

## Документування
- Результати заносять у картку топогеодезичної прив'язки [2].

**Питання для самоперевірки**
- Що визначають під час прив'язки? — Координати й висоту основної гармати [1].
- Куди заносять результати? — У картку топогеодезичної прив'язки [2].
"""


async def test_понижену_вікторину_повернуто_заголовком(tmp_path) -> None:
    backend = _Rewriter(FIRST, SECOND6)
    turn = await _turn(tmp_path, backend, ASK6)
    assert len(backend.calls) == 2
    assert "до них не входить" in backend.calls[1][0][0]["content"]       # інструкція R4-1
    assert turn["stats"]["rewritten"] == 1 and turn["stats"]["total"] == 6 == _slides(turn["file"])
    assert turn["stats"]["questions"] == 2
    assert "у картку топогеодезичної прив'язки [2].\n\n## Питання для самоперевірки\n- Що визначають" \
        in turn["content"]
    assert "**Питання для самоперевірки**" not in turn["content"]
    assert turn["telemetry"][0]["repaired"] == 1 and turn["telemetry"][0]["reason"] == "accepted"


_META = "Надані уривки достатньо для формування 4 слайдів з 3 розділами."


async def test_службове_речення_не_потрапляє_ні_в_історію_ні_у_файл(tmp_path) -> None:
    backend = _Rewriter(f"{SECOND}{_META}\n")
    turn = await _turn(tmp_path, backend)
    assert len(backend.calls) == 1 and turn["content"] == SECOND.strip()
    assert turn["stats"]["total"] == 4 == _slides(turn["file"])
    deck = Presentation(io.BytesIO(turn["file"].content))
    assert not any("уривки" in shape.text_frame.text for slide in deck.slides for shape in slide.shapes
                   if shape.has_text_frame)
    assert turn["generated"][0]["meta_dropped"] == 1


def test_без_кількості_службове_речення_лишається_байт_у_байт() -> None:
    from app.api.routes_chat import _build_document

    text = f"{SECOND}{_META}\n"
    plain_ = _build_document(DocumentRequest("pptx", "т"), text, [], "т")
    assert plain_ is not None and plain_.content == text.strip() and plain_.meta_dropped == 0
    counted = _build_document(DocumentRequest("pptx", "т", slides=SlideTarget(4, 4, 4)), text, [], "т")
    assert counted is not None and counted.content == SECOND.strip() and counted.meta_dropped == 1
