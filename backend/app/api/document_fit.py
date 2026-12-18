"""Одне скорочення тексту моделлю, коли презентація не вміщується в названу кількість слайдів.

Рендерер уже зробив усе, що можна без моделі (`render_pptx._fit_to_target`): ущільнив розділи до
18 pt і злив зайві. Якщо слайдів і далі більше, ніж просили, модель ОДИН раз переписує текст
коротше (відповідь користувача на Q2, 13.12.2026); не вийшло — лишається перший текст, а картка
файлу пояснює, чому слайдів більше.

ЧОМУ ТАК ОБЕРЕЖНО
  • Перший файл зібрано ДО скорочення, а текст і рядок файлу пише `finally` чату однією
    транзакцією для того тексту, що лишився (R3-2). Хоч би що сталося тут — тайм-аут, помилка,
    закрита вкладка, — в історії й у файлі той самий текст.
  • Другий текст проходить те саме чищення посилань, що й перший (`parse_citations`): вигаданий
    маркер [n] означає вигаданий факт, і такий текст відкидається (R3-1).
  • Системний промпт — власний (`shorten.REWRITE_SYSTEM_UK` + роль асистента), без RAG-правил
    чату про «уривки»: уривків тут немає, і модель коментувала їхню «достатність» (SC-C-1).
  • Потік моделі закривається на будь-якому виході (`aclosing`): інакше LM Studio догенерував би
    відповідь у нікуди, зайнявши GPU.
  • Рендерер — лише всередині функцій і лише в потоці: він CPU-bound, а event loop мусить і далі
    помічати, що вкладку закрили.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol

from app.api.events import CHAT_CITATIONS, CHAT_REWRITE, CHAT_TOKEN, sse_frame
from app.export import count, shorten
from app.export.outline import strip_preamble
from app.generation.citations import extract_ordinals, merge_page_ranges, parse_citations

if TYPE_CHECKING:
    from app.domain import AssistantConfig, Citation, RetrievedChunk
    from app.export.intent import DocumentFormat, SlideTarget
    from app.export.render_pptx import FitReport

__all__ = ["Kept", "RewriteCancelled", "RewriteTimeout", "needs_rewrite", "rewrite"]

log = logging.getLogger("asistent.api.document_fit")

# Запас понад довжину першого тексту: скорочений не довший, а стеля — як у генерації файлу.
_MAX_TOKENS = 2900
_TOKENS_SLACK = 100


@dataclass(frozen=True, slots=True)
class Kept:
    """Текст, з якого зібрано файл, і що з нього вийшло. Незмінний: чат замінює його одним
    присвоєнням, тож `finally` ніколи не запише напівпереписаний текст."""

    content: str
    title: str
    format: DocumentFormat
    stats: dict[str, int] = field(default_factory=dict)
    report: FitReport | None = None
    meta_dropped: int = 0        # службових речень моделі прибрано з тексту (R4-2), для телеметрії


class RewriteTimeout(Exception):
    """Скорочення не вклалося в `count.REWRITE_TIMEOUT_S`."""


class RewriteCancelled(Exception):
    """Викладач натиснув «Стоп» або закрив вкладку посеред скорочення."""


class _Disconnectable(Protocol):
    async def is_disconnected(self) -> bool: ...


class _Cancel(Protocol):
    def is_set(self) -> bool: ...
    def cancel(self) -> None: ...


class _Events(Protocol):
    def event(self, name: str, **kw: Any) -> None: ...


def _system_message(persona: str, instruction: str) -> str:
    """Правила скорочення, роль асистента (те саме обрізання, що й у чаті) й інструкція — без
    `SYSTEM_RULES_UK`: їх `build_system_prompt` ставить першими, тож роль — те, що після них."""
    from app.generation.prompt_builder import SYSTEM_RULES_UK, build_system_prompt

    role = build_system_prompt(persona).removeprefix(SYSTEM_RULES_UK).strip()
    return "\n\n".join(part for part in (shorten.REWRITE_SYSTEM_UK, role, instruction) if part)


def needs_rewrite(kept: Kept, target: SlideTarget | None) -> bool:
    """Скорочувати, лише коли рендерер вичерпав своє: слайдів більше за верхню межу, бо розділ чи
    вікторина не вміщуються навіть шрифтом 18 pt або зайвих розділів не вдалося злити."""
    report = kept.report
    if not count.REWRITE_ENABLED or target is None or report is None:
        return False
    if report.counted <= target.hi:
        return False
    return report.over > 0 or report.over_quiz > 0 or report.extra_sections > 0


async def rewrite(
    request: _Disconnectable,
    *,
    backend: Any,
    model_id: str | None,
    config: AssistantConfig,
    first: Kept,
    target: SlideTarget,
    evidence: Sequence[RetrievedChunk],
    build: Callable[[str], Kept | None],
    cancel: _Cancel,
    message_id: str,
    frame: Callable[[str, dict[str, Any]], str],
    telemetry: _Events,
) -> AsyncIterator[str | Kept]:
    """Кадри SSE скорочення; якщо другий текст прийнято — ще й його `Kept` (чат бере його замість
    першого). Помилки моделі, тайм-аут і «Стоп» лишають перший текст (кадр `kept`); `CancelledError`
    (закрита вкладка) не ловиться — його переживає `finally` чату."""
    from app.backends.base import ChatParams
    from app.generation.prompt_builder import estimate_tokens_uk

    report = first.report
    assert report is not None
    plan = count.plan_for(target)
    started = time.perf_counter()
    accepted: Kept | None = None
    reason = "error"
    after: int | None = None
    timed_out = cancelled = repaired = False
    second_cites: list[Citation] = []
    yield sse_frame(CHAT_REWRITE, {"messageId": message_id, "phase": "start", "target": target.hi,
                                   "total": report.counted, "text": ""})
    try:
        system = _system_message(config.instructions, shorten.instruction(first.content, report, target))
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": first.content},
        ]
        params = ChatParams(
            temperature=config.temperature,
            max_tokens=min(_MAX_TOKENS, estimate_tokens_uk(first.content) + _TOKENS_SLACK),
            repeat_penalty=config.repeat_penalty,
            # Завжди без міркувань: з ними перший токен за ≈ 23 с, і скорочення не вкладається (SC-P-16).
            reasoning="off",
        )
        rewrite_cancel = asyncio.Event()
        parts: list[str] = []
        loop = asyncio.get_running_loop()
        deadline = loop.time() + count.REWRITE_TIMEOUT_S
        async with contextlib.aclosing(
            backend.chat_stream(messages, params=params, model=model_id, cancel=rewrite_cancel)
        ) as stream:
            # Дедлайн на кожен фрагмент, а не `wait_for` навколо циклу: цикл віддає кадри, і
            # тайм-аут навколо `yield` скасував би задачу Starlette, а не виклик моделі.
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise RewriteTimeout
                try:
                    delta = await asyncio.wait_for(anext(stream), remaining)
                except StopAsyncIteration:
                    break
                except TimeoutError:
                    raise RewriteTimeout from None
                if cancel.is_set() or await request.is_disconnected():
                    cancel.cancel()
                    rewrite_cancel.set()
                    raise RewriteCancelled
                parts.append(delta)
                yield frame(CHAT_TOKEN, {"messageId": message_id, "delta": delta})
        if cancel.is_set() or await request.is_disconnected():
            raise RewriteCancelled
        # R3-1: те саме чищення, що й у першого тексту; номери — ті самі `evidence`, без перенумерації.
        second_clean, second_cites, unresolved = parse_citations(strip_preamble("".join(parts)), evidence)
        # R4-1: вікторину, понижену до жирного рядка, — назад у заголовок; далі всі правила — на цьому тексті.
        second_clean, repaired = shorten.repair_quiz_heading(first.content, second_clean, plan)
        first_ords = set(extract_ordinals(first.content))
        second_ords = set(extract_ordinals(second_clean))
        markers_ok = not unresolved and second_ords <= first_ords
        second = await asyncio.to_thread(build, second_clean) if markers_ok else None
        verdict = shorten.accept(
            first.content, second_clean, report, second.report if second is not None else None, plan,
            unresolved=unresolved, first_ords=first_ords, second_ords=second_ords,
        )
        reason = verdict.reason
        if second is not None and second.report is not None:
            after = second.report.counted
        if verdict.accepted and second is not None:
            accepted = replace(second, stats={**second.stats, "rewritten": 1})
    except RewriteTimeout:
        timed_out, reason = True, "timeout"
        log.warning("Скорочення під %s слайдів не вклалося в %.0f с — лишаю перший текст",
                    target.hi, count.REWRITE_TIMEOUT_S)
    except RewriteCancelled:
        cancelled, reason = True, "cancelled"
    except asyncio.CancelledError:
        # Вкладку закрили (Starlette скасовує стрім): перший текст запише `finally` чату.
        cancelled, reason = True, "disconnected"
        raise
    except Exception:
        log.exception("Скорочення тексту під %s слайдів не вдалося — лишаю перший текст", target.hi)
    finally:
        telemetry.event(
            "document_rewrite",
            duration_ms=int((time.perf_counter() - started) * 1000),
            ok=accepted is not None,
            error_code=None if accepted is not None else reason,
            meta={"target": target.hi, "total_before": report.counted, "total_after": after,
                  "accepted": accepted is not None, "cancelled": cancelled, "timed_out": timed_out,
                  "reason": reason, "repaired": int(repaired)},
        )
    if accepted is None:
        yield sse_frame(CHAT_REWRITE, {"messageId": message_id, "phase": "kept", "target": target.hi,
                                       "total": report.counted, "text": first.content})
        return
    yield accepted
    from app.api.schemas import citation_out

    yield frame(CHAT_CITATIONS, {
        "messageId": message_id,
        "citations": [citation_out(c) for c in second_cites],
        "merged": [citation_out(c) for c in merge_page_ranges(second_cites)],
        "unresolved": [],
    })
    yield sse_frame(CHAT_REWRITE, {"messageId": message_id, "phase": "done", "target": target.hi,
                                   "total": after, "text": ""})
