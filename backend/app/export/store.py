"""Таблиця `message_documents` і збирання файлу з повідомлення з історії.

Окремо від `db/repositories.py`: фундамент контракту не переписується, а цей
модуль торкається рівно однієї своєї таблиці (міграція 0002) і читає
повідомлення та фрагменти.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import cast

from app.db.repositories import ChunkRepo, DocumentRepo
from app.domain import Chunk, ChunkLevel, PageClass, RetrievedChunk
from app.export import theme
from app.export.count import counted_total, plural
from app.export.intent import (
    FORMATS,
    MAX_SLIDES,
    MIN_SLIDES,
    DocumentFormat,
    SlideTarget,
    detect_document_request,
)
from app.export.outline import parse_markdown
from app.export.render import RenderedFile, SourceRef, document_filename, render_document

__all__ = [
    "FormatRequired",
    "MessageNotFound",
    "StoredDocument",
    "document_note",
    "load_document",
    "previous_topic",
    "render_message",
    "save_document",
    "session_documents",
    "sources_from_evidence",
    "sources_from_map",
    "stored_target",
]


class MessageNotFound(LookupError):
    """Немає такої відповіді асистента або вона порожня."""


class FormatRequired(ValueError):
    """Відповідь без замовленого файлу, а формат не вказано."""


@dataclass(frozen=True, slots=True)
class StoredDocument:
    message_id: str
    format: DocumentFormat
    title: str
    stats: dict[str, int] = field(default_factory=dict)

    def payload(self) -> dict[str, object]:
        """Те, що бачить UI: картка файлу під відповіддю. `note` — лише коли викладач назвав
        кількість слайдів і є що пояснити: без кількості картка така сама, як була."""
        out: dict[str, object] = {
            "format": self.format,
            "title": self.title,
            "filename": document_filename(self.title, self.format),
            "stats": dict(self.stats),
        }
        if note := document_note(self.format, self.stats):
            out["note"] = note
        return out


def _slides(number: int) -> str:
    return f"{number} {plural(number, 'слайд', 'слайди', 'слайдів')}"


def document_note(fmt: str, stats: dict[str, int]) -> str:
    """Чому слайдів стільки, скільки є, — з `stats` на момент створення файлу (крок 5)."""
    high = stats.get("target_hi", 0)
    if fmt != "pptx" or not high:
        return ""
    low = stats.get("target_lo", high)
    wanted = f"{low}–{high}" if low != high else str(high)
    total = counted_total(stats)
    lines: list[str] = []
    if stats.get("rewritten"):
        word = plural(high, "слайд", "слайди", "слайдів")
        lines.append(f"Текст скорочено, щоб уміститися в {wanted} {word}.")
    reasons: list[str] = []
    if over := stats.get("over", 0):
        verb = plural(over, "не вміщується", "не вміщуються", "не вміщуються")
        reasons.append(f"{over} {plural(over, 'розділ', 'розділи', 'розділів')} {verb} на один слайд "
                       "навіть шрифтом 18 pt")
    if extra := stats.get("extra", 0):
        more = "ще " if reasons else ""
        reasons.append(f"{more}{extra} {plural(extra, 'розділ', 'розділи', 'розділів')} не вдалося об'єднати "
                       "з сусідніми")
    if over_quiz := stats.get("over_quiz", 0):
        reasons.append(f"питання для самоперевірки займають {_slides(over_quiz + 1)}")
    if over_sources := stats.get("over_sources", 0):
        reasons.append(f"список джерел займає {_slides(over_sources + 1)}")
    if reasons:
        lines.append(f"Вийшло {_slides(total)} замість {wanted}: {'; '.join(reasons)}.")
    elif stats.get("short"):
        lines.append(f"Вийшло {_slides(total)} замість {wanted}: у знайдених матеріалах замало змісту "
                     "на більше.")
    if stats.get("quiz_notes"):
        lines.append("Питання для самоперевірки — у нотатках доповідача останнього слайда змісту.")
    elif stats.get("quiz_omitted"):
        lines.append(f"Питань для самоперевірки немає: на {_slides(high)} для них немає місця.")
    asked = stats.get("asked", high)
    if asked > MAX_SLIDES:
        # Ціль, а не результат: вийти може й інше число — його пояснює речення вище (SC-C-7).
        lines.append(f"Найбільше можна {_slides(MAX_SLIDES)}, тому ціль — {MAX_SLIDES}.")
    elif asked < MIN_SLIDES:
        lines.append(f"Найменше — {_slides(MIN_SLIDES)}: титульний і один слайд змісту.")
    return " ".join(lines)


def stored_target(stats: dict[str, int]) -> SlideTarget | None:
    """Ціль, з якою файл збирали в чаті, — щоб завантаження зібрало ту саму колоду."""
    high = stats.get("target_hi", 0)
    if not high:
        return None
    low = stats.get("target_lo", high)
    return SlideTarget(low, high, stats.get("asked", high))


def save_document(con: sqlite3.Connection, message_id: str, fmt: DocumentFormat,
                  title: str, stats: dict[str, int]) -> StoredDocument:
    con.execute(
        "INSERT OR REPLACE INTO message_documents (message_id, format, title, stats_json)"
        " VALUES (?, ?, ?, ?)",
        (message_id, fmt, title, json.dumps(stats, ensure_ascii=False)),
    )
    return StoredDocument(message_id, fmt, title, dict(stats))


def load_document(con: sqlite3.Connection, message_id: str) -> StoredDocument | None:
    row = con.execute(
        "SELECT * FROM message_documents WHERE message_id=?", (message_id,)
    ).fetchone()
    return _stored(row) if row is not None else None


def session_documents(con: sqlite3.Connection, session_id: str) -> dict[str, StoredDocument]:
    rows = con.execute(
        "SELECT d.* FROM message_documents d JOIN chat_messages m ON m.id = d.message_id"
        " WHERE m.session_id=?",
        (session_id,),
    ).fetchall()
    return {row["message_id"]: _stored(row) for row in rows}


def _stored(row: sqlite3.Row) -> StoredDocument:
    try:
        stats = {str(k): int(v) for k, v in json.loads(row["stats_json"] or "{}").items()}
    except (ValueError, TypeError, AttributeError):
        stats = {}
    return StoredDocument(row["message_id"], row["format"], row["title"] or "", stats)


# --------------------------------------------------------------- історія
def previous_topic(con: sqlite3.Connection, session_id: str, before_message_id: str) -> str:
    """Тема для «зроби з цього презентацію»: попереднє звичайне питання.

    Прохання про файл без теми пропускаємо («зроби з цього таблицю» одразу
    після «зроби з цього презентацію» стосується того самого питання), а
    прохання з темою віддає саме тему. Порядок — за rowid: `created_at` має
    секундну точність, і два ходи в межах секунди переплутали б місцями.
    """
    rows = con.execute(
        "SELECT content FROM chat_messages WHERE session_id=? AND role='user'"
        " AND rowid < (SELECT rowid FROM chat_messages WHERE id=?)"
        " ORDER BY rowid DESC LIMIT 8",
        (session_id, before_message_id),
    ).fetchall()
    # Перший рядок — поточне питання: його вставлено перед відповіддю.
    for row in rows[1:]:
        text = (row["content"] or "").strip()
        request = detect_document_request(text)
        if request is None:
            return text
        if request.topic:
            return request.topic
    return ""


def _question_before(con: sqlite3.Connection, session_id: str, message_id: str) -> str:
    row = con.execute(
        "SELECT content FROM chat_messages WHERE session_id=? AND role='user'"
        " AND rowid < (SELECT rowid FROM chat_messages WHERE id=?)"
        " ORDER BY rowid DESC LIMIT 1",
        (session_id, message_id),
    ).fetchone()
    return (row["content"] or "").strip() if row is not None else ""


# ---------------------------------------------------------------- джерела
def sources_from_evidence(evidence: Sequence[RetrievedChunk]) -> dict[int, SourceRef]:
    return {
        rc.ordinal_in_prompt: SourceRef(
            rc.ordinal_in_prompt, rc.document_title or "Без назви", rc.chunk.citation_label()
        )
        for rc in evidence
        if rc.ordinal_in_prompt
    }


def sources_from_map(con: sqlite3.Connection, mapping: dict[str, str]) -> dict[int, SourceRef]:
    """Мапа повідомлення «[n] → chunk_uid» → назви документів і сторінки.

    Фрагмент, якого вже немає (документ видалено чи переіндексовано), просто
    випадає зі списку джерел: маркер у тексті лишається, але без підпису.

    Для рисунків (`figures.py`) джерело несе ще й документ (id, файл, sha256) і
    фізичні сторінки фрагмента: не більше `FIGURE_PAGES_PER_REF`, у межах файлу,
    без сканів. Картка документа (L0) сторінок не має.
    """
    chunks = ChunkRepo(con)
    documents = DocumentRepo(con)
    titles: dict[str, str] = {}
    files: dict[str, tuple[str, str]] = {}
    pages: dict[str, tuple[int, frozenset[int]]] = {}
    out: dict[int, SourceRef] = {}
    for key, uid in mapping.items():
        try:
            ordinal = int(key)
        except (TypeError, ValueError):
            continue
        chunk = chunks.by_uid(uid)
        if chunk is None:
            continue
        doc_id = chunk.document_id
        if doc_id not in titles:
            titles[doc_id] = chunks.document_title(doc_id) or "Без назви"
            document = documents.get(doc_id)
            files[doc_id] = (document.stored_path, document.content_sha256) if document else ("", "")
            pages[doc_id] = _page_bounds(con, doc_id, document.page_count if document else 0)
        stored_path, sha = files[doc_id]
        out[ordinal] = SourceRef(ordinal, titles[doc_id], chunk.citation_label(), document_id=doc_id,
                                 stored_path=stored_path, content_sha=sha,
                                 pages=_chunk_pages(chunk, *pages[doc_id]))
    return out


def _page_bounds(con: sqlite3.Connection, document_id: str, page_count: int) -> tuple[int, frozenset[int]]:
    """Остання фізична сторінка документа й скановані сторінки — один запит кожне."""
    row = con.execute("SELECT MAX(page_number) AS last FROM pages WHERE document_id=?",
                      (document_id,)).fetchone()
    last = row["last"] if row is not None and row["last"] is not None else page_count
    scanned = con.execute("SELECT page_number FROM pages WHERE document_id=? AND page_class=?",
                          (document_id, PageClass.SCANNED.value)).fetchall()
    return int(last or 0), frozenset(int(r["page_number"]) for r in scanned)


def _chunk_pages(chunk: Chunk, last: int, scanned: frozenset[int]) -> tuple[int, ...]:
    """Фізичні сторінки фрагмента (з 1) для рисунків: перші `FIGURE_PAGES_PER_REF`, без сканів."""
    first = chunk.page_from
    if chunk.level == ChunkLevel.DOCUMENT_CARD or first is None or first < 1:
        return ()
    end = min(chunk.page_to or first, first + theme.FIGURE_PAGES_PER_REF - 1)
    return tuple(p for p in range(first, end + 1) if 1 <= p <= last and p not in scanned)


# ------------------------------------------------------------- збирання
def render_message(con: sqlite3.Connection, message_id: str, fmt: str | None = None, *,
                   today: date | None = None) -> RenderedFile:
    """Зібрати файл із відповіді асистента.

    Без `fmt` — той формат, що просили в чаті. З `fmt` — будь-яку відповідь
    можна забрати у Word (чи PowerPoint, чи Excel) і без прохання наперед.
    """
    row = con.execute(
        "SELECT id, session_id, role, content, citation_map_json FROM chat_messages WHERE id=?",
        (message_id,),
    ).fetchone()
    if row is None or row["role"] != "assistant" or not (row["content"] or "").strip():
        raise MessageNotFound(message_id)
    stored = load_document(con, message_id)
    requested = fmt or (stored.format if stored is not None else None)
    if requested not in FORMATS:
        raise FormatRequired(str(fmt))
    chosen = cast(DocumentFormat, requested)
    try:
        mapping = json.loads(row["citation_map_json"] or "{}")
    except ValueError:
        mapping = {}
    fallback = (stored.title if stored is not None else "") or _question_before(
        con, row["session_id"], message_id
    )
    outline = parse_markdown(row["content"], fallback_title=fallback)
    target = stored_target(stored.stats) if stored is not None and stored.format == chosen == "pptx" else None
    return render_document(outline, chosen, sources_from_map(con, mapping), today=today, target=target)
