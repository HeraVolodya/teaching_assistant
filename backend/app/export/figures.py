"""Рисунки з процитованих сторінок PDF для слайдів — бік API (A-8).

pdfium тут не імпортується ніколи: растри зображень дістає дочірній процес
(`python -X utf8 -m app.export.figure_extract`) з тайм-аутом, а результат — і
порожній теж — лягає в кеш `paths.cache_dir/figures/<document_id>/<sha16>/`.
Тож збій чи зависання pdfium на зламаному PDF коштує рисунків одного
завантаження, а не API; наступні завантаження читають кеш і процесу не запускають.

`prepare` викликає рендерер раз на колоду (лише для сторінок, яких ще немає в
кеші), `find` — лише читає кеш. `configure` — з `lifespan` у `app/main.py`;
без нього (тести, `--no-worker` без pypdfium2) рисунків немає, а колода та сама.

Процес, що падає, не дійшовши й до документа (імпорт pypdfium2, DLL), не лишає жодного
маркера. Такий процес не запускається на кожному завантаженні: рисунків немає
`FIGURE_BACKOFF_S` секунд (чи до нового `configure`), бо кожен запуск — до 8 с під `_lock`.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.export import theme

if TYPE_CHECKING:
    from app.export.render import SourceRef

__all__ = ["Figure", "available", "configure", "find", "forget", "prepare"]

log = logging.getLogger(__name__)

_SHA_CHARS = 16          # тека кешу — за початком sha256 вмісту: переіндексований файл — нова тека
_STDERR_LINES = 20       # хвіст stderr дочірнього процесу в журналі
_OPENING = "document.inprogress"   # маркер відкриття документа; ту саму назву пише `figure_extract`

_lock = threading.Lock()
_names = itertools.count(1)
_documents_dir: Path | None = None
_cache_dir: Path | None = None
_resume_at: float = 0    # `time.monotonic()`, до якого процес не запускається (PK-C-1)


@dataclass(frozen=True, slots=True)
class Figure:
    """Рисунок у кеші: файл, розмір у пікселях, джерело й сторінка, ключ (blake3 вмісту) і байти.

    Байти читаються в `find`: файл кешу не тримається відкритим, поки збирається колода, а
    `forget()` між пошуком і малюванням не ламає завантаження (DT-C-1).
    """

    path: Path
    width_px: int
    height_px: int
    source: SourceRef
    page: int
    key: str
    data: bytes


def configure(documents_dir: Path | None, cache_dir: Path | None = None) -> None:
    """Каталог оригіналів і кешу. `configure(None)` — рисунків немає (скидання в тестах і при зупинці)."""
    global _documents_dir, _cache_dir, _resume_at
    with _lock:
        _documents_dir = documents_dir
        _cache_dir = cache_dir if documents_dir is not None else None
        _resume_at = 0


def available() -> bool:
    """Рисунки налаштовано й увімкнено: готовий кеш читається (`find`) і без pdfium, і під час
    паузи після збою — пауза стримує лише нові дочірні процеси (`prepare`, PK-C-5)."""
    return _documents_dir is not None and _cache_dir is not None and theme.FIGURES_ENABLED


def _can_extract() -> bool:
    """Чи можна наповнювати кеш: pdfium є, і пауза після збою (`FIGURE_BACKOFF_S`) минула."""
    try:
        return time.monotonic() >= _resume_at and importlib.util.find_spec("pypdfium2") is not None
    except Exception:  # зламане оточення означає лише «без нових рисунків»
        return False


def forget(document_id: str) -> None:
    """Видалити кеш рисунків документа (документ видалено)."""
    cache = _cache_dir
    if cache is None or not document_id or Path(document_id).name != document_id:
        return
    shutil.rmtree(cache / "figures" / document_id, ignore_errors=True)


def prepare(refs_by_section: Sequence[Sequence[SourceRef]]) -> None:
    """Дістати в кеш рисунки сторінок, на які посилаються розділи колоди.

    Один дочірній процес на колоду — для сторінок, яких у кеші ще немає. Сторінка чи
    документ, на яких процес раз упав (лишився маркер), пробуються ще раз окремим процесом;
    після другого збою вони записуються як «без рисунка» й більше не пробуються (R3-3).
    Повтор — не більше одного на завантаження: кожен може висіти весь тайм-аут під `_lock`,
    тож решта чекає наступних завантажень (PK-C-1).
    """
    if not available() or not _can_extract():
        return
    with _lock:
        fresh: dict[tuple[str, str], dict[str, Any]] = {}
        retry: dict[tuple[str, ...], dict[str, Any]] = {}
        for refs in refs_by_section:
            for ref in refs:
                _collect(ref, fresh, retry)
        if fresh:
            _run(list(fresh.values()))
        for doc in list(retry.values())[:1]:
            _run([doc])


def find(refs: Sequence[SourceRef], *, used: set[str]) -> Figure | None:
    """Перший рисунок із кешу для цих джерел, якого ще немає в колоді (`used` — ключі)."""
    if not available():
        return None
    for ref in refs:
        folder = _folder(ref)
        if folder is None:
            continue
        for page in ref.pages:
            for image in _cached(folder, page):
                path = folder / str(image.get("file", ""))
                key = str(image.get("key", ""))
                if not key or key in used:
                    continue
                try:
                    data = path.read_bytes()
                except OSError:  # кеш щойно видалено (`forget`) чи файлу немає: без цього рисунка
                    continue
                return Figure(path, int(image["w"]), int(image["h"]), ref, page, key, data)
    return None


# ------------------------------------------------------------------ кеш
def _folder(ref: SourceRef) -> Path | None:
    cache = _cache_dir
    if cache is None or not ref.document_id or not ref.content_sha or not ref.pages:
        return None
    if Path(ref.document_id).name != ref.document_id:
        return None
    return cache / "figures" / ref.document_id / ref.content_sha[:_SHA_CHARS]


def _cached(folder: Path, page: int) -> list[dict[str, Any]]:
    try:
        data = json.loads((folder / f"p{page}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    images = data.get("images") if isinstance(data, dict) else None
    return [i for i in images if isinstance(i, dict)] if isinstance(images, list) else []


def _attempts(marker: Path) -> int:
    """Скільки разів процес упав тут (сторінка чи відкриття документа): номер спроби з маркера,
    0 — маркера немає."""
    try:
        text = marker.read_text(encoding="utf-8").strip()
    except OSError:
        return 0
    return int(text) if text.isdigit() else 1


def _give_up(folder: Path, page: int) -> None:
    """Друга спроба теж упала: сторінка — «без рисунка», більше не пробуємо."""
    tmp = folder / f"p{page}.json-{os.getpid()}-{next(_names)}.tmp"
    try:
        tmp.write_text(json.dumps({"images": [], "failed": True}), encoding="utf-8")
        os.replace(tmp, folder / f"p{page}.json")
        (folder / f"p{page}.inprogress").unlink(missing_ok=True)
    except OSError as exc:
        log.info("Рисунки: не вдалося позначити сторінку %s у %s: %s", page, folder, exc)
        tmp.unlink(missing_ok=True)


def _collect(ref: SourceRef, fresh: dict[tuple[str, str], dict[str, Any]],
             retry: dict[tuple[str, ...], dict[str, Any]]) -> None:
    folder = _folder(ref)
    if folder is None:
        return
    todo = [page for page in ref.pages if not (folder / f"p{page}.json").exists()]
    if not todo:
        return
    pdf = _pdf(ref)
    if pdf is None:
        return
    sha16 = folder.name
    opening = _attempts(folder / _OPENING)
    if opening >= 2:
        # Документ двічі валив процес ще на відкритті: усі його сторінки — «без рисунка».
        for page in todo:
            _give_up(folder, page)
        (folder / _OPENING).unlink(missing_ok=True)
        return
    if opening == 1:
        retry.setdefault((ref.document_id, sha16),
                         _doc(pdf, ref.document_id, sha16, todo, attempt=1, open_attempt=2))
        return
    for page in todo:
        attempts = _attempts(folder / f"p{page}.inprogress")
        if attempts >= 2:
            _give_up(folder, page)
        elif attempts == 1:
            retry.setdefault((ref.document_id, sha16, str(page)),
                             _doc(pdf, ref.document_id, sha16, [page], attempt=2))
        else:
            doc = fresh.setdefault((ref.document_id, sha16), _doc(pdf, ref.document_id, sha16, [], attempt=1))
            if page not in doc["pages"]:
                doc["pages"].append(page)


def _doc(pdf: Path, document_id: str, sha16: str, pages: list[int], *, attempt: int,
         open_attempt: int = 1) -> dict[str, Any]:
    return {"pdf": str(pdf), "document_id": document_id, "sha16": sha16, "pages": pages, "attempt": attempt,
            "open_attempt": open_attempt}


def _pdf(ref: SourceRef) -> Path | None:
    """PDF документа: сам оригінал або його PDF-копія для переглядача (Word, PowerPoint, DjVu)."""
    documents = _documents_dir
    if documents is None or not ref.stored_path:
        return None
    stored = Path(ref.stored_path)
    original = stored if stored.is_absolute() else (documents / stored).resolve()
    if original.suffix.lower() == ".pdf":
        return original if original.is_file() else None
    try:
        from app.ingestion.convert import view_file

        found = view_file(documents, original)
    except Exception:  # копії немає чи її не прочитати: без рисунка
        return None
    return found[0] if found is not None and found[1] == "pdf" else None


# ------------------------------------------------------------ дочірній процес
def _command() -> list[str]:
    return [sys.executable, "-X", "utf8", "-m", "app.export.figure_extract"]


def _traces(cache: Path, docs: list[dict[str, Any]]) -> dict[Path, str | None]:
    """Файли, які дочірній процес пише по ходу роботи: маркери документа й сторінок і кеш сторінок."""
    out: dict[Path, str | None] = {}
    for doc in docs:
        folder = cache / "figures" / doc["document_id"] / doc["sha16"]
        names = [_OPENING, *(f"p{p}.{suffix}" for p in doc["pages"] for suffix in ("inprogress", "json"))]
        for name in names:
            try:
                out[folder / name] = (folder / name).read_text(encoding="utf-8")
            except OSError:
                out[folder / name] = None
    return out


def _run(docs: list[dict[str, Any]]) -> None:
    """Дочірній процес з оточенням, PYTHONPATH і cwd, як у воркера (`ProcessSupervisor._spawn`).

    Збій, після якого жоден файл завдання не змінився, стався ще до першого документа (імпорт,
    DLL, сам інтерпретатор): процес не запускається `FIGURE_BACKOFF_S` секунд.
    """
    cache = _cache_dir
    if cache is None:
        return
    before = _traces(cache, docs)
    if not _spawn(cache, docs) and _traces(cache, docs) == before:
        _back_off()


def _back_off() -> None:
    global _resume_at
    _resume_at = time.monotonic() + theme.FIGURE_BACKOFF_S
    log.info("Рисунки: процес не дійшов до жодного документа; наступна спроба — за %s с",
             theme.FIGURE_BACKOFF_S)


def _spawn(cache: Path, docs: list[dict[str, Any]]) -> bool:
    """Запустити дочірній процес; True — він завершився з кодом 0."""
    package_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(package_root), *(p for p in (env.get("PYTHONPATH"),) if p)])
    limits = {**theme.FIGURE_LIMITS, "bitmaps": theme.FIGURE_BITMAPS_PER_DECK}
    job = json.dumps({"cache_dir": str(cache), "limits": limits, "docs": docs}, ensure_ascii=False)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        done = subprocess.run(_command(), input=job.encode("utf-8"), env=env, cwd=str(package_root),
                              capture_output=True, timeout=theme.FIGURE_TIMEOUT_S, creationflags=flags,
                              check=False)
    except subprocess.TimeoutExpired as exc:
        log.info("Рисунки: процес не вклався в %s с, сторінок %d; %s", theme.FIGURE_TIMEOUT_S,
                 sum(len(d["pages"]) for d in docs), _tail(exc.stderr))
        return False
    except OSError as exc:
        log.info("Рисунки: процес не запустився: %s", exc)
        return False
    if done.returncode != 0:
        log.info("Рисунки: процес завершився з кодом %s; %s", done.returncode, _tail(done.stderr))
        return False
    return True


def _tail(stderr: bytes | str | None) -> str:
    if not stderr:
        return "stderr порожній"
    text = stderr.decode("utf-8", errors="replace") if isinstance(stderr, bytes) else stderr
    return " | ".join(text.strip().splitlines()[-_STDERR_LINES:])
