"""Здоров'я, майстер першого запуску, SSE-канал, діагностика, playground.

ЗДОРОВ'Я НЕ МАЄ ПРАВА БУТИ ПОВІЛЬНИМ.
Оболонка опитує `/api/health`, щоб зрозуміти, чи піднявся sidecar, і робить це
щосекунди. Тому перевірка LM Studio кешується на дві секунди, а перевірка
цілісності БД не робиться взагалі (`PRAGMA integrity_check` на 2-гігабайтній
базі — це хвилини); цілісність живе в діагностичному пакеті, який запускають
свідомо.

МАЙСТЕР ПЕРШОГО ЗАПУСКУ — ЦЕ ФАКТИ І ДВІ КНОПКИ.
Факти: чи є LM Studio, скільки VRAM, які файли вже лежать на диску, чи оброблено
хоч один документ. Кнопки — для першого запуску з інтернетом:

* `POST /api/setup/model-files/download` — файли пошуку й розбору документів
  (~2.8 ГБ). Качає ОКРЕМИЙ процес без мережевого гарда; сам API в мережу не
  ходить ніколи (`app/api/model_files.py`).
* `POST /api/setup/models/download` — мовна модель: завантаження проксіюється в
  LM Studio, прогрес іде в SSE-канал, а після завершення модель піднімається в
  пам'ять. Викладач ніколи не відкриває вкладку Discover і не вибирає
  квантизацію.

Після цього інтернет можна вимкнути: усе потрібне вже на цьому комп'ютері.

ДІАГНОСТИЧНИЙ ПАКЕТ НІКОЛИ НЕ МІСТИТЬ ВМІСТУ ДОКУМЕНТІВ.
Назви — лише за явним увімкненням, вимкненим за замовчуванням. Це військова
академія: перелік завантажених матеріалів сам по собі є інформацією.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import platform
import shutil
import subprocess
import sys
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response, StreamingResponse

from app.api.events import MODEL_DOWNLOAD, parse_last_event_id
from app.api.routes_assistants import services_of
from app.api.schemas import DownloadIn, LoadModelIn
from app.api.state import Problem, Services
from app.db.repositories import TelemetryRepo

__all__ = ["APP_VERSION", "router"]

log = logging.getLogger("asistent.api.system")

APP_VERSION = "0.1.0"

router = APIRouter(tags=["system"])

# Власники фонових задач завантаження моделей. `asyncio` тримає на задачу лише
# слабке посилання, тож без цієї множини збирач сміття може прибрати її посеред
# роботи — і завантаження обірветься тихо, без винятку й без запису в лог.
_DOWNLOAD_TASKS: set[asyncio.Task[None]] = set()


# ---------------------------------------------------------------- здоров'я
@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    services = services_of(request)
    db_ok, db_detail, schema = _database_state(services)
    llm = await services.llm_health()
    supervisor = services.supervisor.status() if services.supervisor else {"mode": "off"}
    jobs = services.queue.active()
    models = None if services.settings.stub else await asyncio.to_thread(_model_files, services)
    return {
        "ok": db_ok,
        "version": APP_VERSION,
        "stub": services.settings.stub,
        "uptimeSeconds": services.uptime_seconds,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "database": {"ok": db_ok, "detail": db_detail, "schemaVersion": schema,
                     "path": str(services.paths.db_path)},
        "lmstudio": llm,
        "worker": supervisor,
        "jobs": {"active": len(jobs),
                 "queued": sum(1 for j in jobs if j["state"] == "QUEUED")},
        "problems": _problems(services, models),
        "eventSubscribers": services.events.subscriber_count,
    }


def _database_state(services: Services) -> tuple[bool, str, int]:
    try:
        with services.db.connection() as con:
            row = con.execute("SELECT max(version) FROM schema_version").fetchone()
        return True, "", int(row[0] or 0)
    except Exception as exc:
        return False, str(exc), 0


def _lms_binary() -> str | None:
    """CLI `lms`: з PATH або з теки, куди його кладе сам LM Studio.

    PATH застосунку на macOS не містить `~/.lmstudio/bin`: програма, запущена з
    Finder чи Dock, отримує від launchd лише `/usr/bin:/bin:/usr/sbin:/sbin`, а
    LM Studio дописує свою теку в `~/.zshrc`, якого вона не читає. Без цього
    запасного шляху майстер на Mac казав би «LM Studio не встановлено» там, де
    сервер лише вимкнено, а «Запустити сервер» не працювала б зовсім. Туди ж
    LM Studio кладе `lms.exe` і на Windows — це рятує, коли PATH не оновився.
    """
    found = shutil.which("lms")
    if found:
        return found
    candidate = Path.home() / ".lmstudio" / "bin" / ("lms.exe" if sys.platform == "win32" else "lms")
    return str(candidate) if candidate.is_file() else None


# ------------------------------------------------------ майстер запуску
@router.get("/setup/status")
async def setup_status(request: Request) -> dict[str, Any]:
    """Усе, що потрібно майстру, одним викликом."""
    services = services_of(request)
    hardware, plan = await asyncio.to_thread(_hardware_and_plan)
    llm = await services.llm_health()
    models = await asyncio.to_thread(_model_files, services)
    return {
        "hardware": hardware,
        "recommendation": plan,
        "lmstudio": {
            **llm,
            "cliAvailable": _lms_binary() is not None,
            "configuredUrl": services.settings.lmstudio_url,
        },
        "models": models,
        "documents": await asyncio.to_thread(_document_counts, services),
        "stub": services.settings.stub,
        "dataDir": str(services.paths.data_dir),
        # `chatReady`, а не `ok`: сервер може відповідати, маючи порожню пам'ять,
        # і тоді кожен запит генерації падає з «No models loaded», тоді як
        # майстер першого запуску показує зелений стан і «готово».
        # Розбір документів теж обов'язковий: без нього не додати жодного
        # матеріалу, а дізнатися про це вже без інтернету — найгірший момент.
        "ready": bool(
            services.settings.stub
            or (llm.get("chatReady") and models["embeddings"]["present"]
                and models["docling"]["present"])
        ),
        "problems": _problems(services, None if services.settings.stub else models),
    }


_GROUP_LABELS = {
    "embeddings": "пошуку за змістом",
    "docling": "розбору документів",
    "rerank": "ранжування знайденого",
}


def _problems(services: Services, models: dict[str, Any] | None) -> list[dict[str, str]]:
    """Проблеми процесу плюс «бракує файлів моделей», перевірене на диску.

    Без цього відсутній розбір документів не видно аж до першого PDF, що впав, —
    а тоді інтернет уже вимкнено. Реранкер сам по собі проблемою не вважаємо:
    типово кандидатів оцінює мовна модель, а він лише запасний шлях.
    """
    problems = [p.as_dict() for p in services.problems]
    if models is None:
        return problems
    missing = [key for key in _GROUP_LABELS if not models[key]["present"]]
    if not {"embeddings", "docling"} & set(missing):
        return problems
    # Та сама причина, сказана двічі, — шум: «ембедер недоступний» тут лише
    # наслідок відсутніх файлів.
    covered = {"EMBEDDER_MISSING"} if "embeddings" in missing else set()
    if "rerank" in missing:
        covered.add("RERANKER_MISSING")
    problems = [p for p in problems if p["code"] not in covered]
    problems.append(Problem(
        "MODEL_FILES_MISSING",
        "Бракує файлів моделей для " + ", ".join(_GROUP_LABELS[k] for k in missing) + ".",
        "Налаштування → «Майстер налаштування» → «Завантажити з інтернету» (мережа "
        "потрібна лише цього разу) або скопіюйте теку models з носія.",
    ).as_dict())
    return problems


def _hardware_and_plan() -> tuple[dict[str, Any], dict[str, Any]]:
    """Проба заліза й вибір моделі. Ніколи не кидає: екзотична машина не має
    права завалити майстер першого запуску."""
    try:
        from app.backends.hardware_probe import probe_hardware
        from app.backends.model_registry import plan_generation

        hw = probe_hardware()
        gpu = hw.best_gpu
        hardware = {
            "platform": hw.platform,
            "machine": hw.machine,
            "cpuCount": hw.cpu_count,
            "ramBytes": hw.ram_bytes,
            "vramBytes": hw.vram_bytes,
            "isAppleSilicon": hw.is_apple_silicon,
            "unifiedMemory": hw.unified_memory,
            "gpu": {"name": gpu.name, "totalBytes": gpu.total_bytes} if gpu else None,
            "describe": hw.describe(),
        }
        try:
            plan = plan_generation(hw)
            recommendation: dict[str, Any] = {
                "modelKey": plan.spec.key,
                "title": plan.spec.title,
                "quant": plan.spec.quant,
                "contextLength": plan.n_ctx,
                "gpuOffload": plan.gpu_offload,
                "fileBytes": plan.spec.file_bytes,
                "archVerified": getattr(plan.spec, "arch_verified", True),
            }
        except Exception as exc:
            recommendation = {"error": str(exc)}
        return hardware, recommendation
    except Exception as exc:
        return {"error": str(exc)}, {"error": str(exc)}


def _model_files(services: Services) -> dict[str, Any]:
    """Чи лежать ваги на диску. Перевіряємо файл, а не завантажуємо модель:
    майстер мусить відповідати миттєво."""
    from app.api.model_files import component_status
    from app.embeddings import registry as embed_registry
    from app.embeddings.provider import default_model_dir as embed_dir
    from app.rerank import reranker as rerank_module

    groups = component_status(services.paths.models_dir)
    embed_model = embed_registry.get(services.settings.embedding_model)
    embed_path = embed_dir(embed_model, services.paths.models_dir)
    rerank_model = rerank_module.get(services.settings.rerank_model)
    rerank_path = rerank_module.default_model_dir(rerank_model, services.paths.models_dir)
    return {
        "embeddings": {
            "id": embed_model.id,
            "dim": embed_model.dim,
            "dir": str(embed_path),
            # Рантайм вимагає І токенайзер, І ваги: onnx_backend кидає
            # ModelFilesMissing на відсутньому .onnx. Перевірка лише
            # tokenizer.json давала «present: true» і «ready: true», а перша
            # ж індексація падала — у закритому контурі це найдорожчий клас
            # помилки, бо дозавантажити ваги нема звідки.
            "present": _model_files_present(embed_path, embed_model.onnx_file),
        },
        "rerank": {
            "id": rerank_model.id,
            "dir": str(rerank_path),
            "present": _model_files_present(rerank_path, rerank_model.onnx_file),
        },
        # Розбір документів — це п'ять моделей і OCR. Наявність ТЕКИ нічого не
        # гарантувала: без ваг RapidOCR Docling падає на створенні конвеєра, і
        # не розбирається жоден PDF. Тому — пофайлово, за тим самим каталогом,
        # з якого їх завантажує кнопка.
        "docling": {
            "dir": str(services.paths.models_dir / "docling"),
            "present": groups["docling"]["present"],
        },
        # Куди копіювати теку models з носія, якщо інтернету немає.
        "dir": str(services.paths.models_dir),
        "missingBytes": sum(g["missingBytes"] for g in groups.values()),
        "download": services.model_files_download().status(),
    }


def _document_counts(services: Services) -> dict[str, int]:
    """Скільки документів оброблено — для пункту «пробний документ» у майстрі."""
    counts = {"ready": 0, "failed": 0, "processing": 0}
    try:
        with services.db.connection() as con:
            rows = con.execute("SELECT status, count(*) FROM documents GROUP BY status").fetchall()
    except Exception:
        log.debug("Не вдалося порахувати документи", exc_info=True)
        return counts
    for status, count in rows:
        key = {"READY": "ready", "FAILED": "failed", "CANCELLED": None}.get(status, "processing")
        if key is not None:
            counts[key] += int(count)
    return counts


# ------------------------------------------------ файли моделей з інтернету
@router.get("/setup/model-files")
async def model_files_status(request: Request) -> dict[str, Any]:
    """Легкий статус для опитування щосекунди під час завантаження."""
    services = services_of(request)
    return await asyncio.to_thread(_model_files, services)


@router.post("/setup/model-files/download")
async def start_model_files_download(request: Request) -> dict[str, Any]:
    """Завантажити з інтернету файли пошуку й розбору документів.

    Дія викладача, а не фонова поведінка: застосунок сам у мережу не йде.
    Повторний виклик під час роботи повертає поточний стан.
    """
    services = services_of(request)
    status = services.model_files_download().start()
    if status["state"] == "failed":
        raise HTTPException(status_code=500, detail=status["message"])
    return status


@router.delete("/setup/model-files/download")
async def cancel_model_files_download(request: Request) -> dict[str, Any]:
    services = services_of(request)
    return services.model_files_download().cancel()


@router.post("/setup/lmstudio/start")
async def start_lmstudio(request: Request) -> dict[str, Any]:
    """`lms server start`.

    Свідомо НЕ редагуємо конфіг LM Studio й не чіпаємо гардрейли: реєстр
    ризиків прямо забороняє змінювати чужі налаштування за користувача.
    Робимо рівно те, що зробив би він сам у терміналі.
    """
    services = services_of(request)
    binary = _lms_binary()
    if binary is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "CLI `lms` не знайдено (ні в PATH, ні в ~/.lmstudio/bin). Запустіть "
                "LM Studio вручну й увімкніть локальний сервер: Developer → Start Server."
            ),
        )
    try:
        proc = await asyncio.to_thread(
            subprocess.run, [binary, "server", "start"],
            capture_output=True, text=True, timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=504, detail="`lms server start` не відповів за 60 с.") from exc
    services.reset_backend()
    health_payload = await services.llm_health()
    return {
        "ok": proc.returncode == 0 and bool(health_payload.get("ok")),
        "returncode": proc.returncode,
        "stdout": (proc.stdout or "").strip()[-2000:],
        "stderr": (proc.stderr or "").strip()[-2000:],
        "lmstudio": health_payload,
    }


@router.post("/setup/models/download")
async def download_model(request: Request, payload: DownloadIn) -> dict[str, Any]:
    """Проксі до `POST /api/v1/models/download` + прогрес у SSE-канал.

    Після завантаження модель одразу піднімається в пам'ять: інакше майстер
    показав би «Сервер працює, модель не завантажено» саме тоді, коли викладач
    щойно чекав п'ять хвилин на завантаження.
    """
    services = services_of(request)
    backend = await services.backend()
    downloader = getattr(backend, "download_model", None)
    if backend is None or downloader is None:
        raise HTTPException(
            status_code=503,
            detail="LM Studio недоступний — завантажити модель нічим.",
        )
    model_ref, quantization, repo = _resolve_download(payload.model, payload.quantization)
    before = await _chat_model_keys(backend)
    try:
        job = await downloader(model_ref, quantization=quantization)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LM Studio відхилив запит: {exc}") from exc

    download_id = job.job_id or f"ready-{uuid.uuid4().hex[:8]}"
    # Посилання тримаємо НАВМИСНО: `asyncio` зберігає лише слабке посилання на
    # задачу, тож без власника збирач сміття може прибрати її посеред
    # завантаження моделі — і воно тихо обірветься без жодної помилки.
    task = asyncio.create_task(
        _watch_download(services, backend, job, download_id, model_ref, repo, before)
    )
    _DOWNLOAD_TASKS.add(task)
    task.add_done_callback(_DOWNLOAD_TASKS.discard)
    return {"downloadId": download_id, "model": model_ref, "state": job.status}


def _resolve_download(model: str, quantization: str | None = None) -> tuple[str, str | None, str]:
    """Ключ реєстру → (посилання для LM Studio, квантизація, репозиторій для пошуку ключа).

    LM Studio приймає ідентифікатор свого каталогу АБО повне посилання на
    HuggingFace; наше внутрішнє гасло («mamaylm-12b-q4km») він не знає. Готовий
    ідентифікатор чи посилання пропускаються як є.
    """
    from app.backends import model_registry

    if "/" not in model:
        try:
            spec = model_registry.get(model)
        except KeyError:
            return model, quantization, model
        url, quant = model_registry.download_source(spec)
        return url, quantization or quant, url.removeprefix(model_registry.HF_MODEL_URL + "/")
    repo = model.removeprefix(model_registry.HF_MODEL_URL + "/")
    return model, quantization, repo


async def _chat_model_keys(backend: Any) -> set[str]:
    try:
        models = await backend.list_models()
    except Exception:
        return set()
    return {m.key for m in models if m.kind in ("llm", "vlm", "unknown") and m.key}


async def _pick_downloaded_key(backend: Any, repo: str, before: set[str]) -> str | None:
    """Під яким ключем LM Studio показує щойно завантажену модель.

    Ключ LM Studio не збігається з репозиторієм («gemma-4-e4b-it-qat» проти
    «lmstudio-community/gemma-4-E4B-it-QAT-GGUF»), тому: нова в списку модель →
    нормалізований збіг із репозиторієм → єдина наявна. Інакше — вибір за
    викладачем, не за нами.
    """
    from app.backends.base import BackendHealth

    try:
        models = await backend.list_models()
    except Exception:
        return None
    chat = [m for m in models if m.kind in ("llm", "vlm", "unknown") and m.key]
    new = [m for m in chat if m.key not in before]
    if len(new) == 1:
        return new[0].key
    found = BackendHealth(ok=True, models=tuple(new or chat)).find(repo)
    if found is not None:
        return found.key
    return chat[0].key if len(chat) == 1 else None


async def _watch_download(
    services: Services,
    backend: Any,
    job: Any,
    download_id: str,
    model: str,
    repo: str,
    before: set[str],
) -> None:
    """Опитувати статус, озвучувати його в канал подій і підняти модель.

    Прогрес завантаження 7-гігабайтної моделі без індикатора виглядає як
    зависання — а це перше, що бачить викладач при першому запуску.
    """

    def emit(**data: Any) -> None:
        services.emit(MODEL_DOWNLOAD, {"downloadId": download_id, "model": model, **data})

    try:
        emit(**job.as_event())
        while not job.finished:
            if job.failed:
                emit(**job.as_event(), message="LM Studio не зміг завантажити модель. "
                     "Перевірте з'єднання з інтернетом і місце на диску.")
                return
            await asyncio.sleep(1.0)
            job = await backend.download_status(job.job_id)
            emit(**job.as_event())

        services.invalidate_llm_health()
        key = await _pick_downloaded_key(backend, repo, before)
        if key is None:
            emit(state="downloaded", percent=100.0,
                 message="Модель на диску. Оберіть її в списку нижче, щоб підняти в пам'ять.")
            return
        emit(state="loading", percent=100.0, loadedKey=key)
        loaded = await backend.ensure_loaded(key)
        services.invalidate_llm_health()
        if loaded:
            emit(state="loaded", percent=100.0, loadedKey=loaded)
        else:
            emit(state="load_failed", percent=100.0, loadedKey=key,
                 message="Модель завантажено, але LM Studio не зміг підняти її в пам'ять. "
                         "Закрийте інші програми, що займають відеокарту, і натисніть «Підняти».")
    except asyncio.CancelledError:  # pragma: no cover
        raise
    except Exception as exc:
        emit(state="error", message=str(exc))


@router.post("/setup/lmstudio/load")
async def load_lmstudio_model(request: Request, payload: LoadModelIn) -> dict[str, Any]:
    """Підняти в пам'ять уже завантажену модель — вибір викладача з майстра."""
    services = services_of(request)
    backend = await services.backend()
    ensure = getattr(backend, "ensure_loaded", None)
    if backend is None or ensure is None:
        raise HTTPException(status_code=503, detail="LM Studio недоступний.")
    loaded = await ensure(payload.model)
    services.invalidate_llm_health()
    if not loaded:
        raise HTTPException(
            status_code=502,
            detail="LM Studio не зміг підняти модель. Закрийте інші програми, що займають "
                   "відеокарту, або оберіть меншу модель.",
        )
    return {"ok": True, "model": loaded, "lmstudio": await services.llm_health()}


# ------------------------------------------------------------------ SSE
@router.get("/events")
async def events(
    request: Request,
    last_event_id: str | None = Query(default=None, alias="lastEventId"),
) -> StreamingResponse:
    """Єдиний мультиплексований канал подій.

    `Last-Event-ID` браузер надсилає заголовком автоматично при
    перепідключенні; параметр запиту потрібен для `EventSource`-полифілів і
    для ручної діагностики через curl.
    """
    services = services_of(request)
    resume = parse_last_event_id(request.headers.get("last-event-id") or last_event_id)
    stream = services.events.stream(
        last_event_id=resume, keepalive_s=services.settings.event_keepalive_s
    )
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.get("/events/history")
def events_history(request: Request, limit: int = 100) -> list[dict[str, Any]]:
    """Кільцевий буфер як звичайний JSON — для діагностики й тестів."""
    services = services_of(request)
    return [
        {"id": e.id, "type": e.type, "data": e.data}
        for e in services.events.history(limit=limit)
    ]


# --------------------------------------------------------------- діагностика
@router.get("/diagnostics/bundle")
def diagnostics_bundle(
    request: Request,
    include_titles: bool = Query(default=False, alias="includeTitles"),
    integrity: bool = Query(default=False),
) -> Response:
    """ZIP для підтримки. Вмісту документів у ньому немає ніколи."""
    services = services_of(request)
    # ОБИДВІ умови, а не «або». Через пріоритет операторів попередній вираз
    # `a and b or a` згортався до просто `a`: налаштування
    # `diagnostics_include_titles`, задокументоване як «вимкнено за
    # замовчуванням: військова академія, самі назви матеріалів є інформацією»,
    # не мало жодного впливу, і `?includeTitles=true` вивантажувало назви
    # документів у пакет підтримки в обхід політики.
    allow_titles = bool(include_titles and services.settings.diagnostics_include_titles)
    buffer = io.BytesIO()
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")

    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("readme.txt", _README)
        zf.writestr("settings.json", _dump(services.settings.describe()))
        zf.writestr("environment.json", _dump(_environment(services)))
        zf.writestr("jobs.json", _dump(services.queue.recent(limit=200)))
        zf.writestr("documents.json", _dump(_documents_summary(services, allow_titles)))
        zf.writestr("telemetry.json", _dump(_telemetry_summary(services)))
        zf.writestr("events.json", _dump(
            [{"id": e.id, "type": e.type, "data": e.data} for e in services.events.history(200)]
        ))
        if integrity:
            # Свідомо за окремим прапорцем: на 2-гігабайтній базі це хвилини.
            zf.writestr("integrity.txt", services.db.integrity_check())
        for log_file in sorted(services.paths.logs_dir.glob("*.log"))[-3:]:
            try:
                zf.writestr(f"logs/{log_file.name}", _tail(log_file))
            except OSError as exc:  # pragma: no cover
                zf.writestr(f"logs/{log_file.name}.error", str(exc))

    data = buffer.getvalue()
    return Response(
        content=data,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="asistent-diagnostics-{stamp}.zip"',
            "Content-Length": str(len(data)),
        },
    )


_README = (
    "Діагностичний пакет застосунку «Асистент».\n\n"
    "Що тут Є: налаштування, стан черги завдань, лічильники документів,\n"
    "локальна телеметрія, останні події SSE, хвости журналів.\n\n"
    "Чого тут НЕМАЄ і не буде НІКОЛИ: вмісту навчальних матеріалів, тексту\n"
    "чанків, векторів. Назви документів включаються лише за явним\n"
    "увімкненням і за замовчуванням вимкнені.\n"
)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _environment(services: Services) -> dict[str, Any]:
    return {
        "version": APP_VERSION,
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "dataDir": str(services.paths.data_dir),
        "uptimeSeconds": services.uptime_seconds,
        "problems": [p.as_dict() for p in services.problems],
        "worker": services.supervisor.status() if services.supervisor else None,
    }


def _documents_summary(services: Services, include_titles: bool) -> list[dict[str, Any]]:
    with services.db.connection() as con:
        rows = con.execute(
            "SELECT id, collection_id, status, error_code, page_count, quality_grade,"
            " ingest_mode, language, doc_type, title FROM documents ORDER BY created_at"
        ).fetchall()
        counts = {
            r["document_id"]: r["c"]
            for r in con.execute(
                "SELECT document_id, count(*) AS c FROM chunks GROUP BY document_id"
            )
        }
    out: list[dict[str, Any]] = []
    for row in rows:
        # `dict(row)`, А НЕ `for k in row`. `sqlite3.Row` при ітерації віддає
        # ЗНАЧЕННЯ, а не ключі, тож `row[k]` шукав би колонку за її ж вмістом і
        # падав з `IndexError: No item with that key`. У вихідному коді стояло
        # `row.keys()`; `.keys()` прибрало автовиправлення ruff SIM118 (коміт
        # d040fca) — для словника воно слушне, для Row хибне. Форма через
        # `.items()` цього не переживе повторно: SIM118 до неї не застосовна.
        item = {k: v for k, v in dict(row).items() if k != "title"}
        item["chunks"] = counts.get(row["id"], 0)
        if include_titles:
            item["title"] = row["title"]
        out.append(item)
    return out


def _telemetry_summary(services: Services) -> dict[str, Any]:
    with services.db.connection() as con:
        summary = TelemetryRepo(con).summary()
        events_rows = [
            dict(r)
            for r in con.execute(
                "SELECT name, count(*) AS n, avg(duration_ms) AS avg_ms,"
                " sum(CASE WHEN ok=0 THEN 1 ELSE 0 END) AS failures"
                " FROM events GROUP BY name ORDER BY n DESC LIMIT 50"
            )
        ]
        feedback_rows = [
            dict(r)
            for r in con.execute(
                "SELECT verdict, count(*) AS n FROM feedback GROUP BY verdict"
            )
        ]
    return {"summary": summary, "events": events_rows, "feedback": feedback_rows}


def _tail(path: Any, limit: int = 200_000) -> str:
    size = path.stat().st_size
    with path.open("rb") as fh:
        if size > limit:
            fh.seek(size - limit)
        return fh.read().decode("utf-8", errors="replace")


# ------------------------------------------------------------- playground
@router.get("/dev/retrieval-playground")
def retrieval_playground(
    request: Request,
    collection_id: str = Query(alias="collectionId"),
    q: str = Query(min_length=1),
    top_k: int = Query(default=10, alias="topK", ge=1, le=100),
    rerank: bool = Query(default=True),
) -> dict[str, Any]:
    """Топ-k ДО і ПІСЛЯ реранкінгу на одному екрані.

    Це інструмент калібрування параметра №1 плану (`final_top_k` /
    `max_per_document` / `relative_score_floor`): суперечність між top-2 UNLP
    і диверсифікацією джерел розсуджується вимірюванням на власному корпусі,
    а не здогадом, і мірятиме її саме цей екран.
    """
    services = services_of(request)
    retriever = services.retriever
    if retriever is None:
        raise HTTPException(status_code=503, detail="Модель ембедингів недоступна.")

    from app.domain import AssistantConfig

    config = AssistantConfig(final_top_k=top_k, rerank_top_k=max(top_k, 20))
    saved = retriever.reranker
    if not rerank:
        retriever.reranker = None
    try:
        chunks, debug = retriever.retrieve(q, config, collection_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    finally:
        retriever.reranker = saved

    fused = [row for row in debug.candidates if row.get("kind") == "candidate"]
    return {
        "query": q,
        "collectionId": collection_id,
        "reranked": rerank and saved is not None,
        "before": [
            {
                "chunkUid": row.get("chunk_uid"),
                "documentTitle": row.get("document_title"),
                "pages": row.get("pages"),
                "rrf": row.get("rrf_score"),
                "dense": row.get("dense_score"),
                "sparse": row.get("sparse_score"),
                "ngram": row.get("ngram_score"),
                "rerank": row.get("rerank"),
                "selected": row.get("selected"),
            }
            for row in fused[: top_k * 4]
        ],
        "after": [
            {
                "ordinal": i,
                "chunkUid": rc.chunk.chunk_uid,
                "documentTitle": rc.document_title,
                "pages": rc.chunk.citation_label(),
                "level": rc.chunk.level.value,
                "score": rc.score,
                "rerank": rc.rerank_score,
                "fused": rc.fused_score,
                "text": rc.chunk.display_text[:400],
            }
            for i, rc in enumerate(chunks, start=1)
        ],
        "debug": {
            "denseCount": debug.dense_count,
            "sparseCount": debug.sparse_count,
            "ngramCount": debug.ngram_count,
            "fusedCount": debug.fused_count,
            "rerankedCount": debug.reranked_count,
            "finalCount": debug.final_count,
            "distinctDocuments": debug.distinct_documents,
            "abstained": debug.abstained,
            "confidence": debug.abstain_confidence,
            "latencyMs": debug.latency_ms,
        },
    }

def _model_files_present(model_dir: Path, onnx_file: str) -> bool:
    """Модель придатна лише коли на місці І токенайзер, І ваги."""
    if not (model_dir / "tokenizer.json").is_file():
        return False
    weights = model_dir / onnx_file
    # Великі експорти кладуть вагу поруч як `<name>.onnx_data`; сам .onnx тоді
    # маленький, але без сусіда сесія не піднімається.
    return weights.is_file()
