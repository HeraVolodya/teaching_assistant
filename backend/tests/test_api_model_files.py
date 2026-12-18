"""Перший запуск з інтернетом: файли моделей і мовна модель — кнопками майстра.

Сценарій викладача: інтернет є → застосунок сам завантажує свої моделі й
мовну модель у LM Studio → пробний документ → інтернет вимкнено → робота.
Справжньої мережі тут немає: завантажувач підмінено дочірнім процесом, що
друкує ті самі JSON-події, а LM Studio — заглушкою з тим самим контрактом.
"""

from __future__ import annotations

import asyncio
import sys
import textwrap
from pathlib import Path
from typing import Any

from app.api.model_files import CANCELLED, DONE, FAILED, ModelFilesDownload, component_status
from app.api.state import Problem
from app.backends.base import BackendHealth, ModelInfo
from app.backends.lmstudio_client import DownloadJob
from tests.helpers_api import api_client, make_settings, wait_for_event


# ------------------------------------------------- фальшивий завантажувач
def _fake_command(script: str, *extra: str):
    """Команда, що імітує `python -m app.model_fetch --progress-json`."""

    def command(models_dir: Path) -> list[str]:
        return [sys.executable, "-c", textwrap.dedent(script), str(models_dir), *extra]

    return command


# argv: [теки моделей, тека ембедера, ім'я .onnx]
WRITES_EMBEDDER = """
    import json, sys
    from pathlib import Path
    root = Path(sys.argv[2])
    root.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"event": "plan", "files": 2, "totalBytes": 10}), flush=True)
    (root / "tokenizer.json").write_text("{}")
    print(json.dumps({"event": "progress", "doneBytes": 5, "totalBytes": 10,
                      "file": "embeddings/tokenizer.json"}), flush=True)
    (root / sys.argv[3]).write_bytes(b"onnx")
    print(json.dumps({"event": "verify"}), flush=True)
    print(json.dumps({"event": "done", "totalBytes": 10}), flush=True)
"""

FAILS = """
    import json, sys
    print(json.dumps({"event": "plan", "files": 1, "totalBytes": 10}), flush=True)
    print(json.dumps({"event": "error",
                      "message": "Не вдалося завантажити model.onnx: HTTP 503"}), flush=True)
    sys.exit(1)
"""

HANGS = """
    import json, time
    print(json.dumps({"event": "plan", "files": 1, "totalBytes": 10}), flush=True)
    time.sleep(60)
"""


def _embedder_dir(services: Any) -> tuple[Path, str]:
    from app.embeddings import registry
    from app.embeddings.provider import default_model_dir

    model = registry.get(services.settings.embedding_model)
    return default_model_dir(model, services.paths.models_dir), model.onnx_file


def _install(services: Any, script: str, *extra: str) -> ModelFilesDownload:
    services._model_files = ModelFilesDownload(
        services.paths.models_dir,
        on_success=services.search_models_arrived,
        command=_fake_command(script, *extra),
    )
    return services._model_files


# ------------------------------------------------------------------ статус
def test_status_counts_missing_files_without_network(tmp_path) -> None:
    groups = component_status(tmp_path)
    assert set(groups) == {"docling", "embeddings", "rerank"}
    assert all(not g["present"] for g in groups.values())
    # Кнопка має чесно сказати, скільки качати: ~2.8 ГБ, а не «трохи».
    total_gib = sum(g["missingBytes"] for g in groups.values()) / (1 << 30)
    assert 2.0 < total_gib < 4.0


async def test_setup_status_reports_model_files_download_and_documents(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, _app):
        body = (await client.get("/api/setup/status")).json()
        light = (await client.get("/api/setup/model-files")).json()
    assert body["models"]["docling"]["present"] is False
    assert body["models"]["missingBytes"] > 0
    assert body["models"]["download"]["state"] == "idle"
    assert body["documents"] == {"ready": 0, "failed": 0, "processing": 0}
    assert light["download"]["state"] == "idle"
    assert light["embeddings"]["present"] is False


# ---------------------------------------------------------- завантаження
async def test_download_success_is_picked_up_without_a_restart(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, app):
        services = app.state.services
        # Стан «ваг немає», як на свіжій машині.
        services._provider = False
        services.problems.append(Problem("EMBEDDER_MISSING", "Модель ембедингів недоступна", ""))
        root, onnx = _embedder_dir(services)
        download = _install(services, WRITES_EMBEDDER, str(root), onnx)

        started = (await client.post("/api/setup/model-files/download")).json()
        assert started["state"] == "running"
        final = await asyncio.to_thread(download.wait, 30)

        assert final["state"] == DONE, final
        assert final["doneBytes"] == final["totalBytes"] == 10
        status = (await client.get("/api/setup/model-files")).json()
        assert status["embeddings"]["present"] is True
        assert status["download"]["state"] == "done"
        # Підхоплено без перезапуску й ДО того, як майстер побачив «готово»:
        # «ваг немає» забуто, проблему знято.
        assert services._provider is None
        assert not any(p.code == "EMBEDDER_MISSING" for p in services.problems)


async def test_second_click_while_running_does_not_start_a_second_process(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, app):
        download = _install(app.state.services, HANGS)
        calls: list[Path] = []
        original = download._command

        def counting(models_dir: Path) -> list[str]:
            calls.append(models_dir)
            return original(models_dir)

        download._command = counting
        await client.post("/api/setup/model-files/download")
        again = (await client.post("/api/setup/model-files/download")).json()
        assert again["state"] == "running"
        assert len(calls) == 1

        cancelled = (await client.delete("/api/setup/model-files/download")).json()
        final = await asyncio.to_thread(download.wait, 15)
    assert cancelled["state"] in ("running", CANCELLED)
    assert final["state"] == CANCELLED
    assert "продовжить" in final["message"], "викладач має знати, що завантажене не пропало"


async def test_download_failure_carries_the_reason(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, app):
        download = _install(app.state.services, FAILS)
        await client.post("/api/setup/model-files/download")
        final = await asyncio.to_thread(download.wait, 30)
    assert final["state"] == FAILED
    assert "HTTP 503" in final["message"]


def test_weights_copied_while_running_are_tried_again_but_broken_ones_only_once(
    tmp_path, monkeypatch
) -> None:
    """Скопійовано з носія, поки застосунок працював, — без перезапуску. Але
    ті самі зіпсовані файли не пробуємо на кожному питанні: це секунди марно."""
    import app.embeddings.provider as provider_module
    from app.api.state import build_services

    attempts: list[int] = []

    def failing(*_args: Any, **_kwargs: Any) -> Any:
        attempts.append(1)
        raise RuntimeError("ваги не читаються")

    monkeypatch.setattr(provider_module, "create_provider", failing)
    services = build_services(make_settings(tmp_path, stub=False, warmup=False))
    try:
        assert services.provider is None
        assert services.provider is None
        assert len(attempts) == 1, "нічого не змінилося — повторно не пробувати"

        root, onnx = _embedder_dir(services)
        root.mkdir(parents=True)
        (root / "tokenizer.json").write_text("{}", encoding="utf-8")
        (root / onnx).write_bytes(b"onnx")
        assert services.provider is None
        assert len(attempts) == 2, "файли з'явилися — пробуємо знову, без перезапуску"
        assert services.provider is None
        assert len(attempts) == 2, "ті самі зіпсовані файли — вдруге не пробуємо"
    finally:
        services.close()


# ---------------------------------------------------------- мовна модель
GEMMA_KEY = "gemma-4-e4b-it-qat"
MAMAY_KEY = "mamaylm-gemma-3-12b-it-v2.0"


class FakeLmStudio:
    """LM Studio з контрактом v1: download → job, status, список моделей.

    Ключі — як їх показує справжній LM Studio: власні короткі імена, а не
    ідентифікатори репозиторіїв.
    """

    name = "lmstudio"

    def __init__(self, *, on_disk: tuple[str, ...] = (), arrives: str | None = None) -> None:
        self.models = [ModelInfo(key="text-embedding-nomic", kind="embedding")]
        self.models += [ModelInfo(key=key, kind="llm") for key in on_disk]
        self.arrives = arrives
        self.downloads: list[tuple[str, str | None]] = []
        self.loaded: list[str | None] = []
        self.polls = 0

    async def list_models(self) -> list[ModelInfo]:
        return list(self.models)

    async def health(self) -> BackendHealth:
        return BackendHealth(ok=True, api_version="v1", models=tuple(self.models))

    async def download_model(self, model: str, *, quantization: str | None = None) -> DownloadJob:
        self.downloads.append((model, quantization))
        if self.arrives is None:
            return DownloadJob(status="already_downloaded")
        return DownloadJob(status="downloading", job_id="job_1", total_bytes=100)

    async def download_status(self, job_id: str) -> DownloadJob:
        self.polls += 1
        if self.polls < 2:
            return DownloadJob(status="downloading", job_id=job_id, total_bytes=100,
                               downloaded_bytes=40)
        assert self.arrives is not None
        self.models.append(ModelInfo(key=self.arrives, kind="llm"))
        return DownloadJob(status="completed", job_id=job_id, total_bytes=100,
                           downloaded_bytes=100)

    async def ensure_loaded(self, model: str | None = None) -> str | None:
        self.loaded.append(model)
        return model


async def test_llm_download_uses_a_real_huggingface_link_and_loads_the_new_model(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, app):
        fake = FakeLmStudio(on_disk=(MAMAY_KEY,), arrives=GEMMA_KEY)
        app.state.services._backend = fake

        response = await client.post("/api/setup/models/download",
                                     json={"model": "gemma-4-e4b-it-qat"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["downloadId"] == "job_1"
        progress = await wait_for_event(client, "model.download",
                                        match={"downloadId": "job_1", "percent": 40.0})
        loaded = await wait_for_event(client, "model.download",
                                      match={"downloadId": "job_1", "state": "loaded"})

    # Посилання на ІСНУЮЧИЙ репозиторій і квантизація, яку LM Studio знає.
    assert fake.downloads == [
        ("https://huggingface.co/lmstudio-community/gemma-4-E4B-it-QAT-GGUF", "Q4_0")
    ]
    assert progress["data"]["downloadedBytes"] == 40
    # Піднято саме щойно завантажену модель, а не ту, що вже лежала на диску.
    assert fake.loaded == [GEMMA_KEY]
    assert loaded["data"]["loadedKey"] == GEMMA_KEY


async def test_model_already_on_disk_is_loaded_not_reported_as_an_error(tmp_path) -> None:
    """LM Studio відповідає `already_downloaded` без job_id. Раніше це давало
    «не повернув ідентифікатор завантаження» — на машині, де все вже готово."""
    async with api_client(make_settings(tmp_path)) as (client, app):
        fake = FakeLmStudio(on_disk=(GEMMA_KEY, MAMAY_KEY))
        app.state.services._backend = fake

        response = await client.post("/api/setup/models/download",
                                     json={"model": "mamaylm-12b-q4km"})
        assert response.status_code == 200, response.text
        assert response.json()["state"] == "already_downloaded"
        await wait_for_event(client, "model.download", match={"state": "loaded"})

    assert fake.downloads == [
        ("https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v2.0-GGUF", "Q4_K_M")
    ]
    # Ключ LM Studio знайдено за репозиторієм серед КІЛЬКОХ моделей.
    assert fake.loaded == [MAMAY_KEY]


async def test_teacher_can_load_a_model_that_is_already_on_disk(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, app):
        fake = FakeLmStudio(on_disk=(GEMMA_KEY,))
        app.state.services._backend = fake
        response = await client.post("/api/setup/lmstudio/load", json={"model": GEMMA_KEY})
    assert response.status_code == 200, response.text
    assert response.json()["model"] == GEMMA_KEY
    assert fake.loaded == [GEMMA_KEY]


def test_registry_key_becomes_a_link_lmstudio_accepts() -> None:
    from app.api.routes_system import _resolve_download

    repo = "INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v2.0-GGUF"
    assert _resolve_download("mamaylm-12b-q8") == (f"https://huggingface.co/{repo}", "Q8_0", repo)
    # Готове посилання чи ідентифікатор каталогу LM Studio — як є.
    assert _resolve_download("https://huggingface.co/org/repo-GGUF", "Q4_K_M") == (
        "https://huggingface.co/org/repo-GGUF", "Q4_K_M", "org/repo-GGUF")
    assert _resolve_download("google/gemma-3-12b") == (
        "google/gemma-3-12b", None, "google/gemma-3-12b")


# ---------------------------------------------- видно до першого PDF, що впав
async def test_health_names_missing_model_files_before_the_first_pdf_fails(tmp_path) -> None:
    """Розбір документів без файлів не видно аж до першого PDF — а тоді інтернет
    уже вимкнено. Тому /health каже про це одразу, і однією проблемою, а не
    тією самою причиною двічі."""
    async with api_client(make_settings(tmp_path, stub=False, warmup=False)) as (client, app):
        services = app.state.services
        services._backend = FakeLmStudio(on_disk=(GEMMA_KEY,))
        services.problems.append(Problem("EMBEDDER_MISSING", "Модель ембедингів недоступна", ""))
        health = (await client.get("/api/health")).json()
        setup = (await client.get("/api/setup/status")).json()

    codes = [p["code"] for p in health["problems"]]
    assert codes.count("MODEL_FILES_MISSING") == 1
    assert "EMBEDDER_MISSING" not in codes
    problem = next(p for p in health["problems"] if p["code"] == "MODEL_FILES_MISSING")
    assert "розбору документів" in problem["message"]
    assert "Майстер налаштування" in problem["hint"]
    # Мовна модель готова, але без розбору документів «готово» було б неправдою.
    assert setup["lmstudio"]["chatReady"] is True
    assert setup["ready"] is False
    assert [p["code"] for p in setup["problems"]] == codes


async def test_stub_mode_does_not_complain_about_model_files(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, _app):
        health = (await client.get("/api/health")).json()
    assert not any(p["code"] == "MODEL_FILES_MISSING" for p in health["problems"])
