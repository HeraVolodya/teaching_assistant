"""HTTP-ендпоїнти: асистенти, документи, файл із Range, діагностика, setup."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile

import pytest

from tests.helpers_api import (
    SAMPLE_TEXT,
    api_client,
    create_assistant,
    make_settings,
    upload_text,
)


# ---------------------------------------------------------------- здоров'я
async def test_health_reports_stub_database_and_worker(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, _app):
        body = (await client.get("/api/health")).json()
    assert body["ok"] is True
    assert body["stub"] is True
    assert body["database"]["ok"] is True
    assert body["database"]["schemaVersion"] >= 1
    assert body["lmstudio"]["apiVersion"] == "stub"
    assert body["worker"]["mode"] == "off"


async def test_health_does_not_run_integrity_check(tmp_path) -> None:
    """`PRAGMA integrity_check` на 2-гігабайтній базі — це хвилини, а health
    опитується щосекунди. Цілісність живе в діагностичному пакеті."""
    async with api_client(make_settings(tmp_path)) as (client, _app):
        body = (await client.get("/api/health")).json()
    assert "integrity" not in json.dumps(body)


async def test_setup_status_answers_without_models(tmp_path) -> None:
    """Машина без розпакованих ваг мусить піднятися й пояснити, чого бракує,
    а не відмовитись стартувати."""
    async with api_client(make_settings(tmp_path)) as (client, _app):
        body = (await client.get("/api/setup/status")).json()
    assert "hardware" in body and "recommendation" in body
    assert body["models"]["embeddings"]["present"] is False
    assert body["stub"] is True
    assert body["ready"] is True          # у stub-режимі працює все


def _no_lms_on_path(monkeypatch, home) -> None:
    """`lms` немає в PATH, а домашній каталог — порожній тимчасовий: інакше
    тест знайшов би справжній LM Studio розробника в ~/.lmstudio/bin."""
    monkeypatch.setattr("app.api.routes_system.shutil.which", lambda _n: None)
    monkeypatch.setenv("HOME", str(home))          # Path.home() на macOS/Linux
    monkeypatch.setenv("USERPROFILE", str(home))   # Path.home() на Windows


async def test_lmstudio_start_without_cli_is_a_clear_503(tmp_path, monkeypatch) -> None:
    _no_lms_on_path(monkeypatch, tmp_path / "home")
    async with api_client(make_settings(tmp_path)) as (client, _app):
        status = (await client.get("/api/setup/status")).json()
        response = await client.post("/api/setup/lmstudio/start")
    assert status["lmstudio"]["cliAvailable"] is False
    assert response.status_code == 503
    assert "Developer" in response.json()["detail"]


async def test_lmstudio_cli_is_found_where_lm_studio_puts_it(tmp_path, monkeypatch) -> None:
    """Застосунок, запущений з Finder чи Dock, не бачить PATH із ~/.zshrc, а
    `lms` лежить у ~/.lmstudio/bin. Без запасного шляху майстер на Mac казав
    «LM Studio не встановлено», щойно сервер вимкнено, і не міг його запустити."""
    home = tmp_path / "home"
    lms = home / ".lmstudio" / "bin" / ("lms.exe" if sys.platform == "win32" else "lms")
    lms.parent.mkdir(parents=True)
    lms.write_bytes(b"")
    _no_lms_on_path(monkeypatch, home)
    calls: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "Success! Server is now running.", "")

    monkeypatch.setattr("app.api.routes_system.subprocess.run", fake_run)
    async with api_client(make_settings(tmp_path)) as (client, _app):
        status = (await client.get("/api/setup/status")).json()
        response = await client.post("/api/setup/lmstudio/start")
    assert status["lmstudio"]["cliAvailable"] is True
    assert response.status_code == 200
    assert calls == [[str(lms), "server", "start"]]


# --------------------------------------------------------------- асистенти
async def test_assistant_crud_and_default_collection(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, _app):
        created = await create_assistant(client, "Артилерія")
        assert created["name"] == "Артилерія"
        # Колекція створюється РАЗОМ з асистентом: інакше падіння між двома
        # викликами лишає асистента, у який неможливо покласти документ.
        assert len(created["collections"]) == 1
        assert created["collections"][0]["dim"] > 0

        listed = (await client.get("/api/assistants")).json()
        assert [a["id"] for a in listed] == [created["id"]]

        updated = (await client.put(
            f"/api/assistants/{created['id']}",
            json={"name": "Балістика", "config": {"confidenceRequired": "high"}},
        )).json()
        assert updated["name"] == "Балістика"
        assert updated["configVersion"] == created["configVersion"] + 1

        assert (await client.delete(f"/api/assistants/{created['id']}")).status_code == 204
        assert (await client.get(f"/api/assistants/{created['id']}")).status_code == 404


async def test_put_without_config_keeps_search_settings(tmp_path) -> None:
    """PUT без `config` не має скидати налаштування пошуку до дефолтів — це
    найдорожча несподіванка для викладача, який півдня калібрував асистента."""
    async with api_client(make_settings(tmp_path)) as (client, _app):
        created = await create_assistant(client, "А", final_top_k=9, max_per_document=3)
        assert created["config"]["final_top_k"] == 9

        updated = (await client.put(
            f"/api/assistants/{created['id']}", json={"name": "Б"}
        )).json()
    assert updated["config"]["final_top_k"] == 9
    assert updated["config"]["max_per_document"] == 3


async def test_unknown_config_fields_are_ignored(tmp_path) -> None:
    """Старіший бекенд не має ламатися об нове поле фронтенду."""
    async with api_client(make_settings(tmp_path)) as (client, _app):
        created = await create_assistant(client, "А", final_top_k=4, майбутнє_поле=42)
    assert created["config"]["final_top_k"] == 4
    assert "майбутнє_поле" not in created["config"]


async def test_prompt_preview_shows_thresholds_next_to_the_prompt(tmp_path) -> None:
    """Промптом неможливо надійно змусити 12B-модель відмовитись; порогом
    реранкера — можна. Прев'ю мусить показувати обидві половини разом."""
    async with api_client(make_settings(tmp_path)) as (client, _app):
        created = await create_assistant(
            client, "А", instructions="Ти асистент кафедри артилерії.",
            confidence_required="high",
        )
        preview = (await client.get(
            f"/api/assistants/{created['id']}/prompt-preview"
        )).json()
    assert preview["confidenceThreshold"] == pytest.approx(0.55)
    assert preview["minSupportingChunks"] == 2
    assert "кафедри артилерії" in preview["persona"]
    assert preview["rulesTokens"] > 0
    assert "ДЖЕРЕЛА" in preview["sample"]


# --------------------------------------------------------------- документи
@pytest.mark.parametrize(
    "name", ["методичка.docx", "наказ.doc", "лекція.pptx", "підручник.djvu",
             "норми.xlsx", "норми.xls", "журнал.csv", "каталог.xml"],
)
async def test_upload_accepts_office_djvu_and_tables(tmp_path, name) -> None:
    """Word / PowerPoint / DjVu читаються через PDF-копію, таблиці й XML —
    через Markdown-копію (`app.ingestion.convert`); на вході їх більше не
    відхиляють."""
    async with api_client(make_settings(tmp_path)) as (client, _app):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        response = await client.post(
            f"/api/collections/{collection_id}/documents",
            files={"files": (name, b"PK\x03\x04", "application/octet-stream")},
        )
    assert response.status_code == 201
    assert response.json()[0]["originalName"] == name


async def test_upload_rejects_unknown_format_with_an_explanation(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, _app):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        response = await client.post(
            f"/api/collections/{collection_id}/documents",
            files={"files": ("програма.exe", b"MZ\x90\x00", "application/octet-stream")},
        )
    assert response.status_code == 415
    detail = response.json()["detail"]
    assert ".exe" in detail and "Word" in detail and "Excel" in detail and "DjVu" in detail


async def test_upload_rejects_empty_file(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, _app):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        response = await client.post(
            f"/api/collections/{collection_id}/documents",
            files={"files": ("порожній.txt", b"", "text/plain")},
        )
    assert response.status_code == 400


async def test_upload_enforces_size_limit(tmp_path) -> None:
    settings = make_settings(tmp_path, max_upload_bytes=1024, upload_chunk_bytes=256)
    async with api_client(settings) as (client, application):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        response = await client.post(
            f"/api/collections/{collection_id}/documents",
            files={"files": ("велике.txt", b"x" * 5000, "text/plain")},
        )
        assert response.status_code == 413
        # Недописаний файл прибирається: інакше кожна відхилена спроба
        # лишала б сміття в каталозі даних.
        docs_dir = application.state.services.paths.documents_dir
        assert list(docs_dir.iterdir()) == []


async def test_upload_stores_under_uuid_not_original_name(tmp_path) -> None:
    """Кирилична назва плюс глибокий шлях тривіально пробивають MAX_PATH 260
    на Windows. Оригінальна назва живе метаданими в SQLite."""
    async with api_client(make_settings(tmp_path)) as (client, application):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        document = await upload_text(
            client, collection_id,
            name="Методичні рекомендації щодо стрільби артилерії.txt",
        )
        docs_dir = application.state.services.paths.documents_dir
        stored = list(docs_dir.iterdir())
    assert len(stored) == 1
    assert stored[0].name == f"{document['id']}.txt"
    assert document["originalName"].startswith("Методичні")


async def test_documents_list_carries_status_and_job(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, _app):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        document = await upload_text(client, collection_id)

        listed = (await client.get(f"/api/collections/{collection_id}/documents")).json()
    assert len(listed) == 1
    assert listed[0]["id"] == document["id"]
    assert listed[0]["status"] == "QUEUED"
    assert listed[0]["sizeBytes"] == len(SAMPLE_TEXT.encode("utf-8"))
    assert listed[0]["job"]["type"] == "PARSE"


async def test_reingest_switches_mode_and_requeues(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, application):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        document = await upload_text(client, collection_id)

        response = await client.post(
            f"/api/documents/{document['id']}/reingest", json={"mode": "DEEP"}
        )
        assert response.status_code == 200
        assert response.json()["ingestMode"] == "DEEP"
        assert response.json()["status"] == "QUEUED"

        jobs = application.state.services.queue.for_document(document["id"])
        assert [j["state"] for j in jobs].count("CANCELLED") == 1
        assert any(j["state"] == "QUEUED" and j["priority"] == 50 for j in jobs)


async def test_reingest_rejects_unknown_mode(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, _app):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        document = await upload_text(client, collection_id)
        response = await client.post(
            f"/api/documents/{document['id']}/reingest", json={"mode": "МАГІЯ"}
        )
    assert response.status_code == 422


async def test_cancel_reports_page_boundary_latency(tmp_path) -> None:
    """Скасування кооперативне: воркер перевіряє прапорець МІЖ сторінками."""
    async with api_client(make_settings(tmp_path)) as (client, _app):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        document = await upload_text(client, collection_id)
        body = (await client.post(f"/api/documents/{document['id']}/cancel")).json()
    assert body["cancelled"] == 1
    assert "сторінки" in body["detail"]


async def test_delete_document_removes_file_and_chunks(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, application):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        document = await upload_text(client, collection_id)
        docs_dir = application.state.services.paths.documents_dir
        assert list(docs_dir.iterdir())

        assert (await client.delete(f"/api/documents/{document['id']}")).status_code == 204
        assert list(docs_dir.iterdir()) == []
        assert (await client.get(f"/api/documents/{document['id']}/pages")).status_code == 404


# ------------------------------------------------------- віддача файлу
async def test_file_endpoint_supports_range(tmp_path) -> None:
    """PDF.js читає файл частинами: спершу хвіст із xref, потім потрібні
    сторінки. Без Range клік по цитаті означав би завантаження всіх 300 МБ."""
    payload = "0123456789" * 40
    async with api_client(make_settings(tmp_path)) as (client, _app):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        document = await upload_text(client, collection_id, text=payload)

        whole = await client.get(f"/api/documents/{document['id']}/file")
        assert whole.status_code == 200
        assert whole.headers["accept-ranges"] == "bytes"
        assert whole.text == payload

        part = await client.get(
            f"/api/documents/{document['id']}/file", headers={"Range": "bytes=10-19"}
        )
        assert part.status_code == 206
        assert part.headers["content-range"] == f"bytes 10-19/{len(payload)}"
        assert part.text == payload[10:20]

        tail = await client.get(
            f"/api/documents/{document['id']}/file", headers={"Range": "bytes=-5"}
        )
        assert tail.status_code == 206
        assert tail.text == payload[-5:]

        open_ended = await client.get(
            f"/api/documents/{document['id']}/file", headers={"Range": "bytes=395-"}
        )
        assert open_ended.status_code == 206
        assert open_ended.text == payload[395:]

        beyond = await client.get(
            f"/api/documents/{document['id']}/file", headers={"Range": "bytes=9999-"}
        )
        assert beyond.status_code == 416
        assert beyond.headers["content-range"] == f"bytes */{len(payload)}"


async def test_file_name_is_rfc5987_encoded(tmp_path) -> None:
    """Кирилична назва в голому `filename=` ламає заголовок; браузер
    показує «Настанова.pdf» лише через `filename*`."""
    async with api_client(make_settings(tmp_path)) as (client, _app):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        document = await upload_text(client, collection_id, name="Настанова.txt")
        response = await client.get(
            f"/api/documents/{document['id']}/file", params={"download": "true"}
        )
    disposition = response.headers["content-disposition"]
    assert disposition.startswith("attachment; filename*=UTF-8''")
    assert "%D0%9D" in disposition          # «Н» у percent-encoding


async def test_file_missing_on_disk_is_404(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, application):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        document = await upload_text(client, collection_id)
        for path in application.state.services.paths.documents_dir.iterdir():
            path.unlink()
        response = await client.get(f"/api/documents/{document['id']}/file")
    assert response.status_code == 404


# ------------------------------------------------------------- діагностика
async def test_diagnostics_bundle_hides_titles_by_default(tmp_path) -> None:
    """Це військова академія: перелік завантажених матеріалів сам по собі є
    інформацією. Вміст документів не потрапляє в пакет ніколи."""
    async with api_client(make_settings(tmp_path)) as (client, _app):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        await upload_text(client, collection_id, name="Таємна методичка.txt")

        response = await client.get("/api/diagnostics/bundle")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/zip"
        archive = zipfile.ZipFile(io.BytesIO(response.content))
        names = set(archive.namelist())
        assert {"readme.txt", "settings.json", "documents.json", "jobs.json"} <= names
        documents = json.loads(archive.read("documents.json"))
        assert documents and "title" not in documents[0]
        assert "Таємна" not in response.content.decode("utf-8", errors="ignore")
        assert "Деривація" not in response.content.decode("utf-8", errors="ignore")

        # ?includeTitles=true САМ ПО СОБІ не має права обійти політику.
        # Раніше вираз `include_titles and setting or include_titles`
        # згортався до просто `include_titles`, тому налаштування
        # `diagnostics_include_titles` («вимкнено за замовчуванням: військова
        # академія, самі назви матеріалів є інформацією») не мало жодного
        # впливу, і запит вивантажував назви в пакет підтримки.
        with_titles = await client.get(
            "/api/diagnostics/bundle", params={"includeTitles": "true"}
        )
        archive = zipfile.ZipFile(io.BytesIO(with_titles.content))
        documents = json.loads(archive.read("documents.json"))
        assert "title" not in documents[0], (
            "запит не має обходити політику: потрібні І дозвіл у налаштуваннях, І параметр"
        )


async def test_titles_appear_only_when_policy_allows_and_caller_asks(tmp_path) -> None:
    """Обидві умови разом — і лише разом."""
    settings = make_settings(tmp_path)
    object.__setattr__(settings, "diagnostics_include_titles", True) \
        if getattr(type(settings), "model_config", None) is None else None
    settings = settings.model_copy(update={"diagnostics_include_titles": True})

    async with api_client(settings) as (client, _app):
        assistant = await create_assistant(client)
        await upload_text(client, assistant["collections"][0]["id"],
                          name="Таємна методичка.txt")

        without = await client.get("/api/diagnostics/bundle")
        docs = json.loads(zipfile.ZipFile(io.BytesIO(without.content)).read("documents.json"))
        assert "title" not in docs[0], "без параметра назв не видаємо навіть за дозволу"

        with_titles = await client.get(
            "/api/diagnostics/bundle", params={"includeTitles": "true"}
        )
        docs = json.loads(zipfile.ZipFile(io.BytesIO(with_titles.content)).read("documents.json"))
        assert docs[0]["title"] == "Таємна методичка"


# --------------------------------------------------------------- 404-и
async def test_unknown_ids_are_404_not_500(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, _app):
        assert (await client.get("/api/assistants/невідомий")).status_code == 404
        assert (await client.get("/api/collections/невідома/documents")).status_code == 404
        assert (await client.get("/api/documents/невідомий/pages")).status_code == 404
        assert (await client.get("/api/documents/невідомий/file")).status_code == 404
        assert (await client.get("/api/sessions/невідома/messages")).status_code == 404
        assert (await client.get("/api/messages/невідоме/why")).status_code == 404
        assert (await client.get(
            "/api/sessions", params={"assistant_id": "невідомий"}
        )).status_code == 404


# ----------------------------------------------- копія для перегляду (Word, Excel)
async def _upload(client, collection_id: str, name: str, data: bytes) -> dict:
    response = await client.post(
        f"/api/collections/{collection_id}/documents",
        files={"files": (name, data, "application/octet-stream")},
    )
    response.raise_for_status()
    return response.json()[0]


async def test_viewer_gets_the_pdf_copy_but_download_gives_the_original(tmp_path) -> None:
    """Цитати посилаються на сторінки PDF-копії — її й показуємо; викладач,
    що тисне «завантажити», хоче свій DOCX, а не PDF."""
    async with api_client(make_settings(tmp_path)) as (client, application):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        document = await _upload(client, collection_id, "Методичка.docx", b"PK docx bytes")
        docs_dir = application.state.services.paths.documents_dir
        (docs_dir / f"{document['id']}.view.pdf").write_bytes(b"%PDF-1.7 copy")

        shown = await client.get(f"/api/documents/{document['id']}/file")
        assert shown.content == b"%PDF-1.7 copy"
        assert shown.headers["content-type"] == "application/pdf"
        assert "%D0%9C%D0%B5" in shown.headers["content-disposition"]   # «Ме…»
        assert shown.headers["content-disposition"].endswith(".pdf")

        original = await client.get(f"/api/documents/{document['id']}/file",
                                    params={"download": "true"})
        assert original.content == b"PK docx bytes"
        assert original.headers["content-disposition"].endswith(".docx")

        preview = (await client.get(f"/api/documents/{document['id']}/preview")).json()
        assert preview == {"kind": "pdf"}


async def test_preview_before_conversion_says_so(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, _app):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        document = await _upload(client, collection_id, "Лекція.pptx", b"PK pptx")
        preview = (await client.get(f"/api/documents/{document['id']}/preview")).json()
    assert preview["kind"] == "none" and "обробки" in preview["detail"]


async def test_preview_of_a_spreadsheet_shows_the_sheet_and_the_cited_rows(tmp_path) -> None:
    """PDF-переглядач не відкриє таблицю; панель джерела показує сам аркуш
    і підсвічує рядки, на які послалась відповідь."""
    import io

    openpyxl = pytest.importorskip("openpyxl")
    from tests.helpers_api import wait_for_status

    book = openpyxl.Workbook()
    book.active.title = "Норми"
    book.active.append(["Норматив", "Відмінно"])
    book.active.append(["Розгортання гаубиці", "1 хв 30 с"])
    book.create_sheet("Цілі").append(["Ціль", "Дальність"])
    book["Цілі"].append(["Спостережний пункт", "8400"])
    buffer = io.BytesIO()
    book.save(buffer)

    async with api_client(make_settings(tmp_path, worker_mode="inline")) as (client, application):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        document = await _upload(client, collection_id, "Нормативи.xlsx", buffer.getvalue())
        ready = await wait_for_status(client, collection_id, document["id"])
        assert ready["status"] == "READY", ready
        with application.state.services.db.connection() as con:
            uid = con.execute(
                "SELECT chunk_uid FROM chunks WHERE document_id=? AND level='L2'"
                " AND page_from=2", (document["id"],),
            ).fetchone()[0]

        preview = (await client.get(
            f"/api/documents/{document['id']}/preview", params={"page": 2, "chunk": uid},
        )).json()
        first = (await client.get(f"/api/documents/{document['id']}/preview")).json()

    assert preview["kind"] == "text"
    assert (preview["page"], preview["pageCount"], preview["pageLabel"]) == (2, 2, "арк. Цілі")
    assert "| Спостережний пункт | 8400 |" in preview["text"]
    assert "Розгортання" not in preview["text"]                  # лише свій аркуш
    span = preview["highlight"]
    assert span and "Спостережний пункт" in preview["text"][span["from"]:span["to"]]
    assert first["pageLabel"] == "арк. Норми" and first["highlight"] is None


async def test_delete_removes_the_viewing_copies_too(tmp_path) -> None:
    async with api_client(make_settings(tmp_path)) as (client, application):
        assistant = await create_assistant(client)
        collection_id = assistant["collections"][0]["id"]
        document = await _upload(client, collection_id, "Наказ.doc", b"\xd0\xcf doc")
        docs_dir = application.state.services.paths.documents_dir
        for suffix in (".view.pdf", ".view.json"):
            (docs_dir / f"{document['id']}{suffix}").write_bytes(b"x")
        assert (await client.delete(f"/api/documents/{document['id']}")).status_code == 204
        assert list(docs_dir.iterdir()) == []
