"""Завантажувач моделей, що постачається в застосунку (`app/model_fetch.py`).

Мережі тут немає: `urllib.request.urlopen` підмінено сервером у пам'яті, який
уміє Range, 404 і «підсунути інші байти». Перевіряється те, що на машині
викладача коштує найдорожче: обірване з'єднання (докачування замість «з
початку»), зниклий репозиторій (дзеркало), чужий вміст (SHA-256) і чесний
прогрес для майстра першого запуску.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from app import model_fetch as mf


class _Response(io.BytesIO):
    def __init__(self, body: bytes, *, status: int, length: int) -> None:
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(length)}


class FakeServer:
    """`urlopen` у пам'яті: файли за URL, Range, обрив посеред файлу."""

    def __init__(self, files: dict[str, bytes], *, honour_range: bool = True) -> None:
        self.files = files
        self.honour_range = honour_range
        self.requests: list[tuple[str, str, str | None]] = []
        self.cut_after: dict[str, int] = {}   # url → скільки байтів віддати й «обірвати»

    def __call__(self, req: urllib.request.Request, timeout: float | None = None) -> _Response:
        url, method = req.full_url, req.get_method()
        rng = req.get_header("Range")
        self.requests.append((method, url, rng))
        if url not in self.files:
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]
        body = self.files[url]
        if method == "HEAD":
            return _Response(b"", status=200, length=len(body))
        start = 0
        status = 200
        if rng and self.honour_range:
            start = int(rng.split("=", 1)[1].rstrip("-"))
            status = 206
        payload = body[start:]
        if url in self.cut_after:
            payload = payload[: self.cut_after.pop(url)]
        return _Response(payload, status=status, length=len(body) - start)


def _asset(files: dict[str, bytes], *, mirror: bool = False, pin: bool = False) -> mf.ModelAsset:
    return mf.ModelAsset(
        id="fake",
        repo="org/fake",
        revision="v1",
        dest="embeddings/fake",
        licence="MIT",
        purpose="тест",
        approx_mb=1,
        files=tuple(
            mf.ModelFile(name, sha256=hashlib.sha256(body).hexdigest() if pin else None)
            for name, body in files.items()
        ),
        endpoint="https://primary.test",
        mirrors=(mf.Mirror("https://mirror.test", "org/fake", "v1"),) if mirror else (),
    )


def _url(base: str, name: str) -> str:
    return f"{base}/org/fake/resolve/v1/{name}"


@pytest.fixture
def no_sleep(monkeypatch) -> None:
    monkeypatch.setattr(mf.time, "sleep", lambda _s: None)


# --------------------------------------------------------------- докачування
def test_interrupted_download_resumes_from_the_partial_file(tmp_path, monkeypatch) -> None:
    body = bytes(range(256)) * 40
    url = _url("https://primary.test", "model.onnx")
    server = FakeServer({url: body})
    monkeypatch.setattr(urllib.request, "urlopen", server)
    dest = tmp_path / "model.onnx"
    (tmp_path / "model.onnx.part").write_bytes(body[:1000])

    size = mf.download([url], dest, expected_size=len(body), sleep=lambda _s: None)

    assert size == len(body) and dest.read_bytes() == body
    assert server.requests[-1][2] == "bytes=1000-", "мусить докачувати, а не качати заново"
    assert not (tmp_path / "model.onnx.part").exists()


def test_server_that_ignores_range_restarts_the_file_cleanly(tmp_path, monkeypatch) -> None:
    body = b"0123456789" * 300
    url = _url("https://primary.test", "model.onnx")
    monkeypatch.setattr(urllib.request, "urlopen", FakeServer({url: body}, honour_range=False))
    dest = tmp_path / "model.onnx"
    (tmp_path / "model.onnx.part").write_bytes(body[:700])

    mf.download([url], dest, expected_size=len(body), sleep=lambda _s: None)

    assert dest.read_bytes() == body, "200 замість 206 — писати з нуля, не дописувати"


def test_connection_cut_mid_file_is_retried_and_completed(tmp_path, monkeypatch) -> None:
    body = b"x" * 5000
    url = _url("https://primary.test", "model.onnx")
    server = FakeServer({url: body})
    server.cut_after[url] = 1234
    monkeypatch.setattr(urllib.request, "urlopen", server)

    mf.download([url], tmp_path / "model.onnx", expected_size=len(body), sleep=lambda _s: None)

    assert (tmp_path / "model.onnx").read_bytes() == body
    assert [r[2] for r in server.requests] == [None, "bytes=1234-"]


# --------------------------------------------------------- дзеркала і суми
def test_missing_primary_falls_back_to_the_mirror(tmp_path, monkeypatch) -> None:
    body = b"ocr-weights"
    asset = _asset({"det.onnx": body}, mirror=True, pin=True)
    server = FakeServer({_url("https://mirror.test", "det.onnx"): body})
    monkeypatch.setattr(urllib.request, "urlopen", server)
    f = asset.files[0]

    mf.download(asset.urls(f), tmp_path / "det.onnx", sha256=f.sha256, sleep=lambda _s: None)

    assert (tmp_path / "det.onnx").read_bytes() == body
    # 404 — це «файлу тут немає», а не збій мережі: повторів на ньому бути не може.
    assert [r[1] for r in server.requests].count(asset.url(f)) == 1


def test_wrong_bytes_are_rejected_and_the_next_source_is_tried(tmp_path, monkeypatch) -> None:
    good = b"real ocr weights"
    asset = _asset({"det.onnx": good}, mirror=True, pin=True)
    monkeypatch.setattr(urllib.request, "urlopen", FakeServer({
        _url("https://primary.test", "det.onnx"): b"tampered weights",
        _url("https://mirror.test", "det.onnx"): good,
    }))
    f = asset.files[0]

    mf.download(asset.urls(f), tmp_path / "det.onnx", sha256=f.sha256, sleep=lambda _s: None)

    assert (tmp_path / "det.onnx").read_bytes() == good


def test_no_good_source_raises_and_leaves_no_plausible_file(tmp_path, monkeypatch) -> None:
    asset = _asset({"det.onnx": b"good"}, mirror=True, pin=True)
    monkeypatch.setattr(urllib.request, "urlopen", FakeServer({
        _url("https://primary.test", "det.onnx"): b"evil",
    }))
    f = asset.files[0]

    with pytest.raises(mf.DownloadError) as info:
        mf.download(asset.urls(f), tmp_path / "det.onnx", sha256=f.sha256, sleep=lambda _s: None)

    assert "det.onnx" in str(info.value)
    assert not (tmp_path / "det.onnx").exists()
    assert not (tmp_path / "det.onnx.part").exists()


# ------------------------------------------------------------ план і прогрес
def test_fetch_skips_present_files_and_reports_honest_progress(tmp_path, monkeypatch) -> None:
    files = {"model.onnx": b"m" * 3000, "tokenizer.json": b"{}", "config.json": b"{\"a\": 1}"}
    asset = _asset(files)
    monkeypatch.setattr(urllib.request, "urlopen", FakeServer(
        {_url("https://primary.test", name): body for name, body in files.items()}
    ))
    (tmp_path / "embeddings" / "fake").mkdir(parents=True)
    (tmp_path / "embeddings" / "fake" / "config.json").write_bytes(files["config.json"])
    events: list[dict] = []

    done = mf.fetch(tmp_path, [asset], quiet=True, on_event=events.append, progress_interval_s=0)

    plan = events[0]
    assert plan == {"event": "plan", "files": 2, "totalBytes": 3002}, "наявний файл не качаємо"
    finished = [e for e in events if e["event"] == "file"]
    assert [e["file"] for e in finished] == ["embeddings/fake/model.onnx",
                                             "embeddings/fake/tokenizer.json"]
    assert finished[-1]["doneBytes"] == finished[-1]["totalBytes"] == done == 3002
    progress = [e["doneBytes"] for e in events if e["event"] == "progress"]
    assert progress == sorted(progress), "індикатор не має відкочуватись назад"
    assert mf.missing_files(tmp_path, [asset]) == []


def test_missing_files_needs_no_network_and_treats_empty_files_as_missing(tmp_path) -> None:
    asset = _asset({"model.onnx": b"m", "tokenizer.json": b"t"})
    (tmp_path / "embeddings" / "fake").mkdir(parents=True)
    (tmp_path / "embeddings" / "fake" / "model.onnx").write_bytes(b"")
    (tmp_path / "embeddings" / "fake" / "tokenizer.json").write_bytes(b"{}")

    missing = mf.missing_files(tmp_path, [asset])

    # Порожній файл — це обірване копіювання з носія, а не модель.
    assert [f.path for _a, f in missing] == ["model.onnx"]


def test_cli_progress_json_is_what_the_setup_wizard_reads(tmp_path, monkeypatch, capsys) -> None:
    files = {"model.onnx": b"m" * 100, "tokenizer.json": b"{}"}
    asset = _asset(files)
    monkeypatch.setattr(urllib.request, "urlopen", FakeServer(
        {_url("https://primary.test", name): body for name, body in files.items()}
    ))
    monkeypatch.setattr(mf, "catalog_for", lambda _profile, _only=(): [asset])

    code = mf.main(["--models-dir", str(tmp_path), "--progress-json"])

    assert code == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "plan" and kinds[-2:] == ["verify", "done"]
    manifest = json.loads((tmp_path / mf.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert {f["relpath"] for f in manifest["models"][0]["files"]} == {
        "embeddings/fake/model.onnx", "embeddings/fake/tokenizer.json",
    }


def test_cli_failure_is_a_json_error_event_and_a_nonzero_exit(
    tmp_path, monkeypatch, capsys, no_sleep
) -> None:
    asset = _asset({"model.onnx": b"m"})
    monkeypatch.setattr(urllib.request, "urlopen", FakeServer({}))
    monkeypatch.setattr(mf, "catalog_for", lambda _profile, _only=(): [asset])

    code = mf.main(["--models-dir", str(tmp_path), "--progress-json"])

    assert code == 1
    last = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert last["event"] == "error"
    assert "model.onnx" in last["message"]


# ------------------------------------------------------------- межа довіри
def test_downloader_imports_nothing_from_the_app() -> None:
    """У процесі завантажувача немає мережевого гарда — і саме тому в ньому не
    може бути ні бази, ні матеріалів: жодного імпорту з `app`."""
    tree = ast.parse(Path(mf.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module and not node.module.startswith("app"), node.module
        elif isinstance(node, ast.Import):
            assert all(not alias.name.startswith("app") for alias in node.names)


def test_every_url_in_the_catalog_is_https_and_fixed() -> None:
    for asset in mf.CATALOG:
        for f in asset.files:
            for url in asset.urls(f):
                assert url.startswith("https://"), url


def test_script_and_shipped_module_are_the_same_catalog() -> None:
    from helpers_packaging import script

    fetch_script = script("fetch_models")
    assert fetch_script.CATALOG is mf.CATALOG
    assert fetch_script.main is mf.main
