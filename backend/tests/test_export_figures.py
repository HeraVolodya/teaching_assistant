"""Рисунки з процитованих сторінок PDF (`figures.py` + дочірній `figure_extract.py`, A-8).

PDF для тестів будується тут же, pypdfium2: сторінка 1 — фото 600×400 на 30 %
сторінки (його й чекаємо), 2 — зображення на всю сторінку (скан), 3 — чотири смуги
по 22 % (разом понад 80 % — теж скан), 4 — значок 50×50 (замалий).
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from app.export import figures, render_pptx, theme
from app.export.outline import parse_markdown
from app.export.render import SourceRef, cited_sources

PAGE_W, PAGE_H = 612, 792
SHA = "ab" * 32
DECK = ("# Будова гармати\n\n## Основні частини\n- Ствол спрямовує снаряд у ціль [1].\n"
        "- Лафет тримає ствол і гасить віддачу [1].\n- Приціл наводить гармату на ціль [1].\n")


@pytest.fixture(autouse=True)
def _reset() -> None:
    figures.configure(None)
    yield
    figures.configure(None)


def _picture(width: int, height: int, seed: int) -> object:
    from PIL import Image, ImageDraw

    image = Image.linear_gradient("L").resize((width, height)).convert("RGB")
    draw = ImageDraw.Draw(image)
    for k in range(6):
        x = (seed * 37 + k * 83) % max(1, width - 40)
        top = k * height // 7
        draw.rectangle((x, top, x + 40, top + height // 9), fill=(40 * k, 90, 200 - 30 * k))
    return image


def _place(pdf: object, page: object, image: object, x: float, y: float, w: float, h: float) -> None:
    import pypdfium2 as pdfium

    obj = pdfium.PdfImage.new(pdf)
    obj.set_bitmap(pdfium.PdfBitmap.from_pil(image), pages=[page])
    obj.set_matrix(pdfium.PdfMatrix().scale(w, h).translate(x, y))
    page.insert_obj(obj)


def _build_pdf(path: Path) -> Path:
    pdfium = pytest.importorskip("pypdfium2")
    pdf = pdfium.PdfDocument.new()
    try:
        page = pdf.new_page(PAGE_W, PAGE_H)                        # 1: 30 % площі, 3:2
        w = (0.3 * PAGE_W * PAGE_H * 1.5) ** 0.5
        _place(pdf, page, _picture(600, 400, 1), 70, 300, w, w / 1.5)
        page.gen_content()
        page = pdf.new_page(PAGE_W, PAGE_H)                        # 2: на всю сторінку
        _place(pdf, page, _picture(600, 800, 2), 0, 0, PAGE_W, PAGE_H)
        page.gen_content()
        page = pdf.new_page(PAGE_W, PAGE_H)                        # 3: чотири смуги по 22 %
        for k in range(4):
            _place(pdf, page, _picture(600, 200, 3 + k), 0, k * 0.22 * PAGE_H, PAGE_W, 0.22 * PAGE_H)
        page.gen_content()
        page = pdf.new_page(PAGE_W, PAGE_H)                        # 4: 50×50 px
        _place(pdf, page, _picture(50, 50, 7), 100, 100, 200, 200)
        page.gen_content()
        pdf.save(str(path))
    finally:
        pdf.close()
    return path


@pytest.fixture
def setup(tmp_path: Path) -> tuple[SourceRef, Path]:
    docs, cache = tmp_path / "docs", tmp_path / "cache"
    docs.mkdir()
    pdf = _build_pdf(docs / "підручник.pdf")
    figures.configure(docs, cache)
    ref = SourceRef(1, "Підручник", "с. 1–4", document_id="doc1", stored_path=pdf.name, content_sha=SHA,
                    pages=(1, 2, 3, 4))
    return ref, cache / "figures" / "doc1" / SHA[:16]


def _no_spawn(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("дочірній процес не мав запускатися")

    monkeypatch.setattr(figures.subprocess, "run", fail)


def _command(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    monkeypatch.setattr(figures, "_command", lambda: [sys.executable, "-c", code])


def _render(text: str, sources: dict[int, SourceRef]) -> tuple[list[str], dict[str, int], bytes]:
    outline = parse_markdown(text, fallback_title="запасна")
    cited = cited_sources(outline, sources)
    data, stats, placed = render_pptx._render(outline, sources, cited, day="01.01.2027")
    return [p.kind for p in placed], stats, data


# ------------------------------------------------------------ витягання
def test_рисунок_лише_зі_сторінки_з_фото(setup: tuple[SourceRef, Path]) -> None:
    ref, folder = setup
    figures.prepare([[ref]])
    figure = figures.find([ref], used=set())
    assert figure is not None and figure.page == 1 and figure.source == ref
    assert max(figure.width_px, figure.height_px) <= theme.FIGURE_LIMITS["max_long_px"]
    assert figure.width_px > figure.height_px                    # 3:2 збережено
    cached = [json.loads((folder / f"p{p}.json").read_text(encoding="utf-8"))["images"] for p in (1, 2, 3, 4)]
    assert [len(images) for images in cached] == [1, 0, 0, 0]
    assert figures.find([ref], used={figure.key}) is None        # той самий рисунок — раз на колоду
    assert not list(folder.glob("*.inprogress")) and not list(folder.glob("*.tmp"))


def test_кеш_не_запускає_процес_удруге(setup: tuple[SourceRef, Path],
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    ref, _ = setup
    figures.prepare([[ref]])
    _no_spawn(monkeypatch)
    figures.prepare([[ref]])
    assert figures.find([ref], used=set()) is not None


def test_тайм_аут_нічого_не_кешує_а_колода_є(setup: tuple[SourceRef, Path],
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    ref, folder = setup
    _command(monkeypatch, "import time; time.sleep(30)")
    monkeypatch.setattr(theme, "FIGURE_TIMEOUT_S", 0.5)
    figures.prepare([[ref]])
    assert figures.find([ref], used=set()) is None
    assert not list(folder.glob("p*.json"))
    kinds, stats, _ = _render(DECK, {1: ref})
    assert "figure_text" not in kinds and stats["slides"] == 1


def test_падіння_процесу_не_ламає_колоду(setup: tuple[SourceRef, Path],
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    ref, _ = setup
    _command(monkeypatch, "import os; os._exit(3)")
    figures.prepare([[ref]])
    assert figures.find([ref], used=set()) is None
    kinds, _, _ = _render(DECK, {1: ref})
    assert "figure_text" not in kinds


# Падає, лишивши маркер спроби на кожній сторінці завдання, — як процес, що впав на сторінці.
CRASH_ON_PAGE = (
    "import json, os, sys, pathlib\n"
    "job = json.loads(sys.stdin.buffer.read().decode('utf-8'))\n"
    "for d in job['docs']:\n"
    "    folder = pathlib.Path(job['cache_dir'], 'figures', d['document_id'], d['sha16'])\n"
    "    folder.mkdir(parents=True, exist_ok=True)\n"
    "    for p in d['pages']:\n"
    "        (folder / f'p{p}.inprogress').write_text(str(d['attempt']))\n"
    "os._exit(3)\n"
)


def test_сторінка_що_валить_процес_пробується_двічі(setup: tuple[SourceRef, Path],
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    ref, folder = setup
    one = SourceRef(1, ref.title, ref.label, document_id=ref.document_id, stored_path=ref.stored_path,
                    content_sha=ref.content_sha, pages=(1,))
    _command(monkeypatch, CRASH_ON_PAGE)
    figures.prepare([[one]])
    assert (folder / "p1.inprogress").read_text() == "1"
    figures.prepare([[one]])                                     # друга спроба — окремим процесом
    assert (folder / "p1.inprogress").read_text() == "2"
    _no_spawn(monkeypatch)
    figures.prepare([[one]])                                     # третьої немає
    assert json.loads((folder / "p1.json").read_text(encoding="utf-8")) == {"images": [], "failed": True}
    assert not (folder / "p1.inprogress").exists()
    kinds, stats, _ = _render(DECK, {1: one})
    assert "figure_text" not in kinds and stats["slides"] == 1


def _photos(path: Path, count: int) -> Path:
    """PDF із `count` сторінок, на кожній — інше фото (не логотип: розмір і місце різні)."""
    pdfium = pytest.importorskip("pypdfium2")
    pdf = pdfium.PdfDocument.new()
    try:
        for k in range(count):
            page = pdf.new_page(PAGE_W, PAGE_H)
            w = (0.3 * PAGE_W * PAGE_H * 1.5) ** 0.5 - 20 * k
            image = _picture(600 + 40 * k, 400 + 20 * k, 11 + k)
            _place(pdf, page, image, 60 + 15 * k, 280 + 10 * k, w, w / 1.5)
            page.gen_content()
        pdf.save(str(path))
    finally:
        pdf.close()
    return path


def _child(monkeypatch: pytest.MonkeyPatch, patch: str) -> None:
    """Справжній `figure_extract` у дочірньому процесі, але з підміною `patch` перед запуском."""
    _command(monkeypatch,
             f"import os, sys\n{patch}\nimport app.export.figure_extract as fe\nsys.exit(fe.main())")


def test_маркер_стоїть_лише_навколо_ризикованого_виклику(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Збій на першому растрі з трьох лишає маркер лише на тій сторінці: інші дві не стають
    «підозрілими» й наступного разу йдуть звичайним завданням, а не повторами по одній (PK-C-1)."""
    docs, cache = tmp_path / "docs", tmp_path / "cache"
    docs.mkdir()
    _photos(docs / "фото.pdf", 3)
    figures.configure(docs, cache)
    ref = SourceRef(1, "Фото", "с. 1–3", document_id="doc3", stored_path="фото.pdf", content_sha=SHA,
                    pages=(1, 2, 3))
    folder = cache / "figures" / "doc3" / SHA[:16]
    _child(monkeypatch, "import app.export.figure_extract as fe; fe._save = lambda *a, **k: os._exit(3)")
    figures.prepare([[ref]])
    assert sorted(p.name for p in folder.iterdir()) == ["p1.inprogress"]
    assert (folder / "p1.inprogress").read_text() == "1"
    calls: list[list[dict]] = []
    monkeypatch.setattr(figures, "_run", lambda docs: calls.append(docs))
    figures.prepare([[ref]])
    assert [[(d["pages"], d["attempt"]) for d in docs] for docs in calls] == [[([2, 3], 1)], [([1], 2)]]


def test_не_більше_одного_повтору_на_завантаження(setup: tuple[SourceRef, Path],
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Кожен повтор може висіти весь тайм-аут під `_lock`: за одне завантаження — один (PK-C-1)."""
    ref, folder = setup
    folder.mkdir(parents=True)
    for page in (1, 2, 3):
        (folder / f"p{page}.inprogress").write_text("1")
    calls: list[list[dict]] = []
    monkeypatch.setattr(figures, "_run", lambda docs: calls.append(docs))
    figures.prepare([[ref]])
    retries = [d for docs in calls for d in docs if d["attempt"] == 2]
    assert len(retries) == 1 and retries[0]["pages"] == [1]
    assert [d["pages"] for docs in calls for d in docs if d["attempt"] == 1] == [[4]]


def test_документ_що_валить_відкриття_пробується_двічі(setup: tuple[SourceRef, Path],
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """Збій у `PdfDocument(...)` лишає маркер документа; друга спроба — окремим процесом,
    після неї всі сторінки — «без рисунка», процес більше не запускається (PK-C-1)."""
    ref, folder = setup
    _child(monkeypatch, "import pypdfium2; pypdfium2.PdfDocument = lambda *a, **k: os._exit(3)")
    figures.prepare([[ref]])
    assert (folder / "document.inprogress").read_text() == "1"
    figures.prepare([[ref]])
    assert (folder / "document.inprogress").read_text() == "2"
    _no_spawn(monkeypatch)
    figures.prepare([[ref]])
    assert not (folder / "document.inprogress").exists()
    failed = {"images": [], "failed": True}
    cached = [json.loads((folder / f"p{p}.json").read_text(encoding="utf-8")) for p in (1, 2, 3, 4)]
    assert cached == [failed] * 4


def test_процес_що_падає_ще_до_документа_відкладається(setup: tuple[SourceRef, Path],
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """Збій на імпорті (DLL pdfium) не лишає жодного сліду: такий процес не запускається на
    кожному завантаженні, а лише після `FIGURE_BACKOFF_S` чи нового `configure` (PK-C-1)."""
    ref, _ = setup
    docs, cache = figures._documents_dir, figures._cache_dir
    _command(monkeypatch, "import os; os._exit(3)")
    figures.prepare([[ref]])
    assert figures.available() and not figures._can_extract()
    with monkeypatch.context() as patch:
        _no_spawn(patch)
        figures.prepare([[ref]])
        kinds, _, _ = _render(DECK, {1: ref})
        assert "figure_text" not in kinds
    clock = figures.time.monotonic
    monkeypatch.setattr(figures.time, "monotonic", lambda: clock() + theme.FIGURE_BACKOFF_S + 1)
    assert figures._can_extract()
    monkeypatch.setattr(figures.time, "monotonic", clock)
    figures.prepare([[ref]])                                       # знову без сліду — знову пауза
    assert not figures._can_extract()
    figures.configure(docs, cache)
    assert figures._can_extract()


def test_пауза_не_ховає_готовий_кеш(setup: tuple[SourceRef, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """Пауза після збою стримує лише нові дочірні процеси: рисунок, що вже лежить у кеші, колода
    отримує й під час паузи, і без pdfium (PK-C-5)."""
    ref, _ = setup
    one = SourceRef(1, ref.title, "с. 1", document_id=ref.document_id, stored_path=ref.stored_path,
                    content_sha=ref.content_sha, pages=(1,))
    figures.prepare([[one]])                                       # справжній процес: с. 1 у кеші
    _command(monkeypatch, "import os; os._exit(3)")
    figures.prepare([[ref]])                                       # с. 2–4: процес без сліду → пауза
    assert not figures._can_extract()
    _no_spawn(monkeypatch)
    monkeypatch.setattr(figures.importlib.util, "find_spec", lambda name: None)
    assert figures.find([one], used=set()) is not None
    kinds, _, _ = _render(DECK, {1: one})
    assert kinds == ["figure_text"]


def test_рисунок_у_пам_яті_колода_не_залежить_від_видалення(setup: tuple[SourceRef, Path],
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """`forget()` між `find` і малюванням не дає 500: байти рисунка вже в `Figure` (DT-C-1).
    Файл зник ще до `find` — колода без рисунка, а не виняток."""
    ref, folder = setup
    one = SourceRef(1, ref.title, "с. 1", document_id=ref.document_id, stored_path=ref.stored_path,
                    content_sha=ref.content_sha, pages=(1,))
    figures.prepare([[one]])
    figure = figures.find([one], used=set())
    assert figure is not None and figure.data == figure.path.read_bytes()
    figures.forget(one.document_id)
    assert not folder.exists()
    with monkeypatch.context() as patch:
        patch.setattr(figures, "prepare", lambda refs: None)
        patch.setattr(figures, "find", lambda refs, used: figure if figure.key not in used else None)
        kinds, _, _ = _render(DECK, {1: one})
    assert kinds == ["figure_text"]
    figures.prepare([[one]])
    for image in folder.glob("p1-*"):
        image.unlink()                                             # json є, файлу вже немає
    kinds, stats, _ = _render(DECK, {1: one})
    assert "figure_text" not in kinds and stats["slides"] == 1


def test_два_потоки_разом(setup: tuple[SourceRef, Path]) -> None:
    ref, folder = setup
    barrier = threading.Barrier(2)
    found: list[object] = []

    def work() -> None:
        barrier.wait()
        figures.prepare([[ref]])
        found.append(figures.find([ref], used=set()))

    threads = [threading.Thread(target=work) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(found) == 2 and all(f is not None for f in found)
    assert found[0].key == found[1].key
    assert not list(folder.rglob("*.tmp")) and not list(folder.glob("*.inprogress"))


def test_видалений_документ_забирає_кеш(setup: tuple[SourceRef, Path]) -> None:
    ref, folder = setup
    figures.prepare([[ref]])
    assert folder.is_dir()
    figures.forget("doc1")
    assert not folder.parent.exists()
    figures.forget("../escape")                                  # не шлях за межі кешу


def test_видалення_документа_чистить_кеш_рисунків() -> None:
    import inspect

    from app.api import routes_documents

    assert "figures.forget(document_id)" in inspect.getsource(routes_documents.delete_document)


# --------------------------------------------------------------- колода
def test_слайд_з_рисунком_не_додає_слайдів(setup: tuple[SourceRef, Path]) -> None:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    ref, _ = setup
    one = SourceRef(1, ref.title, "с. 1", document_id=ref.document_id, stored_path=ref.stored_path,
                    content_sha=ref.content_sha, pages=(1,))
    kinds, stats, data = _render(DECK, {1: one})
    assert kinds == ["figure_text"]
    pictures = [shape for slide in Presentation(io.BytesIO(data)).slides for group in slide.shapes
                if group.shape_type == MSO_SHAPE_TYPE.GROUP for shape in group.shapes
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE]
    descr = [p._element.nvPicPr.cNvPr.get("descr") for p in pictures]
    assert descr == ["Рисунок із джерела: Підручник, с. 1"]
    figures.configure(None)
    plain_kinds, plain_stats, _ = _render(DECK, {1: one})
    assert plain_stats == stats and len(plain_kinds) == len(kinds)


def test_без_налаштування_рисунків_немає() -> None:
    ref = SourceRef(1, "Підручник", "с. 1", document_id="doc1", stored_path="x.pdf", content_sha=SHA,
                    pages=(1,))
    assert not figures.available()
    figures.prepare([[ref]])
    assert figures.find([ref], used=set()) is None


def test_модулі_не_тягнуть_pdfium_pptx_і_pil_при_імпорті() -> None:
    code = ("import sys, app.export, app.export.figures, app.main; "
            "print(','.join(m for m in ('pypdfium2', 'pptx', 'PIL') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


# ------------------------------------------------ сторінки джерел (store)
def _seed(tmp_path: Path):
    from app.db.database import Database
    from app.db.repositories import AssistantRepo, ChunkRepo, CollectionRepo, DocumentRepo, PageRepo
    from app.domain import Assistant, Chunk, ChunkLevel, Collection, Document, PageClass, PageInfo, new_id

    db = Database(tmp_path / "a.db")
    uids: dict[str, str] = {}
    with db.transaction() as con:
        assistant = Assistant(id=new_id(), name="А")
        AssistantRepo(con).create(assistant)
        collection = Collection(id=new_id(), assistant_id=assistant.id, name="К", embedding_model_id="m",
                                embedding_model_key="k", dim=4)
        CollectionRepo(con).create(collection)
        doc = Document(id="doc1", collection_id=collection.id, title="Підручник", original_name="п.pdf",
                       stored_path="doc1.pdf", content_sha256=SHA, page_count=9)
        DocumentRepo(con).create(doc)
        PageRepo(con).upsert_many("doc1", [PageInfo(n, page_class=PageClass.SCANNED if n == 2 else
                                                    PageClass.DIGITAL_CLEAN) for n in range(1, 6)])
        spans = {"card": (ChunkLevel.DOCUMENT_CARD, 1, 3), "zero": (ChunkLevel.LEAF, 0, 1),
                 "negative": (ChunkLevel.LEAF, -1, 2), "tail": (ChunkLevel.LEAF, 4, 9),
                 "scan": (ChunkLevel.LEAF, 1, 3), "none": (ChunkLevel.LEAF, None, None)}
        for ordinal, (name, (level, first, last)) in enumerate(spans.items()):
            chunk = Chunk(document_id="doc1", collection_id=collection.id, ordinal=ordinal, level=level,
                          display_text=name, chunk_uid=f"u-{name}", page_from=first, page_to=last)
            ChunkRepo(con).insert_many([chunk])
            uids[name] = chunk.chunk_uid
    return db, uids


def test_сторінки_джерела_фізичні_й_перевірені(tmp_path: Path) -> None:
    from app.export.store import sources_from_map

    db, uids = _seed(tmp_path)
    names = list(uids)
    with db.connection() as con:
        refs = sources_from_map(con, {str(i + 1): uids[n] for i, n in enumerate(names)})
    pages = {name: refs[i + 1].pages for i, name in enumerate(names)}
    assert pages == {"card": (), "zero": (), "negative": (), "tail": (4, 5), "scan": (1, 3), "none": ()}
    ref = refs[names.index("tail") + 1]
    assert (ref.document_id, ref.stored_path, ref.content_sha) == ("doc1", "doc1.pdf", SHA)
