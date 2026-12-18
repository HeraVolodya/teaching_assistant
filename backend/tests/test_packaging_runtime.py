"""Збірка Python-рантайму: чисті функції, які можна перевірити без uv.

Сама збірка потребує мережі й uv, тому вона перевіряється в CI. Тут
фіксуються рішення, помилка в яких коштує найдорожче:

  * розкладка інтерпретатора мусить збігатися з тим, що шукає оболонка —
    інакше застосунок не запускається взагалі;
  * `install_name_tool` мусить чіпати лише те, що справді зламається після
    перенесення в `.app` (системні бібліотеки абсолютні законно);
  * бюджет розміру мусить ловити випадкове CUDA-колесо torch.
"""

from __future__ import annotations

import ast
import fnmatch
import inspect
import json
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Iterable
from pathlib import Path

import pytest
from helpers_packaging import REPO_ROOT, TAURI_DIR, read, script

runtime = script("build_runtime")
budget = script("check_size_budget")

BACKEND_DIR = REPO_ROOT / "backend"
PYPROJECT = tomllib.loads(read(BACKEND_DIR / "pyproject.toml"))


def _declared(dependencies: list[str]) -> set[str]:
    """Імена дистрибутивів із рядків PEP 508, нормалізовані за PEP 503."""
    return {
        re.split(r"[<>=!~\[;\s]", spec, maxsplit=1)[0].strip().lower().replace("_", "-")
        for spec in dependencies
    }


# ------------------------------------------------------------- розкладка
def test_шлях_інтерпретатора_збігається_з_оболонкою() -> None:
    root = Path("/rt")
    assert runtime.python_executable(root, "Windows") == root / "python.exe"
    assert runtime.python_executable(root, "Darwin") == root / "bin" / "python3"
    assert runtime.python_executable(root, "Linux") == root / "bin" / "python3"

    # Дзеркало в Rust. Розбіжність = «Python-рантайм не знайдено» на старті.
    sidecar = read(TAURI_DIR / "src" / "sidecar.rs")
    assert 'runtime_dir.join("python.exe")' in sidecar
    assert 'join("bin").join("python3")' in sidecar


# --------------------------------------------------------------- залежності
def test_multipart_оголошено_бо_api_приймає_форми() -> None:
    """FastAPI вимагає `python-multipart` на РЕЄСТРАЦІЇ маршруту, не на запиті.

    Тобто будь-який `Form(...)`/`UploadFile` без цієї залежності — не помилка
    завантаження файлу, а RuntimeError на імпорті `app.api`, тобто застосунок,
    який не стартує. У `.venv` розробника пакет опинився транзитивно (fastapi
    та starlette згадують його в опційних extras), тому локально все працювало,
    а в чистому рантаймі `uv pip install backend[worker]` його не було — і
    падіння вилізло аж у запакованому інсталяторі.
    """
    api_dir = BACKEND_DIR / "app" / "api"
    users = [p.name for p in api_dir.glob("*.py") if re.search(r"\bUploadFile\b|\bForm\(", read(p))]
    assert users, "очікували, що API приймає форми — якщо ні, тест треба переписати"
    assert "python-multipart" in _declared(PYPROJECT["project"]["dependencies"]), (
        f"{', '.join(users)} використовують форми, але python-multipart не оголошено "
        "в backend/pyproject.toml — запакований застосунок помре на старті."
    )


def test_бібліотеки_файлів_оголошено_і_перевіряє_збірка() -> None:
    """python-docx, python-pptx, openpyxl в .venv розробника були й раніше —
    транзитивно, через docling у групі `worker`. Та сама пастка, що з
    python-multipart: легка збірка без воркера лишилася б без них. А оскільки
    `app/export` імпортує їх ЛІНИВО, `import app.main` відсутності не помітить —
    тож самоперевірка рантайму імпортує їх явно."""
    declared = _declared(PYPROJECT["project"]["dependencies"])
    assert {"python-docx", "python-pptx", "openpyxl", "xlrd"} <= declared
    for module in ("docx", "pptx", "openpyxl", "xlrd"):
        assert re.search(rf"\b{module}\b", runtime.SELF_CHECK_CODE), module
    assert "/api/messages/{message_id}/file" in runtime.SMOKE_ENDPOINTS


def test_pillow_оголошено_і_значки_перевіряє_збірка() -> None:
    """Значки слайдів тонує Pillow, а в .venv розробника він був лише транзитивно
    (група `worker`). Самоперевірка рантайму імпортує PIL і проганяє
    `icons.self_check()` — каталог, маски й таблицю ширин шрифту, які мусять
    доїхати разом із пакетом."""
    assert "pillow" in _declared(PYPROJECT["project"]["dependencies"])
    assert re.search(r"\bPIL\b", runtime.SELF_CHECK_CODE)
    assert "icons.self_check()" in runtime.SELF_CHECK_CODE


def test_self_check_імпортує_весь_застосунок() -> None:
    """Гейт, якого бракувало: відсутня залежність роутера мусить валити ЗБІРКУ.

    Поки `self_check` імпортував лише `app.config` і `app.net_guard`, рантайм
    без `python-multipart` спокійно доїжджав до інсталятора, і причина
    з'ясовувалась аж у димовому тесті — цілий цикл CI (~30 хв) замість двох
    секунд тут. `app.main` тягне всі роутери, тому саме він і мусить бути в
    перевірці, разом із `uvicorn`, якого вимагає `python -m app.main`.

    Звіряємо КОНСТАНТУ, а не текст функції: перевірка підрядка у
    `inspect.getsource` проходила б і тоді, коли `app.main` згадано лише в
    коментарі.
    """
    assert "app.main" in runtime.SELF_CHECK_CODE
    assert "uvicorn" in runtime.SELF_CHECK_CODE
    # `len(app.routes)` під FastAPI 0.141 дорівнює 8 незалежно від кількості
    # ендпоїнтів — число, яке має вигляд перевірки й не перевіряє нічого.
    assert "openapi()" in runtime.SELF_CHECK_CODE
    assert inspect.getsource(runtime.self_check).count("SELF_CHECK_CODE") == 1


def test_self_check_імпортує_скорочення_під_кількість_слайдів() -> None:
    """Чат імпортує `document_fit` і `shorten` лише всередині функції: без явного імпорту в
    самоперевірці зламаний модуль вилізе на першому «зроби на 4 слайди», а не на збірці (SC-PK-13)."""
    assert re.search(r"\bapp\.api\.document_fit\b", runtime.SELF_CHECK_CODE)
    assert re.search(r"\bapp\.export\.shorten\b", runtime.SELF_CHECK_CODE)


def test_self_check_збірки_з_воркером_запускає_рисунки(monkeypatch: pytest.MonkeyPatch) -> None:
    """Збірка з воркером запускає порожнє завдання `figure_extract`: дитина, що падає на імпорті
    pypdfium2 чи власного модуля, зупиняє збірку. Без воркера pypdfium2 немає — і рядка немає."""
    pytest.importorskip("pypdfium2")
    calls: list[str] = []
    monkeypatch.setattr(runtime, "python_executable", lambda _: Path("python"))
    monkeypatch.setattr(runtime, "run", lambda command, **_: calls.append(command[-1]))
    runtime.self_check(Path("rt"), extras=["worker"])
    runtime.self_check(Path("rt"), extras=[])
    assert calls == [runtime.SELF_CHECK_CODE + runtime.FIGURES_CHECK_CODE, runtime.SELF_CHECK_CODE]
    assert "figure_extract.run(" in runtime.FIGURES_CHECK_CODE
    assert "self_check(out_dir, extras=extras)" in inspect.getsource(runtime.main)
    exec(runtime.FIGURES_CHECK_CODE.removeprefix("; "), {})    # той самий рядок працює


def test_self_check_звіряє_контракт_димового_тесту() -> None:
    """Перейменований маршрут мусить валити ЗБІРКУ, а не димовий тест.

    `smoke_installer.py` стукає у фіксовані шляхи; якщо роутер перейменують,
    зараз це видно лише через пів години, вже на запакованому інсталяторі, як
    «Ендпоїнт не знайдено — контракт API змінився».
    """
    smoke = script("smoke_installer")
    expected = {
        smoke.HEALTH_PATH,
        smoke.ASSISTANTS_PATH,
        smoke.UPLOAD_PATH,
        smoke.SESSIONS_PATH,
        smoke.CHAT_PATH,
    }
    assert expected <= set(runtime.SMOKE_ENDPOINTS), (
        "self_check не звіряє всі шляхи, якими користується димовий тест: "
        f"бракує {sorted(expected - set(runtime.SMOKE_ENDPOINTS))}"
    )


def test_плейсхолдер_моделей_створюється(tmp_path: Path) -> None:
    # bundle.resources посилається на теку моделей; порожня тека ламає пакування,
    # а варіант «моделі на окремому носії» цілком законний.
    runtime.ensure_models_placeholder(tmp_path)
    readme = tmp_path / "models" / "README.txt"
    assert readme.exists()
    assert "manifest.json" in readme.read_text(encoding="utf-8")


# ------------------------------------------------------- оформлення слайдів
ASSET_DIR = BACKEND_DIR / "app" / "export" / "assets"
ASSET_FILES = sorted(p for p in ASSET_DIR.rglob("*") if p.is_file())


def test_файли_оформлення_не_ігноруються_git() -> None:
    """hatchling будує колесо без того, що ігнорує git: ігнорований значок не доїхав би.

    `--no-index`: hatchling дивиться на правила .gitignore, а не на те, що файл
    уже в індексі, — тож і перевірка не зважає на індекс."""
    if shutil.which("git") is None:
        pytest.skip("git недоступний")
    names = [p.relative_to(REPO_ROOT).as_posix() for p in ASSET_FILES]
    assert len(names) > 50
    done = subprocess.run(["git", "check-ignore", "--no-index", "--", *names], cwd=REPO_ROOT,
                          capture_output=True, text=True, check=False)
    if done.returncode == 128:
        pytest.skip(f"git check-ignore: {done.stderr.strip()}")
    assert done.returncode == 1, f"git ігнорує: {done.stdout.split()}"


def test_колесо_не_виключає_assets() -> None:
    hatch = PYPROJECT.get("tool", {}).get("hatch", {}).get("build", {})
    patterns = [*hatch.get("exclude", []), *hatch.get("targets", {}).get("wheel", {}).get("exclude", [])]
    paths = [p.relative_to(BACKEND_DIR).as_posix() for p in ASSET_FILES]
    for pattern in patterns:
        assert "assets" not in pattern, pattern
        assert not [p for p in paths if fnmatch.fnmatch(p, pattern.strip("/"))], pattern


def test_походження_ресурсів_збігається_зі_скриптом_збірки() -> None:
    """Версії й хеші в icons.json і calibri-metrics.json — ті, що закріплено в скрипті."""
    build = script("build_export_assets")
    pairs = [("icons/icons.json", build.TABLER), ("fonts/calibri-metrics.json", build.CARLITO)]
    for name, pinned in pairs:
        source = json.loads(read(ASSET_DIR / name))["source"]
        assert pinned.items() <= source.items(), name


# ------------------------------------------------------------- рисунки слайдів
EXPORT_DIR = BACKEND_DIR / "app" / "export"
HEAVY = {"pptx", "PIL", "pypdfium2"}


def _imports(path: Path, *, eager: bool) -> set[str]:
    """Імпортовані модулі файлу. `eager` — лише ті, що виконуються під час імпорту модуля:
    без тіл функцій, без `if __name__ == "__main__"` і без тіла `if TYPE_CHECKING` (його `else` —
    виконується, тож рахується)."""
    names: set[str] = set()

    def visit(nodes: Iterable[ast.AST]) -> None:
        for child in nodes:
            if eager and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if eager and isinstance(child, ast.If) and "__main__" in ast.unparse(child.test):
                continue
            if eager and isinstance(child, ast.If) and ast.unparse(child.test) == "TYPE_CHECKING":
                visit(child.orelse)
                continue
            if isinstance(child, ast.Import):
                names.update(alias.name for alias in child.names)
            elif isinstance(child, ast.ImportFrom) and child.module and not child.level:
                names.add(child.module)
            visit(ast.iter_child_nodes(child))

    visit(ast.parse(read(path)).body)
    return names


def test_пропуск_type_checking_не_ховає_справжнього_імпорту(tmp_path: Path) -> None:
    """Негативний (R4-4): `if TYPE_CHECKING` пропускається лише тілом; важкий імпорт на рівні модуля,
    в `else` чи під іншою умовою перевірка й далі бачить."""
    module = tmp_path / "probe.py"
    module.write_text(
        "from typing import TYPE_CHECKING\n"
        "import pptx\n"
        "if TYPE_CHECKING:\n"
        "    import PIL\n"
        "else:\n"
        "    import pypdfium2\n"
        "if TYPE_CHECKING or True:\n"
        "    import lxml\n"
        "def later() -> None:\n"
        "    import docx\n",
        encoding="utf-8",
    )
    eager = _imports(module, eager=True)
    assert {"pptx", "pypdfium2", "lxml"} <= eager
    assert not eager & {"PIL", "docx"}
    assert {"PIL", "docx"} <= _imports(module, eager=False)


def _roots(names: set[str]) -> set[str]:
    return {name.split(".")[0] for name in names}


def test_api_ніколи_не_імпортує_pdfium() -> None:
    """pdfium валить процес сегфолтом на зламаному PDF: рисунки дістає лише дочірній процес (A-8)."""
    assert not _roots(_imports(EXPORT_DIR / "figures.py", eager=False)) & {"pypdfium2", "PIL"}
    extract = EXPORT_DIR / "figure_extract.py"
    assert not _roots(_imports(extract, eager=True)) & HEAVY
    assert {"pypdfium2", "PIL"} <= _roots(_imports(extract, eager=False))
    importers = [p.name for p in EXPORT_DIR.glob("*.py") if "pypdfium2" in _roots(_imports(p, eager=False))]
    assert importers == ["figure_extract.py"]
    # Сам модуль запускається лише як `python -m`, ніхто в застосунку його не імпортує.
    app_dir = BACKEND_DIR / "app"
    assert not [p for p in app_dir.rglob("*.py") if "app.export.figure_extract" in _imports(p, eager=False)]


# Дочірній процес рисунків працює без `net_guard` (гард ставить лише API), тож обіцянку
# «матеріал не залишає комп'ютер» для нього тримає тільки код (A-8, крок 6).
_NETWORK = {"aiohttp", "ftplib", "http", "httpx", "requests", "smtplib", "socket", "ssl", "urllib",
            "urllib3", "websocket", "websockets"}


def test_дочірній_процес_рисунків_без_мережі() -> None:
    """Жодного мережевого модуля й жодного модуля застосунку (їхніх імпортів тест не бачив би):
    лише stdlib, pypdfium2, Pillow і blake3."""
    imported = _imports(EXPORT_DIR / "figure_extract.py", eager=False)
    assert not _roots(imported) & _NETWORK, imported
    assert _roots(imported) <= set(sys.stdlib_module_names) | {"pypdfium2", "PIL", "blake3"}, imported


@pytest.mark.parametrize("name", ["theme", "fit", "layout", "icons", "audit", "figures", "count", "shorten"])
def test_модулі_оформлення_без_важких_імпортів_на_рівні_модуля(name: str) -> None:
    eager = _imports(EXPORT_DIR / f"{name}.py", eager=True)
    assert not _roots(eager) & HEAVY, eager
    assert not [m for m in eager if m.startswith("app.ingestion")], eager


def test_скорочення_в_чаті_не_тягне_рендерер_на_рівні_модуля() -> None:
    """`document_fit` імпортує чат; рендерер і збереження — лише всередині функцій (TASK-20261213)."""
    eager = _imports(BACKEND_DIR / "app" / "api" / "document_fit.py", eager=True)
    assert not _roots(eager) & HEAVY, eager
    assert not [m for m in eager if m.startswith(("app.export.render", "app.export.store"))], eager
    # Чистий модуль скорочення не знає ні моделі, ні рендерера.
    pure = _imports(EXPORT_DIR / "shorten.py", eager=False)
    forbidden = ("app.generation", "app.export.render", "app.backends")
    assert not [m for m in pure if m.startswith(forbidden)], pure


# ---------------------------------------------------------------- прибирання
def test_прибираємо_кеш_байткоду_і_idle(tmp_path: Path) -> None:
    assert runtime.is_prunable(tmp_path / "__pycache__")
    assert runtime.is_prunable(tmp_path / "idlelib")
    (tmp_path / "x.pyc").write_bytes(b"")
    assert runtime.is_prunable(tmp_path / "x.pyc")


def test_тести_вирізаються_лише_зі_stdlib(tmp_path: Path) -> None:
    stdlib = tmp_path / "lib" / "python3.12"
    site = stdlib / "site-packages" / "numpy"
    site.mkdir(parents=True)
    (stdlib / "test").mkdir(parents=True, exist_ok=True)
    (site / "tests").mkdir()

    assert runtime.is_prunable(stdlib / "test", stdlib_root=stdlib)
    # У site-packages `tests` бувають частиною публічного API пакета.
    assert not runtime.is_prunable(site / "tests", stdlib_root=stdlib)


def test_prune_звільняє_місце(tmp_path: Path) -> None:
    cache = tmp_path / "lib" / "python3.12" / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "a.cpython-312.pyc").write_bytes(b"x" * 1024)
    freed = runtime.prune(tmp_path)
    assert freed >= 1024
    assert not cache.exists()


def test_пошук_кореня_stdlib(tmp_path: Path) -> None:
    (tmp_path / "lib" / "python3.12").mkdir(parents=True)
    assert runtime.find_stdlib_root(tmp_path) == tmp_path / "lib" / "python3.12"
    assert runtime.find_stdlib_root(tmp_path / "порожньо") is None


# -------------------------------------------------------------------- macOS
OTOOL_SAMPLE = """/rt/bin/python3.12:
\t/install/lib/libpython3.12.dylib (compatibility version 3.12.0, current version 3.12.0)
\t@rpath/libssl.3.dylib (compatibility version 3.0.0, current version 3.0.0)
\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1345.0.0)
"""


def test_розбір_otool() -> None:
    paths = runtime.parse_otool_load_paths(OTOOL_SAMPLE)
    assert paths == [
        "/install/lib/libpython3.12.dylib",
        "@rpath/libssl.3.dylib",
        "/usr/lib/libSystem.B.dylib",
    ]


def test_релокації_потребує_лише_абсолютний_нессистемний_шлях() -> None:
    # Саме він ламається після перенесення в Asistent.app/Contents/Resources.
    assert runtime.needs_relocation("/install/lib/libpython3.12.dylib")
    # Системні бібліотеки справді лежать за абсолютними шляхами.
    assert not runtime.needs_relocation("/usr/lib/libSystem.B.dylib")
    assert not runtime.needs_relocation("/System/Library/Frameworks/CoreFoundation")
    assert not runtime.needs_relocation("@rpath/libssl.3.dylib")
    assert not runtime.needs_relocation("@executable_path/../lib/libpython3.12.dylib")


def test_індекс_бібліотек_віддає_найближчу_до_кореня(tmp_path: Path) -> None:
    shallow = tmp_path / "lib" / "libssl.3.dylib"
    deep = tmp_path / "lib" / "python3.12" / "site-packages" / "w" / "libssl.3.dylib"
    for path in (shallow, deep):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    # Копія з колеса не має перемагати системну бібліотеку рантайму.
    assert runtime.library_index(tmp_path)["libssl.3.dylib"] == shallow


def test_переписаний_шлях_рахується_від_самого_бінарника(tmp_path: Path) -> None:
    """`@loader_path`, бо `@executable_path` залежить від того, ХТО вантажить.

    Стара арифметика (`'../' * (глибина - 1)` від `@executable_path`) була
    правильною лише для глибини 2. Для `bin/python3` і `lib/libpython3.12.dylib`
    — тобто для двох файлів, заради яких функція й існує, — вона давала
    `@executable_path/lib/…`, тобто `runtime/bin/lib/…`, шлях у порожнечу.
    """
    lib = tmp_path / "lib" / "libpython3.12.dylib"
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"")
    index = runtime.library_index(tmp_path)
    absolute = "/install/lib/libpython3.12.dylib"

    # Інтерпретатор: runtime/bin/python3 → ../lib/libpython3.12.dylib
    assert runtime.relocated_load_path(absolute, tmp_path / "bin" / "python3", index, tmp_path) == (
        "@loader_path/../lib/libpython3.12.dylib"
    )
    # Сусід у тій самій теці — без жодного `..`.
    assert runtime.relocated_load_path(absolute, lib.parent / "libssl.3.dylib", index, tmp_path) == (
        "@loader_path/libpython3.12.dylib"
    )
    # Модуль, закопаний у site-packages.
    deep = tmp_path / "lib" / "python3.12" / "site-packages" / "numpy" / "core.so"
    assert runtime.relocated_load_path(absolute, deep, index, tmp_path) == (
        "@loader_path/../../../libpython3.12.dylib"
    )


def test_невідома_бібліотека_шукається_в_lib(tmp_path: Path) -> None:
    # Нічого не знайшли — лишається єдине розумне припущення, `runtime/lib`.
    assert runtime.relocated_load_path(
        "/nowhere/libfoo.dylib", tmp_path / "bin" / "python3", {}, tmp_path
    ) == "@loader_path/../lib/libfoo.dylib"


def test_фікс_install_names_ігнорується_поза_macos(tmp_path: Path) -> None:
    import platform

    if platform.system() != "Darwin":
        assert runtime.fix_macos_install_names(tmp_path) == 0


# -------------------------------------------------------------------- бюджет
def test_бюджет_ловить_роздутий_артефакт(tmp_path: Path, capsys) -> None:
    big = tmp_path / "runtime"
    big.mkdir()
    (big / "torch_cuda.so").write_bytes(b"0" * (3 * 1024 * 1024))

    assert budget.main([str(big), "--max-mb", "10"]) == 0
    assert budget.main([str(big), "--max-mb", "1"]) == 1
    assert "torch" in capsys.readouterr().err


def test_бюджет_рантайму_консервативний() -> None:
    # CPU-torch — ~124 МБ (win) / ~127 МБ (macOS arm64). Бюджет мусить лишати
    # місце для нього і не лишати — для CUDA-варіанта в кілька гігабайтів.
    assert 800 <= runtime.DEFAULT_MAX_MB <= 2000
    assert runtime.DEFAULT_MAX_MB_NO_WORKER < runtime.DEFAULT_MAX_MB


def test_розмір_каталогу_рахує_лише_файли(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a").write_bytes(b"x" * 10)
    assert runtime.dir_size(tmp_path) == 10
    assert budget.size_of(tmp_path) == 10
    assert runtime.human(10) == "10.0 Б"
