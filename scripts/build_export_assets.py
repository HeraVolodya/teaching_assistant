#!/usr/bin/env python3
"""Ассети слайдів: значки Tabler і таблиця ширин літер Carlito.

Скрипт **машини розробника**. Застосунок його не імпортує, у постачанні його
немає, і саме тому лише тут є мережевий код: два архіви з npm registry, кожен
звірений із закріпленим хешем `integrity`. Повторний запуск працює офлайн із
теки `--downloads`.

Що він пише в `backend/app/export/assets/` (результат комітиться):
  * `icons/<назва>.png` — альфа-маски 256×256 (режим L) значків із каталогу
    `icons/icons.json`. Колір їм дає Pillow уже в застосунку, тож одна маска
    служить і на темному, і на світлому слайді;
  * `icons/LICENSE-tabler-icons.txt` — ліцензія MIT дослівно;
  * `fonts/calibri-metrics.json` — ширини гліфів Carlito (OFL), метрично
    сумісного з Calibri. Сам шрифт не постачається: у колоді прописано Calibri,
    а таблиця лише передбачає, скільки місця PowerPoint віддасть тексту;
  * `fonts/OFL-carlito.txt` — ліцензія OFL дослівно, `fonts/README.txt`.

У `icons.json` скрипт переписує ЛИШЕ ключ `source`; каталог значків пишеться
руками. Версії й хеші пакетів живуть тільки тут (`TABLER`, `CARLITO`), а тест
звіряє з ними блоки `source` обох JSON.

Запуск (з кореня репозиторію; інструменти — в ефемерному середовищі uv):
    uv run --no-project --python 3.12 --with resvg-py==0.5.0 --with pillow==12.3.0 \\
        --with fonttools==4.69.1 python scripts/build_export_assets.py --downloads <тека кешу>
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import importlib.metadata
import io
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

TABLER = {
    "package": "@tabler/icons",
    "version": "3.56.0",
    "license": "MIT",
    "integrity": (
        "sha512-kQ5lou/qy7PxE6DekLxGWC/DV9F2OXEwDBQ/RhSc7NbB/XvZijZBLFGLHvPJRcKabqjKgCkR3VhbasZe1eaM9w=="
    ),
}
CARLITO = {
    "package": "@fontsource/carlito",
    "version": "5.3.1",
    "license": "OFL-1.1",
    "integrity": (
        "sha512-mKfNBvuexGg2pQ67sQQf5TdlIk3K9+MoVh/p/6Rnp8h28tl/C/0FO8nDbfTEWRPnXy3wWXYZ2RTTgmZ4L/I4mQ=="
    ),
}
ICON_PX = 256

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS = REPO_ROOT / "backend" / "app" / "export" / "assets"
REGISTRY = "https://registry.npmjs.org"

# Підмножини fontsource у порядку пошуку: ширина береться з першої, чий cmap
# має символ. Перелік звіряється з `unicode.json` самого пакета.
SUBSETS = ("latin", "latin-ext", "cyrillic", "cyrillic-ext", "greek")
REQUIRED_SUBSETS = ("latin", "cyrillic")
WEIGHTS = {"regular": 400, "bold": 700}

# Кодові точки таблиці ширин: ASCII, Latin-1, ʼ, наголос, грецька, кирилиця,
# пунктуація (тире, лапки, пробіли), №, стрілки, мінус, ≤ ≥, геометричні фігури, ☰.
WANTED = (
    (0x0020, 0x007E), (0x00A0, 0x00FF), (0x02BC, 0x02BC), (0x0301, 0x0301),
    (0x0370, 0x03FF), (0x0400, 0x045F), (0x0490, 0x0491),
    (0x2000, 0x200B), (0x2010, 0x2027), (0x202F, 0x202F), (0x2030, 0x203A),
    (0x2116, 0x2116), (0x2190, 0x2193), (0x2212, 0x2212), (0x2264, 0x2265),
    (0x25A0, 0x25CF), (0x2630, 0x2630),
)
# Без цих символів вимірювання українського тексту брехало б: скрипт падає.
REQUIRED_CHARS = (
    [chr(cp) for cp in range(0x0410, 0x0450)] + list("ҐґЄєІіЇїʼ№«»—–") + list("0123456789")
)


def tarball_url(spec: dict[str, str]) -> str:
    name = spec["package"].rsplit("/", 1)[-1]
    return f"{REGISTRY}/{spec['package']}/-/{name}-{spec['version']}.tgz"


def integrity_ok(data: bytes, integrity: str) -> bool:
    algorithm, _, expected = integrity.partition("-")
    return base64.b64encode(hashlib.new(algorithm, data).digest()).decode() == expected


def fetch(spec: dict[str, str], downloads: Path) -> Path:
    """Архів пакета з кешу або з npm registry — лише зі збіжним хешем."""
    target = downloads / tarball_url(spec).rsplit("/", 1)[-1]
    if target.exists() and integrity_ok(target.read_bytes(), spec["integrity"]):
        return target
    url = tarball_url(spec)
    print(f"завантажую {url}")
    # Адреса складена з констант модуля: лише https://registry.npmjs.org.
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    if not integrity_ok(data, spec["integrity"]):
        raise SystemExit(f"{spec['package']}@{spec['version']}: хеш не збігся з integrity — відмовляюсь")
    downloads.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


def extract(archive: Path, members: set[str], dest: Path) -> Path:
    """Розпакувати лише перелічені файли (фільтр `data`: без посилань і абсолютних шляхів)."""
    with tarfile.open(archive, "r:gz") as tar:
        chosen = [m for m in tar.getmembers() if m.isfile() and m.name in members]
        missing = members - {m.name for m in chosen}
        if missing:
            raise SystemExit(f"{archive.name}: немає файлів {sorted(missing)}")
        tar.extractall(dest, members=chosen, filter="data")
    return dest


def _tool_version(distribution: str) -> str:
    return importlib.metadata.version(distribution)


# ------------------------------------------------------------------- значки
def catalog_names(catalog: dict) -> list[str]:
    names = [icon["name"] for icon in catalog["icons"]]
    names += list(catalog["fallback"]) + list(catalog["roles"].values())
    return list(dict.fromkeys(names))


def dump_catalog(catalog: dict) -> str:
    """Стабільний вигляд `icons.json`: один значок — один рядок, щоб диф був читабельним."""
    def one(value: object) -> str:
        return json.dumps(value, ensure_ascii=False)

    icons = ",\n".join(f"    {one(icon)}" for icon in catalog["icons"])
    return (
        "{\n"
        f'  "source": {one(catalog["source"])},\n'
        f'  "fallback": {one(catalog["fallback"])},\n'
        f'  "roles": {one(catalog["roles"])},\n'
        f'  "icons": [\n{icons}\n  ]\n'
        "}\n"
    )


def build_icons(downloads: Path) -> None:
    import resvg_py
    from PIL import Image

    catalog_path = ASSETS / "icons" / "icons.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    names = catalog_names(catalog)
    svg_paths = {f"package/icons/outline/{name}.svg" for name in names}
    root = extract(fetch(TABLER, downloads), svg_paths | {"package/LICENSE"},
                   downloads / f"tabler-icons-{TABLER['version']}")
    out_dir = ASSETS / "icons"
    for name in names:
        svg = (root / "package" / "icons" / "outline" / f"{name}.svg").read_text(encoding="utf-8")
        svg = svg.replace("currentColor", "#000")
        png = bytes(resvg_py.svg_to_bytes(svg_string=svg, width=ICON_PX, height=ICON_PX))
        image = Image.open(io.BytesIO(png)).convert("RGBA")
        if image.size != (ICON_PX, ICON_PX):
            raise SystemExit(f"{name}: розмір {image.size}, очікувано {ICON_PX}")
        image.getchannel("A").save(out_dir / f"{name}.png", optimize=True)
    shutil.copyfile(root / "package" / "LICENSE", out_dir / "LICENSE-tabler-icons.txt")
    catalog["source"] = {
        **TABLER,
        "rasterizer": f"resvg-py {_tool_version('resvg-py')}",
        "pillow": _tool_version("pillow"),
        "px": ICON_PX,
    }
    catalog_path.write_text(dump_catalog(catalog), encoding="utf-8", newline="\n")
    print(f"значки: {len(names)} PNG у {out_dir}")


# -------------------------------------------------------------------- метрики
def wanted_code_points() -> list[int]:
    return [cp for start, end in WANTED for cp in range(start, end + 1)]


def build_metrics(downloads: Path) -> None:
    from fontTools.ttLib import TTFont

    archive = fetch(CARLITO, downloads)
    dest = downloads / f"carlito-{CARLITO['version']}"
    extract(archive, {"package/unicode.json", "package/LICENSE"}, dest)
    declared = json.loads((dest / "package" / "unicode.json").read_text(encoding="utf-8"))
    subsets = [s for s in SUBSETS if s in declared]
    for subset in SUBSETS:
        if subset not in declared:
            if subset in REQUIRED_SUBSETS:
                raise SystemExit(f"у пакеті немає обов'язкової підмножини {subset}")
            print(f"підмножини {subset} у пакеті немає — пропускаю")
    with tarfile.open(archive, "r:gz") as tar:
        present = {m.name for m in tar.getmembers()}
    files = {
        (subset, weight): f"package/files/carlito-{subset}-{weight}-normal.woff"
        for subset in subsets for weight in WEIGHTS.values()
    }
    for (subset, weight), member in list(files.items()):
        if member not in present:
            if subset in REQUIRED_SUBSETS:
                raise SystemExit(f"немає файлу {member}")
            print(f"файлу {member} немає — пропускаю")
            del files[(subset, weight)]
    extract(archive, set(files.values()), dest)

    units: set[int] = set()
    tables: dict[str, dict[str, int]] = {}
    for key, weight in WEIGHTS.items():
        fonts = []
        for subset in subsets:
            if (subset, weight) not in files:
                continue
            font = TTFont(dest / files[(subset, weight)])
            units.add(font["head"].unitsPerEm)
            fonts.append((font.getBestCmap(), font["hmtx"]))
        widths: dict[str, int] = {}
        for cp in wanted_code_points():
            for cmap, hmtx in fonts:
                glyph = cmap.get(cp)
                if glyph is not None:
                    widths[chr(cp)] = hmtx[glyph][0]
                    break
        missing = [ch for ch in REQUIRED_CHARS if ch not in widths]
        if missing:
            raise SystemExit(f"{key}: у таблиці немає {''.join(missing)!r} — вимірювання брехало б")
        tables[key] = widths
    if len(units) != 1:
        raise SystemExit(f"різні unitsPerEm у підмножинах: {sorted(units)}")

    fonts_dir = ASSETS / "fonts"
    fonts_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "source": {
            **CARLITO,
            "fonttools": _tool_version("fonttools"),
            "note": "advance widths derived from Carlito (metric-compatible with Calibri); not the font",
        },
        "units_per_em": units.pop(),
        "regular": tables["regular"],
        "bold": tables["bold"],
    }
    (fonts_dir / "calibri-metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=True, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n"
    )
    shutil.copyfile(dest / "package" / "LICENSE", fonts_dir / "OFL-carlito.txt")
    (fonts_dir / "README.txt").write_text(
        "calibri-metrics.json holds advance widths of Carlito 400/700 (SIL OFL 1.1, @fontsource/carlito"
        f" {CARLITO['version']}), a font metric-compatible with Calibri.\n"
        "They were read from the font's own cmap/hmtx tables at development time by"
        " scripts/build_export_assets.py; no font file is shipped.\n"
        "The decks name Calibri; the table only predicts how much room PowerPoint gives the text."
        " Licence: OFL-carlito.txt.\n",
        encoding="utf-8", newline="\n",
    )
    print(f"метрики: {len(tables['regular'])} символів, unitsPerEm {metrics['units_per_em']}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # Кирилиця у виводі не мусить валити скрипт у консолі cp1252.
        with contextlib.suppress(AttributeError, ValueError, OSError):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Зібрати значки й метрики шрифту для слайдів.")
    parser.add_argument("--downloads", type=Path, required=True, help="тека кешу архівів npm")
    args = parser.parse_args(argv)
    build_icons(args.downloads)
    build_metrics(args.downloads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
