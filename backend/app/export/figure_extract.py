"""Рисунки з процитованих сторінок PDF — у дочірньому процесі (A-8).

Запуск: `python -X utf8 -m app.export.figure_extract`; завдання — JSON на stdin:
`{"cache_dir", "limits": {...}, "docs": [{"pdf", "document_id", "sha16", "pages": [...], "attempt",
"open_attempt"}]}`.
Вихід — лише файли кешу, код виходу 0:
`<cache_dir>/figures/<document_id>/<sha16>/p<page>.json` = `{"images": [{"key", "w", "h", "file"}]}`
і поруч `p<page>-<n>.png|jpg`. Порожній список — на сторінці рисунка немає (теж кеш).

Чому окремий процес: некоректний PDF валить pdfium не винятком, а сегфолтом, а потік,
що застряг у C-виклику, не перервати (`app/worker.py`). Тут збій коштує рисунків
одного завантаження, а API живе далі. pypdfium2 і Pillow імпортуються лише у функціях:
це єдиний модуль поза воркером, що їх торкається, і API його не імпортує.

Маркер із номером спроби стоїть лише навколо ризикованого виклику pdfium: відкриття
документа (`document.inprogress`), метаданих сторінки й растрів сторінки (`p<page>.inprogress`).
Маркер, що лишився, — місце, де процес упав: `figures.prepare` пробує його ще раз окремим
процесом, а після другої спроби більше не чіпає (R3-3). Сторінки, до яких процес не дійшов,
маркера не мають і наступного разу йдуть звичайним завданням (PK-C-1).

Пороги фільтрів — лише з `limits` завдання (`theme.FIGURE_LIMITS`), своїх тут немає.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path
from typing import Any

_MEGA = 1_000_000
_OPENING = "document.inprogress"   # маркер відкриття документа; ту саму назву читає `figures`
_names = itertools.count(1)


def main() -> int:
    job = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    run(job)
    return 0


def run(job: dict[str, Any]) -> None:
    """Пройти сторінки завдання: спершу метадані (без растрів), потім растри кращих."""
    import pypdfium2 as pdfium

    cache = Path(job["cache_dir"]) / "figures"
    limits: dict[str, float] = job["limits"]
    opened: list[Any] = []
    pending: list[tuple[Path, int, list[tuple[Any, tuple[int, ...]]], bytes]] = []
    try:
        for doc in job["docs"]:
            folder = cache / doc["document_id"] / doc["sha16"]
            folder.mkdir(parents=True, exist_ok=True)
            attempt = str(doc.get("attempt", 1)).encode()
            opening = folder / _OPENING
            _write(opening, str(doc.get("open_attempt", 1)).encode())
            try:
                pdf = pdfium.PdfDocument(doc["pdf"])
            except Exception:  # зламаний чи зашифрований файл: рисунків із нього немає
                for number in doc["pages"]:
                    _done(folder, number, [], failed=True)
                opening.unlink(missing_ok=True)
                continue
            opening.unlink(missing_ok=True)
            opened.append(pdf)
            for number in doc["pages"]:
                _write(_marker(folder, number), attempt)
                found = _candidates(pdf, number, limits) if 1 <= number <= len(pdf) else []
                if found:
                    _marker(folder, number).unlink(missing_ok=True)
                    pending.append((folder, number, found, attempt))
                else:
                    _done(folder, number, [])
        _render(pending, limits)
    finally:
        for pdf in reversed(opened):
            pdf.close()


def _candidates(pdf: Any, number: int, limits: dict[str, float]) -> list[tuple[Any, tuple[int, ...]]]:
    """Зображення сторінки, що пройшли дешеві фільтри метаданих, і їхній ключ логотипа.

    Скан (зображення вкривають понад `scan_share` сторінки) — порожній список.
    """
    import pypdfium2.raw as raw

    page = pdf[number - 1]
    width, height = page.get_size()
    area = width * height or 1
    objects = list(page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE], max_depth=3))
    shares = []
    for obj in objects:
        left, bottom, right, top = obj.get_bounds()
        shares.append((right - left) * (top - bottom) / area)
    if sum(shares) > limits["scan_share"]:
        return []
    found = []
    for obj, share in zip(objects, shares, strict=True):
        if not limits["min_area_share"] <= share <= limits["max_area_share"]:
            continue
        try:
            px_w, px_h = obj.get_px_size()
        except Exception:  # зображення без розмірів пропускаємо
            continue
        short, long = sorted((px_w, px_h))
        if short < limits["min_short_px"] or long > limits["max_aspect"] * short:
            continue
        if px_w * px_h > limits["max_megapixels"] * _MEGA:
            continue
        key = (px_w, px_h, *(round(v) for v in obj.get_bounds()))
        found.append((obj, key))
    return found


def _render(pending: list[tuple[Path, int, list[tuple[Any, tuple[int, ...]]], bytes]],
            limits: dict[str, float]) -> None:
    """Растри лише для кандидатів, що не повторюються як логотип, — не більше `bitmaps` на завдання.

    Сторінка, до якої бюджет не дійшов, лишається без кешу (без маркера): її візьме наступне завантаження.
    """
    seen: dict[tuple[int, ...], set[tuple[Path, int]]] = {}
    for folder, number, found, _ in pending:
        for _, key in found:
            seen.setdefault(key, set()).add((folder, number))
    budget = int(limits["bitmaps"])
    for folder, number, found, attempt in pending:
        survivors = [obj for obj, key in found if len(seen[key]) < limits["logo_pages"]]
        if survivors and budget <= 0:
            continue
        if survivors:
            _write(_marker(folder, number), attempt)       # растр — знову виклик pdfium
        kept: list[dict[str, Any]] = []
        for obj in survivors[:budget]:
            budget -= 1
            saved = _save(folder, number, len(kept) + 1, obj, limits)
            if saved is not None:
                kept.append(saved)
        _done(folder, number, kept)


def _save(folder: Path, number: int, index: int, obj: Any, limits: dict[str, float]) -> dict[str, Any] | None:
    """Растр зображення: не однотонний, зменшений, PNG для малої палітри, інакше JPEG."""
    import io

    from blake3 import blake3
    from PIL import ImageStat

    image = obj.get_bitmap(render=True).to_pil()
    image = image.convert("RGB") if image.mode not in ("RGB", "L") else image
    side = int(limits["max_long_px"])
    image.thumbnail((side, side))
    if ImageStat.Stat(image.convert("L")).stddev[0] < limits["min_stddev"]:
        return None
    buffer = io.BytesIO()
    if image.getcolors(maxcolors=int(limits["png_colors"])) is not None:
        suffix = "png"
        image.save(buffer, format="PNG", optimize=True)
    else:
        suffix = "jpg"
        image.save(buffer, format="JPEG", quality=int(limits["jpeg_quality"]))
    data = buffer.getvalue()
    name = f"p{number}-{index}.{suffix}"
    _write(folder / name, data)
    return {"key": blake3(data).hexdigest(), "w": image.width, "h": image.height, "file": name}


def _marker(folder: Path, number: int) -> Path:
    return folder / f"p{number}.inprogress"


def _done(folder: Path, number: int, images: list[dict[str, Any]], *, failed: bool = False) -> None:
    payload: dict[str, Any] = {"images": images}
    if failed:
        payload["failed"] = True
    _write(folder / f"p{number}.json", json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    _marker(folder, number).unlink(missing_ok=True)


def _write(target: Path, data: bytes) -> None:
    """Запис через тимчасовий файл і `os.replace`: читач бачить або старий файл, або новий.

    Інший процес уже поставив той самий файл (Windows не дає замінити відкритий) — це успіх.
    """
    tmp = target.with_name(f"{target.name}-{os.getpid()}-{next(_names)}.tmp")
    tmp.write_bytes(data)
    try:
        os.replace(tmp, target)
    except PermissionError:
        tmp.unlink(missing_ok=True)
        if not target.exists():
            raise


if __name__ == "__main__":
    raise SystemExit(main())
