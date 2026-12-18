"""Вимірювання тексту для слайдів: таблиця ширин Calibri і модель абзацу.

Від цих чисел залежить, чи вилізе текст за край слайда в PowerPoint, тож тут
перевіряється і сама таблиця (кирилиця, ʼ, №), і те, що модель висоти рамки —
рівно та формула, яку рендерер записує в абзаци (відступ рівня, spcAft, поля).
"""

from __future__ import annotations

import json
from importlib import resources

import pytest

from app.export import fit
from app.export.theme import THEME

GEO = THEME.geometry


def _table() -> dict:
    path = resources.files("app.export").joinpath("assets/fonts/calibri-metrics.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_широкі_літери_ширші_за_вузькі_а_жирний_не_вужчий() -> None:
    assert fit.text_width_pt("Ш", 18) > fit.text_width_pt("і", 18) > 0
    sample = "Визначення координат вогневої позиції"
    assert fit.text_width_pt(sample, 18, bold=True) >= fit.text_width_pt(sample, 18)
    # Ширина лінійна за кеглем.
    assert fit.text_width_pt(sample, 36) == pytest.approx(2 * fit.text_width_pt(sample, 18))


def test_таблиця_має_кожну_українську_літеру_апостроф_і_номер() -> None:
    table = _table()
    assert table["units_per_em"] == 2048
    letters = [chr(cp) for cp in range(0x0410, 0x0450)] + list("ҐґЄєІіЇї")
    for weight in ("regular", "bold"):
        missing = [ch for ch in [*letters, "ʼ", "№", "«", "»", "—", "–"] if ch not in table[weight]]
        assert not missing, (weight, missing)


def test_невідомий_символ_міряється_найширшою_літерою() -> None:
    # ☰ немає в Carlito: PowerPoint малює його підміною шрифту, тож міряємо із запасом.
    widest = max(fit.text_width_pt(ch, 12) for ch in "ЩШЖЮMW")
    assert fit.text_width_pt("☰", 12) >= widest


def test_перенос_зберігає_кожне_слово_в_порядку() -> None:
    text = ("Ставить завдання оператору-топогеодезисту й визначає основний напрямок стрільби [1]. "
            "Контролює рух командирської машини за навігаційною апаратурою")
    lines = fit.wrap(text, 18, 4.0)
    assert len(lines) > 2
    assert " ".join(lines).split() == text.split()
    assert all(fit.text_width_pt(line, 18) <= 4.0 * 72 + 1e-6 for line in lines)


def test_нерозривний_пробіл_не_розриває_число_й_одиницю() -> None:
    lines = fit.wrap("Дальність стрільби до 15 км", 18, 2.0)
    assert any("15 км" in line for line in lines)


def test_задовге_слово_ріжеться_посимвольно() -> None:
    lines = fit.wrap("Надзвичайнодовгесловобезпробілів", 18, 1.0)
    assert len(lines) > 1 and "".join(lines) == "Надзвичайнодовгесловобезпробілів"


def test_висота_рамки_дорівнює_формулі_з_відступами_рівнів_spcaft_і_полями() -> None:
    """AL-P-2: та сама модель, що в рендерері — рівень 1 на щабель нижче, spcAft без останнього."""
    paragraphs = [("Перший пункт", 0), ("підпункт", 1), ("Другий пункт", 0),
                  ("ще підпункт", 1), ("Третій", 0), ("Четвертий", 0)]
    width, size, after = 6.0, 21, GEO.space_after_body
    expected = 2 * GEO.inset_y - after / 72
    for text, level in paragraphs:
        own = size if level == 0 else 20
        usable = (width - 2 * GEO.inset_x - GEO.mar_l[level]) * GEO.width_factor
        lines = len(fit.wrap(text, own, usable))
        expected += lines * GEO.line_factor * own / 72 + after / 72
    assert fit.block_height_in(paragraphs, size, width, space_after_pt=after) == pytest.approx(expected)


def test_абзац_може_мати_власну_жирність() -> None:
    """Підзаголовок серед звичайних тез міряється жирним, решта — ні."""
    text = "Обов'язки старшого офіцера батареї під час заняття вогневої позиції"
    width, size = 4.0, 18
    regular = fit.block_height_in([(text, None)], size, width, space_after_pt=0)
    bold = fit.block_height_in([(text, None)], size, width, bold=True, space_after_pt=0)
    assert fit.block_height_in([(text, None, True)], size, width, space_after_pt=0) == pytest.approx(bold)
    assert fit.block_height_in([(text, None, False)], size, width, bold=True,
                               space_after_pt=0) == pytest.approx(regular)
    assert bold >= regular


def test_абзац_без_маркера_не_втрачає_ширину_на_відступ() -> None:
    """AL-P-18: заголовки, картки, вікторина — без marL, тож і вимірюються без нього."""
    assert fit.usable_width_in(5.0, None) > fit.usable_width_in(5.0, 0) > fit.usable_width_in(5.0, 1)
    assert fit.usable_width_in(5.0, None) == pytest.approx((5.0 - 2 * GEO.inset_x) * GEO.width_factor)


def test_кегль_найбільший_що_вміщується_або_none() -> None:
    paragraphs = [(f"Теза номер {i} про порядок дій обслуги на вогневій позиції [1].", 0) for i in range(5)]
    scale = THEME.type.body
    size = fit.fit_size(paragraphs, scale, 7.5, 4.8, space_after_pt=GEO.space_after_body)
    assert size == scale[0]
    tight = fit.block_height_in(paragraphs, scale[-1], 7.5, space_after_pt=GEO.space_after_body)
    assert fit.fit_size(paragraphs, scale, 7.5, tight, space_after_pt=GEO.space_after_body) == scale[-1]
    assert fit.fit_size(paragraphs, scale, 7.5, tight - 0.05, space_after_pt=GEO.space_after_body) is None
    # Межа рядків: заголовок у два рядки.
    title = [("Обов'язки номерів обслуги гаубиці під час підготовки та ведення її вогню", None)]
    assert fit.fit_size(title, THEME.type.title, GEO.title_w, 10.0, bold=True, max_lines=2,
                        space_after_pt=0) in THEME.type.title


@pytest.mark.parametrize(
    ("weights", "capacity", "max_items", "expected"),
    [
        ([1.0] * 14, 100.0, 6, [5, 5, 4]),          # 14 тез по 6 на слайд
        ([1.0] * 5, 100.0, 3, [3, 2]),              # 5 питань по 3
        ([1.0] * 6, 3.0, 6, [3, 3]),                # межа висоти
        ([1.0, 5.0, 1.0], 2.0, 6, [1, 1, 1]),       # важкий пункт — окремо
        ([], 1.0, 6, []),
    ],
)
def test_рівні_частини(weights, capacity, max_items, expected) -> None:
    chunks = fit.balanced_chunks(weights, capacity, max_items)
    assert [len(c) for c in chunks] == expected
    assert [i for c in chunks for i in c] == list(range(len(weights)))


def test_рівні_частини_за_вагою_коли_рівні_за_кількістю_не_влазять() -> None:
    weights = [3.0, 3.0, 1.0, 1.0, 1.0, 1.0]
    chunks = fit.balanced_chunks(weights, 6.0, 6)
    assert all(sum(weights[i] for i in c) <= 6.0 for c in chunks)
    assert len(chunks) == 2


def test_легкий_хвіст_поступається_рівній_вазі() -> None:
    """R3-10: частин стільки ж (дві), але найлегша з них важча — 0.60 / 0.45 замість 0.90 / 0.15,
    який дав би поділ порівну за кількістю пунктів."""
    weights = [0.3, 0.3, 0.3, 0.05, 0.05, 0.05]
    by_count = [[0, 1, 2], [3, 4, 5]]
    assert [round(sum(weights[i] for i in c), 2) for c in by_count] == [0.9, 0.15]   # хвіст, що був
    chunks = fit.balanced_chunks(weights, 1.0, 6)
    assert chunks == [[0, 1], [2, 3, 4, 5]]
    assert [round(sum(weights[i] for i in c), 2) for c in chunks] == [0.6, 0.45]


def test_нічия_за_рівною_кількістю() -> None:
    """Однакова найлегша частина — лишається поділ порівну за кількістю (14 по 6 → 5/5/4)."""
    assert [len(c) for c in fit.balanced_chunks([0.23, 0.23, 0.3, 0.23, 0.23], 1.0, 6)] == [3, 2]


def test_поділ_за_вагою_не_перевищує_ліміт_пунктів_на_слайд() -> None:
    """Поділ за вагою не дає слайда з більшою за `max_items` кількістю пунктів (R3-10): ліміт
    діє й тоді, коли обирається поділ порівну ваги, а не порівну пунктів."""
    import random

    rng = random.Random(7)
    for _ in range(3000):
        weights = [rng.choice([0.1, 0.2, 0.5, 1.0, 1.5]) for _ in range(rng.randint(2, 16))]
        max_items = rng.choice([3, 4, 6])
        chunks = fit.balanced_chunks(weights, rng.choice([1.0, 1.5, 2.0, 3.0]), max_items)
        assert sorted(i for chunk in chunks for i in chunk) == list(range(len(weights)))
        assert all(len(chunk) <= max_items for chunk in chunks), (weights, max_items, chunks)


def test_щільний_кегль_лишається_вісімнадцятим_нижче_нижнього_щабля() -> None:
    """R3-10 / G0: щільний крок — 18 pt, строго нижче нижнього щабля шкали тіла."""
    assert THEME.type.body_dense == 18 < THEME.type.body[-1]
