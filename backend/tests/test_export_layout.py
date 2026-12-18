"""Вибір макета слайда: по випадку на правило, альтернативи сусідів, ланцюжок вміщення.

Плани слайдів тут зібрано вручну — такі, які `render_pptx._plan` робить з
Markdown: підзаголовок — пункт `**…**`, підпункт — з префіксом SUB.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from app.export import layout, theme
from app.export.fit import balanced_chunks
from app.export.layout import SUB, SlidePlan, candidates, choose, degrade, stat_of, term_definition

INTERACTIVE_CARDS = SlidePlan("Основні поняття", [
    "Бойова робота — дії на вогневій позиції [1]",
    "Вогнева позиція — ділянка місцевості [2]",
    "Найменший приціл — перелітання гребеня [1]",
], title_markers=[1])
INTERACTIVE_DUTIES = SlidePlan("Обов'язки СОБ", ["Приймає команди [1]", "Визначає координати [2]"])
THESES = [
    "Позиція обирається з урахуванням маскувальних властивостей місцевості [1].",
    "Під'їзні шляхи мають забезпечувати прихований рух техніки [2].",
    "Укриття для особового складу обладнуються в першу чергу [1].",
]
QUOTE = "> «" + "Вогнева позиція має забезпечувати виконання вогневих завдань, " * 4 + "»[1]"


def _plan(title: str, items: list[str], **kwargs) -> SlidePlan:
    return SlidePlan(title, list(items), **kwargs)


# --------------------------------------------------------------- правила
RANGES = (["Калібр", "Дальність, км"],
          [["122 мм", "15,3 [1]"], ["152 мм", "17,4 [1]"], ["155 мм", "24 [2]"], ["203 мм", "37,5 [2]"]])
RULES = [
    ("quiz", _plan("Питання для самоперевірки", [], quiz=[("Що таке ВП?", "Ділянка [1]")])),
    ("table_chart", _plan("Дальність стрільби гармат", [], table=RANGES)),
    ("table", _plan("Порівняння", [], table=(["Позиція", "Перевага"], [["Закрита", "Укрита [2]"]]))),
    ("quote", _plan("Вимоги статуту", [QUOTE])),
    ("steps_h", _plan("Порядок дій під час заняття позиції", [
        "Розвідка району [1]", "Вибір місць гармат [1]", "Обладнання укриттів [2]", "Маскування [2]"])),
    ("steps_v", _plan("Розгортання", [f"Дія номер {n} розрахунку [1]" for n in range(1, 8)], ordered=True)),
    ("stats", _plan("Можливості", ["Дальність до 15 км [2]", "Готовність за 2–3 хв [1]",
                                   "Влучання понад 90 % [1]"])),
    ("cards", INTERACTIVE_CARDS),
    ("two_column", _plan("Етапи заняття позиції", [
        "**Підготовка**", "Розвідка [1]", "Вибір місць гармат [1]",
        "**Заняття**", "Висування [2]", "Розгортання [2]"])),
    ("icon_rows", _plan("Вимоги до позиції", THESES)),
    ("bullets", _plan("Ознайомлення", ["Ознайомити з:", f"{SUB}напрямком стрільби [1]", "Доповісти [2]"])),
]
RULE = dict(RULES)


@pytest.mark.parametrize(("kind", "plan"), RULES, ids=[k for k, _ in RULES])
def test_кожне_правило_дає_свій_макет(kind: str, plan: SlidePlan) -> None:
    assert candidates(plan)[0] == kind
    assert choose(plan, previous=None) == kind


def test_обидва_розділи_interactive_не_числа() -> None:
    assert choose(INTERACTIVE_CARDS, previous=None) == "cards"
    assert choose(INTERACTIVE_DUTIES, previous="cards") == "icon_rows"
    for plan in (INTERACTIVE_CARDS, INTERACTIVE_DUTIES):
        assert "stats" not in candidates(plan)


def test_порядок_дій_з_чотирма_тезами_це_кроки_в_рядок() -> None:
    plan = _plan("Порядок дій під час обладнання позиції", [*THESES[:2], "Маскування [2]", "Доповідь [1]"])
    assert choose(plan, previous=None) == "steps_h"


def test_сім_нумерованих_кроків_ідуть_на_два_слайди_з_наскрізною_нумерацією() -> None:
    plan = _plan("Розгортання", [f"Дія номер {n} розрахунку [1]" for n in range(1, 8)], ordered=True)
    kind = choose(plan, previous=None)
    assert kind == "steps_v"
    parts = layout.continued(plan, kind, balanced_chunks([1.0] * 7, 7.0, layout.MAX_ITEMS))
    assert [len(p.items) for p in parts] == [4, 3]
    assert [p.start for p in parts] == [1, 5]
    assert [p.continuation for p in parts] == [False, True]
    assert parts[1].title == "Розгортання (продовження)"
    assert choose(parts[1], previous="steps_v") == "steps_v"     # продовження тримає вигляд розділу


def test_етапи_з_двома_групами_це_дві_колонки_а_не_кроки() -> None:
    plan = _plan("Етапи заняття позиції", [
        "**Підготовка**", "Розвідка [1]", "Вибір місць гармат [1]", "Обладнання укриттів [2]",
        "**Заняття**", "Висування [2]", "Розгортання [2]"])
    assert candidates(plan) == ["two_column", "bullets"]


def test_терміни_без_жирного_це_картки() -> None:
    plan = _plan("Терміни", ["Репер — точка з відомими координатами [1]",
                             "Орієнтир — помітний предмет місцевості [1]",
                             "Віяло — розподіл вогню по фронту [2]"])
    assert choose(plan, previous=None) == "cards"


def test_довга_цитата_лишається_цитатою() -> None:
    quote = "> «" + "а" * 250 + "» [1]"
    assert len(quote) >= 255
    assert choose(_plan("Цитата", [quote]), previous=None) == "quote"
    too_long = "> " + "а" * 320
    assert "quote" not in candidates(_plan("Цитата", [too_long]))


def test_підзаголовок_без_пари_дає_тези() -> None:
    plan = _plan("Вимоги", ["**Загальні положення**", *THESES])
    assert candidates(plan) == ["bullets"]


# ------------------------------------------------------- терміни й числа
@pytest.mark.parametrize(("item", "expected"), [
    ("**Репер** — точка з відомими координатами [1]", ("Репер", "точка з відомими координатами [1]")),
    ("**Репер:** точка з відомими координатами", ("Репер", "точка з відомими координатами")),
    ("**Репер**: точка з відомими координатами", ("Репер", "точка з відомими координатами")),
    ("Репер — точка з відомими координатами", ("Репер", "точка з відомими координатами")),
    ("Репер – точка з відомими координатами", ("Репер", "точка з відомими координатами")),
    ("Репер: точка з відомими координатами", ("Репер", "точка з відомими координатами")),
    ("Військово-технічна підготовка розрахунку [1]", None),       # дефіс — не роздільник
    ("Репер - точка з відомими координатами", None),
    ("Що таке репер? — Точка з координатами", None),               # питання — не термін
    ("Один два три чотири п'ять шість сім — пояснення", None),     # задовгий термін
    ("Репер — [1]", None),                                         # пояснення лише з маркера
])
def test_термін_і_пояснення(item: str, expected: tuple[str, str] | None) -> None:
    assert term_definition(item) == expected


@pytest.mark.parametrize("item", [
    "Приймає команди [1]",
    "Згідно з наказом № 3 батарея займає позицію",
    "Згідно зі ст. 12 статуту",
    "Див. с. 93 підручника [1]",
    "Гаубиця Д-30 на позиції [2]",
    "Самохідна гаубиця 2С1 [2]",
    "Вимоги ДСТУ 3008 до звітів",
    "Розрахунок з 6 осіб",
])
def test_номери_позначення_й_одиночні_цифри_не_числа(item: str) -> None:
    assert stat_of(item) is None


@pytest.mark.parametrize(("item", "value", "label"), [
    # Прийменник перед числом — у значенні, а не «звисає» в підписі (AL-R-2).
    ("Дальність до 15 км [2]", "до 15 км", "Дальність [2]"),
    ("Готовність за 2–3 хв [1]", "за 2–3 хв", "Готовність [1]"),
    ("Влучання понад 90% [1]", "понад 90%", "Влучання [1]"),
    ("Ширина фронту не менше 300 м [1]", "не менше 300 м", "Ширина фронту [1]"),
    ("Готовність від 2 до 3 хв [1]", "від 2 до 3 хв", "Готовність [1]"),
    ("Гаубиця Д-30 стріляє на 15 км [2]", "на 15 км", "Гаубиця Д-30 стріляє [2]"),
    ("Дальність стрільби — до 15 км [1]", "до 15 км", "Дальність стрільби [1]"),
    # Маркер між прийменником і числом: прийменник лишається в підписі разом із маркером.
    ("Подолати до [1] 15 км", "15 км", "Подолати до [1]"),
    ("15,3 км — дальність стрільби [1]", "15,3 км", "Дальність стрільби [1]"),
    ("Обладнання позиції займає 30 хвилин [1]", "30 хвилин", "Обладнання позиції займає [1]"),
    ("Час розгортання 2–3 хв [1]", "2–3 хв", "Час розгортання [1]"),
])
def test_число_й_підпис(item: str, value: str, label: str) -> None:
    assert stat_of(item) == (value, label)


def test_підпис_не_ріже_число_всередині_маркера() -> None:
    value, label = stat_of("Згідно зі статутом [12], батарея має 12 гармат") or ("", "")
    assert value == "12"
    assert label == "Згідно зі статутом [12], батарея має гармат"


def test_числа_з_задовгими_підписами_стають_картками_з_числом_у_заголовку() -> None:
    long = "що визначається підготовкою розрахунку, станом техніки та умовами місцевості"
    plan = _plan("Можливості", [f"Дальність до 15 км, {long} [2]", f"Готовність за 2–3 хв, {long} [1]"])
    kind = choose(plan, previous=None)
    assert kind == "stats"
    assert degrade(kind, previous=None, fits=lambda k: k != "stats") == "cards"
    term, text = layout.card_of(plan.items[0], stats=True)
    assert term == "до 15 км"
    assert text.startswith("Дальність, що") and text.endswith("[2]")


def test_числовий_стовпець_таблиці() -> None:
    header, rows = RANGES
    assert layout.numeric_column(header, rows) == 1
    assert layout.numeric_column(["Число", "Назва"], [["1", "Перший"], ["2", "Другий"]]) is None
    assert layout.numeric_column(["Позиція", "Перевага"], [["Закрита", "Укрита [2]"]]) is None


def test_діаграма_лише_для_невеликої_числової_таблиці(monkeypatch: pytest.MonkeyPatch) -> None:
    header, rows = RANGES
    assert candidates(_plan("Т", [], table=(header, rows))) == ["table_chart", "table"]
    assert candidates(_plan("Т", [], table=(header, rows[:2]))) == ["table"]              # < 3 рядків
    assert candidates(_plan("Т", [], table=(header, rows * 2))) == ["table"]              # > 6 рядків
    wide = ([*header, "Маса", "Джерело"], [[*row, "т", "[1]"] for row in rows])
    assert candidates(_plan("Т", [], table=wide)) == ["table"]                            # > 3 стовпців
    words = (header, [[row[0], "далеко [1]"] for row in rows])
    assert candidates(_plan("Т", [], table=words)) == ["table"]                           # не числа
    assert choose(_plan("Т", [], table=(header, rows)), previous="table_chart") == "table_chart"
    monkeypatch.setattr(theme, "CHARTS_ENABLED", False)
    assert candidates(_plan("Т", [], table=(header, rows))) == ["table"]


# ------------------------------------------------------------ сусіди (A-14)
def test_прості_тези_йдуть_по_колу_рядки_сітка_тези() -> None:
    plan = _plan("Вимоги", THESES)
    previous, last_plain, kinds = None, None, []
    for _ in range(4):
        kind = choose(plan, previous=previous, last_plain=last_plain)
        kinds.append(kind)
        previous = last_plain = kind
    assert kinds == ["icon_rows", "icon_grid", "bullets", "icon_rows"]


@pytest.mark.parametrize(("plan", "previous", "expected"), [
    (INTERACTIVE_CARDS, "cards", "icon_rows"),
    (_plan("Терміни", [f"Термін {n} — пояснення терміна [1]" for n in range(5)]), "cards", "icon_grid"),
    (RULE["steps_h"], "steps_h", "steps_v"),
    (RULE["steps_v"], "steps_v", "bullets"),
    (RULE["stats"], "stats", "cards"),
    (RULE["two_column"], "two_column", "bullets"),
    (RULE["quote"], "quote", "bullets"),
    (RULE["bullets"], "bullets", "bullets_r"),
    (RULE["table"], "table", "table"),
    (RULE["table_chart"], "table_chart", "table_chart"),
])
def test_повтор_сусіда_замінюється_альтернативою(plan: SlidePlan, previous: str, expected: str) -> None:
    assert choose(plan, previous=previous) == expected


def test_прості_тези_після_тез_ідуть_дзеркально() -> None:
    long_items = [t * 3 for t in THESES]                # задовгі для рядків і сітки
    plan = _plan("Вимоги", long_items)
    assert candidates(plan) == ["bullets"]
    assert choose(plan, previous="bullets") == "bullets_r"
    assert choose(plan, previous="bullets_r") == "bullets"


def test_продовження_тримає_вигляд_розділу() -> None:
    plan = _plan("Розділ (продовження)", THESES, continuation=True, section_kind="icon_grid")
    assert choose(plan, previous="icon_grid") == "icon_grid"


# ------------------------------------------------------ ланцюжок вміщення
def test_ланцюжок_пропускає_макет_сусіда() -> None:
    # icon_rows не вміщується; icon_grid — як у сусіда, тож тези.
    assert degrade("icon_rows", previous="icon_grid", fits=lambda k: False) == "bullets"
    assert degrade("icon_rows", previous=None, fits=lambda k: k == "icon_grid") == "icon_grid"
    # Лишилися тільки тези, а сусід — тези: дзеркальні.
    assert degrade("icon_grid", previous="bullets", fits=lambda k: False) == "bullets_r"
    assert degrade("steps_h", previous="steps_v", fits=lambda k: False) == "bullets"
    assert degrade("stats", previous="cards", fits=lambda k: False) == "bullets"
    assert degrade("cards", previous=None, fits=lambda k: k == "cards") == "cards"
    assert degrade("bullets", previous="bullets", fits=lambda k: False) == "bullets"


# ------------------------------------------------------------------ поділ
def test_продовження_вікторини_таблиці_й_тез() -> None:
    quiz = _plan("Питання для самоперевірки", [], quiz=[(f"Питання {n}?", "Так") for n in range(5)])
    parts = layout.continued(quiz, "quiz", [[0, 1, 2], [3, 4]])
    assert [p.start for p in parts] == [1, 4]
    assert [len(p.quiz or []) for p in parts] == [3, 2]
    table = _plan("Цілі", [], table=(["Ціль", "Дальність"], [[str(n), "1"] for n in range(4)]),
                  title_markers=[2])
    parts = layout.continued(table, "table", [[0, 1], [2, 3]])
    assert [p.table[1][0][0] for p in parts if p.table] == ["0", "2"]
    assert all(p.table and p.table[0] == ["Ціль", "Дальність"] for p in parts)
    assert [p.title_markers for p in parts] == [[2], [2]]
    nested = _plan("Розділ", ["Перший", f"{SUB}підпункт", "Другий", "Третій"], ordered=True)
    parts = layout.continued(nested, "bullets", [[0, 1], [2, 3]])
    assert [p.start for p in parts] == [1, 2]                  # підпункт не рахується


def test_модулі_оформлення_не_тягнуть_важкого_при_імпорті() -> None:
    code = ("import sys, app.export, app.export.theme, app.export.fit, app.export.icons, "
            "app.export.layout; "
            "print(','.join(m for m in ('pptx', 'PIL', 'app.ingestion.lemmatize', 'pymorphy3') "
            "if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
