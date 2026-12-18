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
    value, label = stat_of("Згідно зі статутом [12], гармат у батареї — 12") or ("", "")
    assert value == "12"
    assert label == "Згідно зі статутом [12], гармат у батареї"


# MQ-D9: посилання на сторінку джерела й цитата — не показник. Число з них не береться, а підпис
# лишає їх дослівно: «(с. 217–218)» давало велике «218» і підпис «… (с. 217–).».
MASKING = ["Гарматні окопи замасковують сітями та підручним матеріалом [2] (с. 217–218).",
           "Решту споруд та сліди руху машин маскують рослинністю та ґрунтом у фон місцевості, "
           "що оточує вогневу позицію [2] (с. 217–218)."]


@pytest.mark.parametrize("item", [
    *MASKING,
    "Окопи обладнують за схемою [1] (с. 45).",
    "Схема окопів наведена на с. 12–13 [1]",
    "Вимоги до укриття див. стор. 12-13 [2]",
    "Порядок наведено на С. 45 і pp. 7–9 та p. 12",
    "Сторінки сс. 12, 15–17 [1]",
    "Команда: «Вогонь за 15 хв» [3]",
])
def test_посилання_на_сторінку_й_цитата_не_числа(item: str) -> None:
    assert stat_of(item) is None


def test_розділ_із_посиланнями_на_сторінки_не_слайд_чисел() -> None:
    assert candidates(_plan("Маскування ВП", MASKING))[0] != "stats"


@pytest.mark.parametrize(("item", "value", "label"), [
    ("Дальність до 15 км [2] (с. 45).", "до 15 км", "Дальність [2] (с. 45)."),
    ("Дальність 218 м [1] (с. 217–218)", "218 м", "Дальність [1] (с. 217–218)"),
    ("Окопи (с. 12–13) на 30 хв", "на 30 хв", "Окопи (с. 12–13)"),
    ("Див. с. 12: гармат на позиції — 12 [1]", "12", "Див. с. 12: гармат на позиції [1]"),
    # Те саме число в посиланні раніше за показник: вирізається показник, а не сторінка.
    ("(с. 217–218) — гармат на позиції 218", "218", "(с. 217–218) — гармат на позиції"),
    # Число з посилання не береться навіть тоді, коли воно ще й показник далі в пункті: першим іде «до 15 км».
    ("(с. 217–218) дальність до 15 км, 218 гармат", "до 15 км", "(с. 217–218) дальність, 218 гармат"),
    ("стор. 45: бійців у розрахунку 15", "15", "стор. 45: бійців у розрахунку"),
    ("Розгортання за 15 хв, як у «Настанові» [3]", "за 15 хв", "Розгортання, як у «Настанові» [3]"),
    # Цитату підпис не «чистить»: пробіл перед комою в ній лишається.
    ("Подав команду «Батарея , до бою» за 2–3 хв [1]", "за 2–3 хв", "Подав команду «Батарея , до бою» [1]"),
    # Значення вирізається цілим словом: «12» не відкушується від «212-А».
    ("Позиція 212-А, гармат — 12 [1]", "12", "Позиція 212-А, гармат [1]"),
])
def test_число_поруч_із_посиланням_цитатою_чи_номером(item: str, value: str, label: str) -> None:
    assert stat_of(item) == (value, label)
    assert stat_of(item, strict=True) in ((value, label), None)


def test_секунди_перед_числом_не_посилання_на_сторінку() -> None:
    # «30 с. 12» — це 30 секунд і нове речення, а не «с. 12»: посиланням не склеюється.
    seconds = "Постріл кожні 30 с. 12 пострілів [1]"
    assert layout.glue_references(seconds) == seconds
    assert layout.glue_references("Див. с. 12 [1]") == "Див. с.\u00a012 [1]"
    # Діапазон із будь-яким тире й пробілами довкола нього — теж одне посилання.
    assert layout.glue_references("Див. (п. 45 \u2212 47) [1]") == "Див. (п.\u00a045\u00a0\u2212\u00a047) [1]"
    # Рік перед «№» чи «с.» — не секунди; багаторівневий пункт — одне посилання.
    assert layout.glue_references("Наказ 2020 № 376 [1]") == "Наказ 2020 №\u00a0376 [1]"
    assert layout.glue_references("За 2020 с. 44 і п. 4.2.1") == "За 2020 с.\u00a044 і п.\u00a04.2.1"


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


# ------------------------------------------- висновки й число з тезами (rev 2)
TAKEAWAYS = ["Позиція береже батарею [1].", "Роботи йдуть від окопів до маскування [1].",
             "Кожне укриття має своє призначення [2]."]
CALLOUT = ["Колоди кладуть щільно, без проміжків [2].", "Ґрунт утрамбовують шарами [1].",
           "Вхід до укриття прикривають від уламків [1]."]


@pytest.mark.parametrize(("plan", "expected"), [
    (_plan("Головне", TAKEAWAYS), "takeaways"),
    (_plan("Висновки:", TAKEAWAYS), "takeaways"),
    # Підпункт не скасовує висновків: він стає окремим рядком.
    (_plan("**Головне**", [TAKEAWAYS[0], f"{SUB}насамперед від уламків [1]", TAKEAWAYS[1]]), "takeaways"),
    (_plan("Головне", TAKEAWAYS[:1]), "bullets"),                 # один пункт — не висновки
    (_plan("Перекриття", [*CALLOUT, "На перекриття насипають ґрунт товщиною до 1,5 м [2]."]), "stat_callout"),
    (_plan("Перекриття", [*CALLOUT, "Позицію обладнали у 2022 році [2]."]), "icon_rows"),
    (_plan("Перекриття", [*CALLOUT, "Роботу виконують 10 бійців [2]."]), "icon_rows"),
    (_plan("Можливості", ["Дальність до 15 км [1]", "Готовність за 2–3 хв [1]",
                          "Влучання понад 90% [2]", "Ширина фронту не менше 300 м [2]"]), "stats"),
    (_plan("Вимоги", THESES), "icon_rows"),
], ids=["головне", "висновки", "головне-з-підпунктом", "один-висновок", "число-з-одиницею",
        "рік-не-число", "кількість-без-одиниці", "чотири-числа", "без-чисел"])
def test_висновки_й_число_з_тезами(plan: SlidePlan, expected: str) -> None:
    assert candidates(plan)[0] == expected


def test_строге_число_лише_з_одиницею_чи_діапазоном() -> None:
    assert stat_of("Ґрунт товщиною до 1,5 м [2]", strict=True) == ("до 1,5 м", "Ґрунт товщиною [2]")
    assert stat_of("Готовність за 2–3 хв [1]", strict=True) == ("за 2–3 хв", "Готовність [1]")
    assert stat_of("Позицію обладнали у 2022 році [2]", strict=True) is None
    assert stat_of("Роботу виконують 10 бійців [2]", strict=True) is None


def test_висновки_без_пари_з_сусідом_а_число_з_тезами_чергується_з_рядками() -> None:
    takeaways = _plan("Головне", TAKEAWAYS)
    assert choose(takeaways, previous="takeaways") == "takeaways"
    callout = _plan("Перекриття", [*CALLOUT, "Насипають ґрунт товщиною до 1,5 м [2]."])
    assert choose(callout, previous="stat_callout") == "icon_rows"
    assert degrade("stat_callout", previous=None, fits=lambda k: k == "bullets") == "bullets"
    assert degrade("takeaways", previous=None, fits=lambda k: k == "bullets") == "bullets"


@pytest.mark.parametrize(("kind", "plan", "expected"), [
    ("steps_h", RULE["steps_h"], ["steps_v"]),
    ("stats", RULE["stats"], ["cards"]),
    ("icon_rows", _plan("Вимоги", THESES), ["icon_grid", "bullets"]),
    ("cards", INTERACTIVE_CARDS, []),
    ("quiz", RULE["quiz"], []),
    ("bullets", _plan("Перед стрільбою", ["Ознайомити з:", f"{SUB}напрямком [1]", "Доповісти [2]"]), []),
    ("bullets_r", _plan("Позиції", ["**Об'єкт: окоп**", f"{SUB}Дія: обладнати [1]"]), []),
])
def test_альтернативи_лишаються_в_родині_макета(kind: str, plan: SlidePlan, expected: list[str]) -> None:
    """R3-1: розріджений слайд пробує інший макет тієї самої родини, а не будь-який."""
    assert layout.family_alternatives(kind, plan) == expected


@pytest.mark.parametrize(("title", "expected"), [
    ("Обов'язки СОБ", "Обов'язки СОБ (продовження)"),
    ("Позиції (приклади)", "Позиції (приклади, продовження)"),
    ("Позиції (приклади) ", "Позиції (приклади, продовження)"),
    ("Дальність 2)", "Дальність 2) (продовження)"),
])
def test_заголовок_продовження_без_подвійних_дужок(title: str, expected: str) -> None:
    """MQ-D3: заголовок, що закінчується дужкою, продовжує її, а не додає другу пару."""
    assert layout.continued_title(title) == expected


@pytest.mark.parametrize("item", [
    "Окопи обладнують за схемою (с. 12\u201413) [1]",             # довге тире
    "Окопи обладнують за схемою (с. 12 \u2014 13) [1]",           # довге тире з пробілами
    "Окопи обладнують за схемою (с. 12 \u2013 13) [1]",           # середнє тире з пробілами
    "Окопи обладнують за схемою (pp. 3-5) [1]",
    "Окопи обладнують за схемою (СТОР. 45) [1]",
    "Окопи обладнують за схемою (стр. 45) [1]",
    "Окопи обладнують за схемою (p.12) [1]",                       # без пробілу
    "Окопи обладнують за схемою (с.\u00a0217\u2013218)\u00a0[2]",   # нерозривні пробіли
])
def test_посилання_на_сторінку_в_різних_записах_не_число(item: str) -> None:
    assert stat_of(item) is None
    assert stat_of(item, strict=True) is None


def test_нерозривний_пробіл_перед_маркером_і_посилання_лишаються_в_підписі() -> None:
    item = "Дальність 15 км\u00a0[2] (с.\u00a0217\u2013218)"
    value, label = stat_of(item) or ("", "")
    assert value == "15 км"
    assert label.replace("\u00a0", " ") == "Дальність [2] (с. 217\u2013218)"
    assert "217\u2013218" in label and "[2]" in label


# AL-C-15: друга половина діапазону після будь-якого тире чи дефіса — теж частина посилання.
@pytest.mark.parametrize("item", [
    "Обов'язки номерів обслуги (п. 45–47) [1]",
    "Згідно зі ст. 12–13 статуту [1]",
    "Схема наведена на рис. 10–12 [2]",
    "Дані наведено в табл. 3–14 [2]",
    "Наказ № 12–13 [1]",
    "Вимоги розд. 2–3 і гл. 4 [1]",
    "Окопи обладнують за схемою (с. 217\u2011218) [2]",          # нерозривний дефіс
    "Окопи обладнують за схемою (с. 217\u2010218) [2]",          # дефіс U+2010
    "Окопи обладнують за схемою (с. 217\u2212218) [2]",          # мінус
    "Окопи обладнують (п. 45\u201147) [2]",
    "Гаубиця Д\u201130 на позиції [2]",                          # позначення з нерозривним дефісом
    "Гаубиця Д\u201130 [2]",
    "Гаубиця Д\u201030 [2]",
    "Траса М\u201306 [1]",
    "Підготовка 12\u2011годинна [1]",                            # складне слово з нерозривним дефісом
    "Підготовка 12\u2010годинна [1]",
    # Перед посиланням стоїть рік чи номер: це не секунди («30 с. 12»), а посилання.
    "Наказ Міністра 2020 № 376 [1]",
    "Дані наведено за 2020 с. 44 [1]",
    # Багаторівневий номер пункту.
    "Згідно з п. 4.2.15 [1]",
])
def test_посилання_з_діапазоном_після_будь_якого_тире_не_число(item: str) -> None:
    assert stat_of(item) is None
    assert stat_of(item, strict=True) is None


@pytest.mark.parametrize(("item", "value", "label"), [
    # Посилання перед справжнім показником лишається в підписі дослівно.
    ("(п. 45–47) дальність до 15 км [1]", "до 15 км", "(п. 45–47) дальність [1]"),
    ("Згідно зі ст. 12\u201113 дальність 15 км [1]", "15 км", "Згідно зі ст. 12\u201113 дальність [1]"),
    # Діапазон через довге тире — одне значення, а не «3 хв» з «2—» у підписі.
    ("Час розгортання 2—3 хв [1]", "2—3 хв", "Час розгортання [1]"),
])
def test_показник_поруч_із_посиланням_будь_якого_виду(item: str, value: str, label: str) -> None:
    assert stat_of(item) == (value, label)


# AL-C-16: номер сторінки словом і джерело з роком у дужках — теж посилання.
@pytest.mark.parametrize("item", [
    "Схему подано на сторінці 45 [1]",
    "Схеми подано на сторінках 45–47 [1]",
    "Див. сторінку 12 [1]",
    "See page 12 [1]",
    "Порядок викладено в підручнику (Бойова робота артилерії, 2019, 320 с.) [1]",
    "Таблиці стрільби (Довідник артилериста, 2019, 320 с) [1]",
])
def test_сторінка_словом_і_джерело_з_роком_не_число(item: str) -> None:
    assert stat_of(item) is None


def test_рік_поза_посиланням_не_заважає_показнику() -> None:
    assert stat_of("Втрати зросли на 40 % у 2023 р. [1]") == ("на 40 %", "Втрати зросли у 2023 р. [1]")


# MQ-D10: без значення підпис має лишатися цілим реченням; інакше пункт числом не стає.
@pytest.mark.parametrize("item", [
    # 20-maskuvannia-A s6: «для гармат і мінометів —; …»
    "Відповідно до інтервалів розташування гармат: для гармат і мінометів — 20–40 м; "
    "для БМР та гармат великої потужності — 50–100 м [7].",
    # 21-maskuvannia-B s3: «інтервалах: (для гармат…)»
    "Допускається розташування гармат на встановлених інтервалах: 20 - 40 м (для гармат і мінометів), "
    "50 - 100 м (для БМР) [7]",
    # 29-vohon-B s9: «на прицілі подається»
    'Після закінчення ведення вогню на прицілі 130 подається команда: "Приціл 132, вогонь" [7]',
    "Згідно зі статутом [12], батарея має 12 гармат",          # «має гармат»
    "Тривалість 12 с. 15 гармат готові [1]",                    # «Тривалість. 15 гармат»
    "Норма: 30 хв на позицію [1]",                              # «Норма: на позицію»
    "Ширина фронту 300 м; глибина позиції 200 м [1]",          # «Ширина фронту; глибина…»
])
def test_підпис_без_значення_не_звисає(item: str) -> None:
    assert stat_of(item) is None
    assert stat_of(item, strict=True) is None


@pytest.mark.parametrize(("item", "value", "label"), [
    # Складена одиниця — ціла, а не «90 км» і «Швидкість руху /год».
    ("Швидкість руху 90 км/год [1]", "90 км/год", "Швидкість руху [1]"),
    ("Початкова швидкість снаряда 690 м/с [2]", "690 м/с", "Початкова швидкість снаряда [2]"),
    ("Температура заряду 15 °C [1]", "15 °C", "Температура заряду [1]"),
    # Тире перед маркером і крапкою не звисає.
    ("Дальність стрільби — до 15 км [1].", "до 15 км", "Дальність стрільби [1]."),
    # Значення — уся дужка: дужки йдуть разом із ним.
    ("Дальність (до 15 км) [1]", "до 15 км", "Дальність [1]"),
    # Оцінка без числа лишається в дужці, і дужка закривається без пробілу (10-B: «(не ближче )»).
    ("Район шикування колони (не ближче 200 м) [8].", "200 м", "Район шикування колони (не ближче) [8]."),
    # Значення — частина дужки: дужка закривається без пробілу перед нею.
    ("Дальність (стрільба до 15 км) [1]", "до 15 км", "Дальність (стрільба) [1]"),
])
def test_значення_з_цілою_одиницею_і_дужками(item: str, value: str, label: str) -> None:
    assert stat_of(item) == (value, label)
    assert stat_of(item, strict=True) == (value, label)


# AL-C-15 (automation-qa, iteration 9): the tail of a reference list takes only numbers that belong to
# the reference; a measure with a unit or a percent sign after the list stays the stat.
@pytest.mark.parametrize(("item", "value", "label"), [
    ("Див. п. 3, 15 км дальності [1].", "15 км", "Див. п. 3, дальності [1]."),
    ("Див. п. 3, 15% запасу [1].", "15%", "Див. п. 3, запасу [1]."),
])
def test_хвіст_переліку_посилань_не_забирає_показник(item: str, value: str, label: str) -> None:
    assert stat_of(item) == (value, label)
    assert stat_of(item, strict=True) == (value, label)


@pytest.mark.parametrize("item", [
    "Див. (с. 12,15\u201317) [1]",
    "Див. сс. 12, 15\u201317 [1]",
])
def test_перелік_посилань_із_діапазоном_не_число(item: str) -> None:
    assert stat_of(item) is None
    assert stat_of(item, strict=True) is None


# AQ-5: знак просто перед числом і весь діапазон зі знаками — частина значення; у підписі знак не звисає.
@pytest.mark.parametrize(("item", "value", "label"), [
    ("Допуск ±5 % [1]", "±5 %", "Допуск [1]"),
    ("Допуск +5 м [1]", "+5 м", "Допуск [1]"),
    ("Похибка ~5 м [1]", "~5 м", "Похибка [1]"),
    ("Похибка ≈ 5 м [1]", "≈ 5 м", "Похибка [1]"),
    ("Температура заряду −15 °C [1]", "−15 °C", "Температура заряду [1]"),
    ("Температура від −5 до +10 °C [1].", "від −5 до +10 °C", "Температура [1]."),
    ("Температура від -5 до 10 °C [1].", "від -5 до 10 °C", "Температура [1]."),
    ("Температура від −15 до −20 °C [1]", "від −15 до −20 °C", "Температура [1]"),
    ("Дальність від 15 до 20 км [1]", "від 15 до 20 км", "Дальність [1]"),
    ("Температура −5 – +10 °C [1]", "−5 – +10 °C", "Температура [1]"),
    ("Температура −5…+10 °C [1]", "−5…+10 °C", "Температура [1]"),
])
def test_знак_і_діапазон_зі_знаком_у_значенні(item: str, value: str, label: str) -> None:
    assert stat_of(item) == (value, label)
    assert stat_of(item, strict=True) == (value, label)


@pytest.mark.parametrize("item", [
    "Допуск + 5 м [1]",            # знак окремо від числа: без значення він звисав би
    "Сума 2 + 15 км [1]",
    "Гаубиця Д-30 на позиції [2]",  # дефіс у позначенні — не мінус
    "Див. с. 12…15 [1]",            # друга межа діапазону після «…» — не значення
    "Див. с. 12...15 [1]",
])
def test_знак_без_числа_не_лишається_в_підписі(item: str) -> None:
    assert stat_of(item) is None
    assert stat_of(item, strict=True) is None


# AQ-7: межа «від N до» і саме число описані одним шаблоном (`_NUMBER`, `_UNIT`), тож розділювач тисяч
# (пробіл чи NBSP), дробова частина й одиниця першої межі діапазон не рвуть: значення — увесь діапазон.
@pytest.mark.parametrize(("item", "value", "label"), [
    ("Відстань від 1 000 до 2 000 м [1].", "від 1 000 до 2 000 м", "Відстань [1]."),
    ("Відстань від 1\u00a0000 до 2\u00a0000 м [1].", "від 1 000 до 2 000 м", "Відстань [1]."),
    ("Відстань від 1 000,5 до 2 000,5 м [1].", "від 1 000,5 до 2 000,5 м", "Відстань [1]."),
    ("Відстань від 1 000 до 2 000 м, а потім 5 км [1]", "від 1 000 до 2 000 м", "Відстань, а потім 5 км [1]"),
    ("Відстань від 15 м до 20 м [1].", "від 15 м до 20 м", "Відстань [1]."),
    ("Відстань від 1 000 м до 2 000 м [1].", "від 1 000 м до 2 000 м", "Відстань [1]."),
    ("Відстань 1 000 – 2 000 м [1].", "1 000 – 2 000 м", "Відстань [1]."),
    ("Відстань від 1000 до 15 км [1].", "від 1000 до 15 км", "Відстань [1]."),  # межа без розділювача
    ("Відстань 500–1000 м [1].", "500–1000 м", "Відстань [1]."),
])
def test_діапазон_із_тисячами_й_одиницею_цілий(item: str, value: str, label: str) -> None:
    assert stat_of(item) == (value, label)
    assert stat_of(item, strict=True) == (value, label)


@pytest.mark.parametrize("item", [
    "Час від 15 пострілів до 20 хвилин [1].",  # «від 15 пострілів» звисав би: діапазон розірвано
    "Відстань від 1000 до 2000 м [1].",         # число без розділювача тисяч само показником не стає
])
def test_розірваний_діапазон_не_показник(item: str) -> None:
    assert stat_of(item) is None
    assert stat_of(item, strict=True) is None


@pytest.mark.parametrize(("item", "value", "label"), [
    ("Відстань від позиції до 20 м [1].", "до 20 м", "Відстань від позиції [1]."),
    ("Обстріл від 2 батарей 15 хвилин [1].", "15 хвилин", "Обстріл від 2 батарей [1]."),
])
def test_від_без_діапазону_лишається_в_підписі(item: str, value: str, label: str) -> None:
    assert stat_of(item) == (value, label)
    assert stat_of(item, strict=True) == (value, label)
