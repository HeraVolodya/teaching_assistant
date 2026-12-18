"""Збирання .pptx / .docx / .xlsx і перевідкриття тими самими бібліотеками.

Перевідкриття — не формальність: файл, який python-pptx записав, а PowerPoint
не відкриє, виглядає в тестах як успіх. Тому тут читається те, що побачить
викладач: назви слайдів, стилі абзаців, комірки, список джерел.
"""

from __future__ import annotations

import ast
import io
import itertools
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
from docx import Document
from openpyxl import load_workbook
from pptx import Presentation
from pptx.enum.dml import MSO_FILL
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Emu, Inches

from app.export import fit, render_pptx
from app.export.outline import MARKER_RE, parse_markdown
from app.export.render import MEDIA_TYPES, SourceRef, document_filename, render_document
from app.export.theme import THEME, allowed_sizes

SOURCES = {
    1: SourceRef(1, "boyova_Trofymenko", "с. 93"),
    2: SourceRef(2, "Бойовий статут артилерії", "с. 15"),
    3: SourceRef(3, "Ніде не цитований", "с. 1"),
}
DAY = date(2026, 11, 23)

SLIDES = """# Обов'язки старшого офіцера батареї

## Слайд 1. Прийом команд [1]
- Приймає та записує всі команди [1].
- Передає команди без змін [1].

## Топогеодезична підготовка [2]
- Визначає координати вогневої позиції [2].
"""

DOCUMENT = """# Вогнева позиція батареї

## Визначення
**Відкрита вогнева позиція:** матеріальна частина не укрита [1].

**Порядок дій:**
- Оцінює район [2].
1. Підготовка до ведення вогню [1].

| Елемент | Відстань | Джерело |
| --- | --- | --- |
| Між гарматами | 100–200 м | [2] |
"""

TABLE = """# Види вогню

| Вид вогню | Визначення | Дальність, км | Джерело |
| --- | --- | --- | --- |
| Зосереджений | По одній цілі [1] | 15,3 | [1] |
| Загороджувальний | Суцільна завіса | 122 мм | [1], [2] |
"""


def render(text: str, fmt: str):
    return render_document(parse_markdown(text, fallback_title="запасна"), fmt, SOURCES, today=DAY)


def _slide_texts(slide) -> list[str]:
    """Тексти всіх фігур слайда, разом із вкладеними в групи (картки, рядки, кроки)."""
    def walk(shapes):
        for shape in shapes:
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                yield from walk(shape.shapes)
            elif shape.has_text_frame:
                yield shape.text_frame.text
    return list(walk(slide.shapes))


# ------------------------------------------------------------------ pptx
def test_presentation_has_title_content_and_sources_slides() -> None:
    rendered = render(SLIDES, "pptx")
    assert rendered.media_type == MEDIA_TYPES["pptx"]
    assert rendered.stats == {"slides": 2}
    prs = Presentation(io.BytesIO(rendered.data))
    assert prs.slide_width == Inches(13.333)          # 16:9
    titles = [s.shapes.title.text_frame.text for s in prs.slides]
    # «Слайд 1.» і маркери з заголовка прибрано, назва документа — на титулі.
    assert titles == ["Обов'язки старшого офіцера батареї", "Прийом команд",
                      "Топогеодезична підготовка", "Запитання та обговорення", "Джерела"]
    texts = ["\n".join(_slide_texts(s)) for s in prs.slides]
    assert "Приймає та записує всі команди [1]." in texts[1]
    assert "Джерела: [1] boyova Trofymenko, с. 93" in texts[1]
    # Лише процитовані джерела — «Ніде не цитований» у списку не з'являється.
    assert "Бойовий статут артилерії, с. 15" in texts[4]
    assert "Ніде не цитований" not in texts[4]


def test_overfull_slide_is_continued_not_shrunk() -> None:
    items = "\n".join(f"- Теза номер {i} з поясненням [1]." for i in range(1, 15))
    prs = Presentation(io.BytesIO(render(f"# Д\n\n## Розділ\n{items}", "pptx").data))
    titles = [s.shapes.title.text_frame.text for s in prs.slides]
    assert titles[1:4] == ["Розділ", "Розділ (продовження)", "Розділ (продовження)"]


def test_table_becomes_a_table_slide() -> None:
    prs = Presentation(io.BytesIO(render(TABLE, "pptx").data))
    tables = [sh.table for s in prs.slides for sh in s.shapes if sh.has_table]
    assert len(tables) == 1
    assert tables[0].cell(0, 0).text == "Вид вогню"
    assert tables[0].cell(1, 0).text == "Зосереджений"


def test_new_slides_added_by_the_teacher_are_wide_too() -> None:
    """Макети шаблону 4:3 розтягнуто: доданий вручну слайд не має заголовка
    в лівих трьох чвертях."""
    prs = Presentation(io.BytesIO(render(SLIDES, "pptx").data))
    layout_title = next(ph for ph in prs.slide_layouts[1].placeholders if ph.placeholder_format.idx == 0)
    assert layout_title.left + layout_title.width > Inches(12)


# ------------------------------------------------------------------ docx
def test_word_document_structure() -> None:
    rendered = render(DOCUMENT, "docx")
    assert rendered.stats == {"sections": 1, "tables": 1, "rows": 1}
    doc = Document(io.BytesIO(rendered.data))
    styled = [(p.style.name, p.text) for p in doc.paragraphs if p.text]
    assert styled[0] == ("Title", "Вогнева позиція батареї")
    assert ("Heading 1", "Визначення") in styled
    assert ("Heading 2", "Порядок дій") in styled
    assert ("List Bullet", "Оцінює район [2].") in styled
    assert ("Normal", "1. Підготовка до ведення вогню [1].") in styled
    bold = [r.text for p in doc.paragraphs for r in p.runs if r.bold]
    assert "Відкрита вогнева позиція:" in bold
    assert [c.text for c in doc.tables[0].rows[0].cells] == ["Елемент", "Відстань", "Джерело"]
    # Список джерел — лише процитовані, у порядку номерів; плюс примітка.
    assert [t for _, t in styled if t.startswith("[")] == [
        "[1] boyova Trofymenko, с. 93", "[2] Бойовий статут артилерії, с. 15"]
    assert "звірте положення з джерелами" in styled[-1][1]
    assert doc.core_properties.title == "Вогнева позиція батареї"


def test_word_fonts_are_not_left_to_the_theme() -> None:
    """Тематичний шрифт (asciiTheme) Word ставить вище за явну назву."""
    doc = Document(io.BytesIO(render(DOCUMENT, "docx").data))
    heading = doc.styles["Heading 1"].element.rPr.rFonts
    assert not any("Theme" in key or "theme" in key for key in heading.attrib)
    assert doc.styles["Normal"].font.name == "Times New Roman"


# ------------------------------------------------------------------ xlsx
def test_spreadsheet_cells_sources_and_numbers() -> None:
    rendered = render(TABLE, "xlsx")
    assert rendered.stats == {"rows": 2, "tables": 1}
    book = load_workbook(io.BytesIO(rendered.data))
    assert book.sheetnames == ["Таблиця", "Джерела"]
    sheet = book["Таблиця"]
    assert sheet["A1"].value == "Види вогню"
    assert [c.value for c in sheet[3]] == ["Вид вогню", "Визначення", "Дальність, км", "Джерело"]
    row = [c.value for c in sheet[4]]
    assert row[1] == "По одній цілі [1]"           # маркер у тексті лишається
    assert row[2] == pytest.approx(15.3)            # «15,3» — число, не рядок
    assert row[3] == "[1] boyova Trofymenko, с. 93"  # голий маркер розгорнуто
    second = [c.value for c in sheet[5]]
    assert second[2] == "122 мм"                    # з одиницями — текст
    assert second[3].startswith("[1] boyova") and "[2] Бойовий статут" in second[3]
    assert sheet.freeze_panes == "A4"
    # Справжня «Таблиця Excel»: стиль зі смугами, фільтр і сортування в шапці.
    table = sheet.tables["Table1"]
    assert table.ref == "A3:D5"
    assert table.tableStyleInfo.name == "TableStyleMedium4" and table.tableStyleInfo.showRowStripes
    assert sheet.print_title_rows == "$3:$3"           # шапка на кожному друкованому аркуші
    assert sheet.page_setup.orientation == "landscape"
    assert book["Джерела"].tables["Sources"].ref == "A1:C3"
    sources = list(book["Джерела"].iter_rows(values_only=True))
    assert sources[1] == (1, "boyova Trofymenko", "с. 93")
    assert all("Ніде не цитований" not in str(r) for r in sources)


def test_answer_without_tables_becomes_a_contents_sheet() -> None:
    book = load_workbook(io.BytesIO(render(SLIDES, "xlsx").data))
    sheet = book["Зміст"]
    values = [r[0] for r in sheet.iter_rows(values_only=True) if r[0]]
    assert values[0] == "Обов'язки старшого офіцера батареї"
    assert "• Приймає та записує всі команди [1]." in values


# --------------------------------------------------------------- назви
@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Що таке деривація? [1]", "Що таке деривація.docx"),
        ('Види "вогню": таблиця/огляд', "Види вогню таблиця огляд.docx"),
        ("", "Документ.docx"),
        ("А" * 120, "А" * 80 + ".docx"),
    ],
)
def test_filename_is_safe_for_windows(title: str, expected: str) -> None:
    assert document_filename(title, "docx") == expected


def test_nested_items_are_indented_in_word_and_powerpoint() -> None:
    text = "# Д\n\n## Розділ\n- Ознайомити з:\n - напрямком стрільби [1]\n- Доповісти [2]"
    doc = Document(io.BytesIO(render(text, "docx").data))
    styles = {p.text: p.style.name for p in doc.paragraphs}
    assert styles["напрямком стрільби [1]"] == "List Bullet 2"
    assert styles["Доповісти [2]"] == "List Bullet"
    prs = Presentation(io.BytesIO(render(text, "pptx").data))
    body = prs.slides[1].placeholders[1].text_frame.paragraphs
    assert [(p.text, p.level) for p in body] == [
        ("Ознайомити з:", 0), ("напрямком стрільби [1]", 1), ("Доповісти [2]", 0)]


# ------------------------------------------------------- інтерактивність pptx
INTERACTIVE = """# Основи бойової роботи

## Основні поняття [1]
- Бойова робота — дії на вогневій позиції [1]
- Вогнева позиція — ділянка місцевості [2]
- Найменший приціл — перелітання гребеня [1]

## Обов'язки СОБ
- Приймає команди [1]
- Визначає координати [2]

## Порівняння позицій
| Позиція | Перевага |
| --- | --- |
| Закрита | Укрита [2] |

## Питання для самоперевірки
- Що таке вогнева позиція? — Ділянка місцевості для ведення вогню [2]
- Хто визначає координати? — Старший офіцер батареї [2]
"""

_P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"


def _clicks(slide) -> int:
    return len([n for n in slide._element.iter(f"{_P}cTn") if n.get("nodeType") == "clickEffect"])


def test_presentation_is_interactive() -> None:
    """Перевірено й у справжньому PowerPoint (COM): ефекти на місці, файл без
    «відновлення»; тут — те саме на рівні розмітки, щоб CI це стеріг."""
    rendered = render(INTERACTIVE, "pptx")
    assert rendered.stats == {"slides": 4, "questions": 2}
    prs = Presentation(io.BytesIO(rendered.data))
    slides = list(prs.slides)
    titles = [s.shapes.title.text_frame.text for s in slides]
    assert titles[:2] == ["Основи бойової роботи", "Зміст"]
    contents = slides[1]

    # Зміст: кнопка на кожен розділ, клік веде на перший слайд розділу.
    targets = [sh.click_action.target_slide for sh in contents.shapes
               if sh.click_action.target_slide is not None]
    assert list(dict.fromkeys(t.shapes.title.text_frame.text for t in targets)) == [
        "Основні поняття", "Обов'язки СОБ", "Порівняння позицій", "Питання для самоперевірки"]

    # Кнопка «☰ Зміст» на кожному слайді після змісту веде назад.
    for slide in slides[2:]:
        back = [sh for sh in slide.shapes if sh.shape_type != MSO_SHAPE_TYPE.GROUP and sh.has_text_frame
                and sh.text_frame.text == "☰ Зміст"]
        assert back and back[0].click_action.target_slide.slide_id == contents.slide_id
        assert back[0].text_frame.text == "☰ Зміст"

    # Тези — по одній на клік; таблиця — статична; відповіді — на клік.
    by_title = dict(zip(titles, slides, strict=True))
    assert _clicks(by_title["Основні поняття"]) == 3
    assert _clicks(by_title["Обов'язки СОБ"]) == 2
    assert _clicks(by_title["Порівняння позицій"]) == 0
    quiz = by_title["Питання для самоперевірки"]
    assert _clicks(quiz) == 2
    quiz_text = " ".join(_slide_texts(quiz))
    assert "1. Що таке вогнева позиція?" in quiz_text and "Відповідь: Старший офіцер батареї" in quiz_text

    # Перехід «вицвітання» й номер «n / усього» — на кожному слайді.
    for number, slide in enumerate(slides, start=1):
        assert slide._element.find(f"{_P}transition") is not None
        texts = _slide_texts(slide)
        assert f"{number} / {len(slides)}" in texts


def test_few_sections_get_no_contents_slide() -> None:
    prs = Presentation(io.BytesIO(render(SLIDES, "pptx").data))
    assert "Зміст" not in [s.shapes.title.text_frame.text for s in prs.slides]


# ------------------------------------------------------- оформлення docx
def test_word_has_clickable_contents_captions_and_running_header() -> None:
    text = (
        "# Вогнева позиція\n\n## Визначення\nТекст [1].\n\n## Види\n"
        "| Позиція | Перевага |\n| --- | --- |\n| Закрита | Укрита [2] |\n\n## Безпека\nТекст [2]."
    )
    doc = Document(io.BytesIO(render(text, "docx").data))
    body = doc.element.body
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    anchors = [h.get(f"{w}anchor") for h in body.iter(f"{w}hyperlink")]
    bookmarks = [b.get(f"{w}name") for b in body.iter(f"{w}bookmarkStart")]
    assert anchors == ["_section1", "_section2", "_section3"]
    assert bookmarks == anchors                           # кожне посилання має ціль
    texts = [p.text for p in doc.paragraphs]
    assert "Зміст" in texts
    assert "Таблиця 1 – Види" in texts                    # підпис над таблицею
    assert doc.sections[0].header.paragraphs[0].text == "Вогнева позиція"


# ------------------------------------------------------- оформлення pptx
# Як модель пише відповідь за `tasks.py`: прості тези без чисел, термінів і
# нумерації, розділ «Порядок дій…», таблиця порівняння, питання наприкінці.
GEMMA_LIKE = """# Інженерне обладнання вогневої позиції

## Призначення інженерного обладнання
- Обладнання позиції підвищує живучість батареї під час бою [1].
- Укриття захищають особовий склад від уламків і стрілецької зброї [1].
- Підготовлені позиції скорочують час на відкриття вогню [2].
- Обладнання ведуть безперервно, доки батарея займає позицію [2].

## Порядок дій під час обладнання позиції
- Командир визначає черговість робіт і розподіляє обов'язки [1].
- Обслуги спочатку обладнують окопи для гармат [1].
- Далі риють укриття для особового складу та боєприпасів [2].
- Наприкінці маскують позицію місцевими матеріалами [2].

## Укриття для особового складу
- Щілини відривають поблизу гармат для швидкого укриття обслуги [1].
- Бліндажі обладнують для відпочинку та обігріву особового складу [1].
- Перекриття укриттів посилюють колодами й ґрунтом [2].

## Маскування вогневої позиції
- Маскувальні сітки натягують над гарматами й технікою [2].
- Сліди руху техніки до позиції ретельно приховують [2].
- Демаскувальні ознаки перевіряють спостереженням з боку противника [1].
- Хибні позиції відволікають розвідку противника [1].

## Заходи безпеки під час робіт
- Роботи ведуть лише справним шанцевим інструментом [1].
- Стінки котлованів укріплюють, щоб запобігти обвалам [2].
- Під час робіт виставляють спостерігачів за повітрям [2].

## Порівняння укриттів
| Укриття | Призначення | Захист |
| --- | --- | --- |
| Щілина | Швидке укриття обслуги | Від уламків [1] |
| Бліндаж | Відпочинок і обігрів | Від уламків і куль [1] |
| Погріб | Зберігання боєприпасів | Від уламків і вогню [2] |

## Питання для самоперевірки
- Навіщо обладнують вогневу позицію? — Щоб підвищити живучість батареї [1]
- З чого починають обладнання позиції? — З окопів для гармат [1]
- Як приховують сліди руху техніки? — Маскують місцевими матеріалами [2]
"""

TOPO = """# Топогеодезична прив'язка вогневої позиції

## Що включає прив'язка
- Визначення прямокутних координат (X, Y) і висоти точки стояння основної гармати [1].
- Визначення кутомірів з точки стояння основної гармати на точки наводки [1].
- Визначення дирекційних кутів орієнтирних напрямків [2].

## Порядок дій старшого офіцера батареї
- Ставить завдання оператору-топогеодезисту й визначає основний напрямок стрільби [1].
- Контролює рух командирської машини за навігаційною апаратурою [1].
- Визначає координати вогневої позиції або ставить завдання командиру взводу [2].

## Способи визначення координат
| Спосіб | Засоби | Точність |
| --- | --- | --- |
| За картою | Карта, прилади | Низька |
| Полярний спосіб | ПАБ-2А, далекомір | Середня |
| Бусольний хід | Бусоль, ПАБ-2А | Висока |

## Питання для самоперевірки
- Що визначають під час прив'язки? — Координати, висоту й кутоміри основної гармати [1]
- Хто ставить завдання на прив'язку? — Старший офіцер батареї [1]
- Який спосіб найточніший? — Бусольний хід [2]
"""

_STEPS = [
    "Командир батареї отримує бойове завдання та уточнює район вогневих позицій",
    "Старший офіцер батареї організовує зайняття вогневої позиції",
    "Обслуги розвантажують боєприпаси та готують гармати до стрільби",
    "Топогеодезична прив'язка визначає координати основної гармати",
    "Обчислювачі готують установки для стрільби за даними розвідки",
    "Командири гармат доповідають про готовність до відкриття вогню",
    "Батарея відкриває вогонь за командою старшого офіцера",
]
DUTIES_TITLE = "Обов'язки номерів обслуги гаубиці під час підготовки та ведення її вогню"
_DUTY = ("перевіряє справність свого обладнання, доповідає командиру гармати про готовність "
         "і виконує команди без затримки та без зайвих запитань")
_ANSWER = ("Він організовує роботу обслуг, перевіряє установки для стрільби, контролює витрату "
           "боєприпасів, доповідає командиру батареї про готовність і стежить за дотриманням "
           "заходів безпеки на вогневій позиції")
# Два речення, понад 220 знаків: звичайний абзац такої довжини ріжеться на тези.
QUOTE = ("Артилерія — бог війни. Її сила полягає не лише в калібрі гармат, а насамперед у точності "
         "підготовки даних для стрільби, злагодженості обслуг, надійності зв'язку з командиром і "
         "вмінні командирів швидко ухвалювати рішення, коли кожна секунда вирішує долю бою [1].")
DUTIES = "\n".join(f"- Номер обслуги {n} {_DUTY} [{1 + n % 2}]." for n in range(1, 15))
QUIZ = "\n".join(f"- Що робить старший офіцер батареї на етапі {n}? — {_ANSWER} [{1 + n % 2}]"
                 for n in range(1, 6))
# Усі макети в одній колоді й усе, що ділиться на слайди.
STRESS = "\n\n".join([
    "# Організація та ведення вогню артилерійської батареї в умовах обмеженого часу",
    "## Порядок підготовки батареї до стрільби\n"
    + "\n".join(f"{n}. {step} [{2 - n % 2}]." for n, step in enumerate(_STEPS, start=1)),
    "## Можливості батареї\n- Дальність стрільби до 15 км [1]\n- Імовірність ураження цілі 90 % [2]\n"
    "- Час розгортання 2–3 хв [1]",
    "## Основні поняття\n"
    "- **Вогнева позиція** — ділянка місцевості для розміщення гармат [1].\n"
    "- **Командно-спостережний пункт** — місце командира для керування вогнем [1].\n"
    "- **Основний напрямок стрільби** — напрямок у середину смуги вогню [2].\n"
    "- **Точка наводки** — віддалений предмет для кутомірної наводки [2].",
    "## Етапи заняття позиції\n### Розвідка позиції\n- Оглядають місцевість і визначають місця гармат [1]\n"
    "- Перевіряють підходи та маскувальні властивості [2]\n### Зайняття позиції\n"
    "- Гармати встановлюють на визначені місця [1]\n- Обслуги готують укриття і боєприпаси [2]",
    f"## Влучний вислів\n> {QUOTE}",
    f"## {DUTIES_TITLE}\n{DUTIES}",
    "## Таблиця цілей\n| Ціль | Опис | Дальність, км | Вид вогню |\n| --- | --- | --- | --- |\n"
    + "\n".join(f"| Ціль {n} | Піхота в окопах на висоті {100 + n} | {8 + n},{n} | Зосереджений вогонь [1] |"
                for n in range(1, 15)),
    f"## Питання для самоперевірки\n{QUIZ}",
])


DECKS = {"topo": TOPO, "interactive": INTERACTIVE, "gemma_like": GEMMA_LIKE, "stress": STRESS}


def _deck(text: str):
    return Presentation(io.BytesIO(render(text, "pptx").data))


def _leaves(shapes):
    """Фігури слайда без груп: вміст груп (картки, рядки, кроки) — окремими фігурами."""
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _leaves(shape.shapes)
        else:
            yield shape


def _frames(shape):
    if shape.has_text_frame:
        yield shape.text_frame
    if shape.has_table:
        yield from (cell.text_frame for row in shape.table.rows for cell in row.cells)


def _kinds(text: str) -> list[tuple[str, bool]]:
    """Макет кожного слайда змісту й чи це «(продовження)»."""
    laid = render_pptx._lay_out(render_pptx._plan(parse_markdown(text, fallback_title="запасна")))
    return [(part.kind, part.plan.continuation) for _, parts in laid for part in parts]


def _is_dark(slide) -> bool:
    return slide.slide_layout.name == "Title Slide"            # титул і підсумок


@pytest.mark.parametrize(("name", "least"), [("gemma_like", 3), ("stress", 6), ("topo", 3)])
def test_layouts_vary_and_neighbours_differ(name: str, least: int) -> None:
    kinds = _kinds(DECKS[name])
    assert len({kind for kind, _ in kinds}) >= least, kinds
    for (before, _), (kind, continuation) in itertools.pairwise(kinds):
        if not continuation and kind not in ("table", "table_chart", "quiz"):
            assert kind != before, kinds


def test_plain_theses_get_more_than_bullets() -> None:
    """Тези без чисел і термінів — не самі лише маркери: рядки, сітка, кроки."""
    kinds = {kind for kind, _ in _kinds(GEMMA_LIKE)} - {"table", "quiz"}
    assert len(kinds) >= 3 and {"icon_rows", "icon_grid"} <= kinds, kinds


@pytest.mark.parametrize("name", ["topo", "interactive", "gemma_like"])
def test_titles_have_one_size_and_place(name: str) -> None:
    titles = [s.shapes.title for s in _deck(DECKS[name]).slides if not _is_dark(s)]
    sizes = {run.font.size.pt for t in titles for p in t.text_frame.paragraphs for run in p.runs}
    assert len(sizes) == 1 and min(sizes) >= 32
    assert len({(t.left, t.top, t.width) for t in titles}) == 1
    assert {t.text_frame.vertical_anchor for t in titles} == {MSO_ANCHOR.TOP}


def test_long_titles_keep_a_readable_size() -> None:
    assert len(DUTIES_TITLE) >= 70
    prs = _deck(f"# Д\n\n## {DUTIES_TITLE}\n- Теза [1]")
    title = prs.slides[1].shapes.title
    size = title.text_frame.paragraphs[0].runs[0].font.size.pt
    assert size >= 28
    assert fit.line_count(DUTIES_TITLE, size, title.width.inches, bold=True) <= 2


@pytest.mark.parametrize("name", DECKS)
def test_sizes_and_font_come_from_the_theme(name: str) -> None:
    allowed = allowed_sizes()
    geo = THEME.geometry
    for number, slide in enumerate(_deck(DECKS[name]).slides, start=1):
        for shape in _leaves(slide.shapes):
            content = (not _is_dark(slide) and not shape.has_table
                       and shape.top.inches >= geo.content_top - 0.01
                       and Emu(shape.top + shape.height).inches <= geo.content_bottom + 0.01)
            for frame in _frames(shape):
                for run in (r for p in frame.paragraphs for r in p.runs):
                    assert run.font.name == "Calibri", (number, run.text)
                    assert run.font.size is not None and run.font.size.pt in allowed, (number, run.text)
                    if content and not MARKER_RE.fullmatch(run.text.strip()):
                        # Текст змісту слайда — не дрібніше за 14 pt (маркери [n] — дрібніше).
                        assert run.font.size.pt >= 14, (number, run.text)


def _luminance(rgb) -> float:
    def channel(value: int) -> float:
        c = value / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    red, green, blue = (channel(v) for v in rgb)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


@pytest.mark.parametrize("name", ["interactive", "gemma_like"])
def test_dark_cover_and_closing_around_light_slides(name: str) -> None:
    slides = list(_deck(DECKS[name]).slides)
    for slide in slides:
        assert slide._element.cSld.bg is not None              # тло задано явно, не з теми
    assert [_is_dark(s) for s in slides].count(True) == 2
    assert _is_dark(slides[0]) and _is_dark(slides[-2])         # підсумок — перед джерелами
    assert slides[-2].shapes.title.text_frame.text == "Запитання та обговорення"
    for slide in slides:
        rgb = slide.background.fill.fore_color.rgb
        if _is_dark(slide):
            assert _luminance(rgb) < 0.2
        else:
            assert str(rgb) == "FFFFFF"


@pytest.mark.parametrize("name", DECKS)
def test_every_slide_has_a_described_visual(name: str) -> None:
    for number, slide in enumerate(_deck(DECKS[name]).slides, start=1):
        leaves = list(_leaves(slide.shapes))
        pictures = [sh for sh in leaves if sh.shape_type == MSO_SHAPE_TYPE.PICTURE]
        assert pictures or any(sh.has_table or sh.has_chart for sh in leaves), number
        for picture in pictures:
            assert picture._element.nvPicPr.cNvPr.get("descr", "").startswith("Значок: "), number


def _visible(shape) -> bool:
    """Фігура з видимою заливкою чи контуром; написи без заливки й картинки — ні."""
    if shape.shape_type == MSO_SHAPE_TYPE.PICTURE or shape.has_table or shape.has_chart:
        return False
    fill, line = shape.fill.type, shape.line.fill.type
    return fill not in (None, MSO_FILL.BACKGROUND) or line not in (None, MSO_FILL.BACKGROUND)


@pytest.mark.parametrize("name", ["interactive", "gemma_like", "stress"])
def test_no_lines_or_stripes(name: str) -> None:
    prs = _deck(DECKS[name])
    for number, slide in enumerate(prs.slides, start=1):
        for shape in filter(_visible, _leaves(slide.shapes)):
            short, long = sorted((shape.width, shape.height))
            assert not (short < Inches(0.15) and long > 8 * short), (number, shape.name)
            spans = shape.width >= 0.9 * prs.slide_width or shape.height >= 0.9 * prs.slide_height
            assert not (spans and short < Inches(0.5)), (number, shape.name)


def _marked(shape, paragraph) -> bool:
    """Абзац із маркером чи номером: власним або успадкованим від макета (тези в плейсхолдері)."""
    tags = {child.tag.rsplit("}", 1)[-1] for child in paragraph._p.pPr}
    if tags & {"buChar", "buAutoNum"}:
        return True
    return "buNone" not in tags and shape.is_placeholder and shape.placeholder_format.idx == 1


@pytest.mark.parametrize("name", ["gemma_like", "stress"])
def test_hanging_indent_only_on_marked_paragraphs(name: str) -> None:
    geo = THEME.geometry
    marked = 0
    for slide in _deck(DECKS[name]).slides:
        for shape in filter(lambda sh: sh.has_text_frame, _leaves(slide.shapes)):
            # Порожній абзац кола чи панелі рендерер не пише — його не перевіряємо.
            for paragraph in filter(lambda p: p.runs, shape.text_frame.paragraphs):
                p_pr = paragraph._p.pPr
                indent = (p_pr.get("marL"), p_pr.get("indent"))
                if _marked(shape, paragraph):
                    marked += 1
                    level = paragraph.level
                    expected = (str(Inches(geo.mar_l[level])), str(Inches(geo.indent[level])))
                    assert indent == expected, shape.name
                else:     # заголовки, картки, рядки, підписи, джерела — без висячого відступу
                    assert indent == ("0", "0"), (shape.name, paragraph.text)
    assert marked


def test_long_bullets_continue_on_three_slides_with_one_size() -> None:
    prs = _deck(f"# Д\n\n## {DUTIES_TITLE}\n{DUTIES}")
    slides = [s for s in prs.slides if s.shapes.title.text_frame.text.startswith(DUTIES_TITLE)]
    assert len(slides) == 3
    assert [s.shapes.title.text_frame.text.endswith("(продовження)") for s in slides] == [False, True, True]
    texts = [p.text for s in slides for p in s.placeholders[1].text_frame.paragraphs]
    assert [t.split()[2] for t in texts] == [str(n) for n in range(1, 15)]   # кожна теза — раз, по порядку
    sizes = {r.font.size.pt for s in slides for p in s.placeholders[1].text_frame.paragraphs
             for r in p.runs if not MARKER_RE.fullmatch(r.text.strip())}
    assert len(sizes) == 1


def test_long_table_continues_with_header_and_one_size() -> None:
    long = "Піхота в окопах на висоті поблизу лісосмуги, спостерігається рух колісної техніки до переправи"
    rows = "\n".join(f"| Ціль {n} | {long} | {8 + n},{n} | Зосереджений вогонь батареї по площі [1] |"
                     for n in range(1, 15))
    prs = _deck(f"# Д\n\n## Таблиця цілей\n| Ціль | Опис | Дальність, км | Вид вогню |\n"
                f"| --- | --- | --- | --- |\n{rows}")
    parts = [(s, sh.table) for s in prs.slides for sh in s.shapes if sh.has_table]
    assert len(parts) >= 2
    assert [s.shapes.title.text_frame.text for s, _ in parts] == (
        ["Таблиця цілей"] + ["Таблиця цілей (продовження)"] * (len(parts) - 1))
    assert all(t.cell(0, 0).text == "Ціль" for _, t in parts)
    assert [t.cell(r, 0).text for _, t in parts for r in range(1, len(t.rows))] == [
        f"Ціль {n}" for n in range(1, 15)]
    sizes = {run.font.size.pt for _, t in parts for row in t.rows for cell in row.cells
             for p in cell.text_frame.paragraphs for run in p.runs
             if not MARKER_RE.fullmatch(run.text.strip())}
    assert len(sizes) == 1


def test_five_long_questions_go_three_then_two() -> None:
    prs = _deck(f"# Д\n\n## Питання для самоперевірки\n{QUIZ}")
    quiz = [s for s in prs.slides if s.shapes.title.text_frame.text.startswith("Питання для самоперевірки")]
    questions = [[t for t in _slide_texts(s) if t[:1].isdigit() and ". Що робить" in t] for s in quiz]
    assert [len(q) for q in questions] == [3, 2]
    assert [q.split(".")[0] for group in questions for q in group] == ["1", "2", "3", "4", "5"]


def test_long_quote_is_one_quote_not_theses() -> None:
    prs = _deck(f"# Д\n\n## Влучний вислів\n> {QUOTE}")
    slide = prs.slides[1]
    paragraphs = [p for sh in _leaves(slide.shapes) if sh.has_text_frame for p in sh.text_frame.paragraphs
                  if "Артилерія" in p.text or "Її сила" in p.text]
    assert len(paragraphs) == 1                                   # обидва речення — в одному абзаці
    assert paragraphs[0].text.startswith("Артилерія — бог війни. Її сила")
    assert all(r.font.italic for r in paragraphs[0].runs if not MARKER_RE.fullmatch(r.text.strip()))


def test_numeric_table_gets_a_native_bar_chart() -> None:
    prs = _deck("# Д\n\n## Дальність стрільби гармат\n| Калібр | Дальність, км |\n| --- | --- |\n"
                "| 122 мм | 15,3 [1] |\n| 152 мм | 17,4 [1] |\n| 155 мм | 24 [2] |\n| 203 мм | 37,5 [2] |")
    slide = prs.slides[1]
    tables = [sh for sh in slide.shapes if sh.has_table]
    charts = [sh for sh in slide.shapes if sh.has_chart]
    assert len(tables) == 1 and len(charts) == 1
    assert charts[0].left > tables[0].left + tables[0].width            # праворуч від таблиці
    assert charts[0]._element.nvGraphicFramePr.cNvPr.get("descr")
    chart = charts[0].chart
    assert not chart.has_legend
    assert not chart.value_axis.has_major_gridlines
    (series,) = chart.plots[0].series
    assert list(series.values) == [15.3, 17.4, 24.0, 37.5]
    assert list(chart.plots[0].categories) == ["122 мм", "152 мм", "155 мм", "203 мм"]
    assert str(series.format.fill.fore_color.rgb) == THEME.palette.primary
    assert chart.plots[0].has_data_labels


def test_short_block_sits_at_the_optical_centre() -> None:
    """Короткий блок — в оптичному центрі поля, а не впритул під заголовком (AL-R-1):
    над ним частка `optical_share` вільного місця, під ним решта. Заголовок не рухається."""
    geo = THEME.geometry
    prs = _deck("# Д\n\n## Призначення укриттів\n- Щілини захищають обслугу [1]\n"
                "- Бліндажі дають відпочинок [1]\n- Погреби бережуть боєприпаси [2]")
    slide = prs.slides[1]
    rows = [sh for sh in slide.shapes if sh.shape_type == MSO_SHAPE_TYPE.GROUP]
    assert len(rows) == 3
    above = min(sh.top for sh in rows) - Inches(geo.content_top)
    below = Inches(geo.content_bottom) - max(sh.top + sh.height for sh in rows)
    assert above > 0 and below > 0
    assert abs(above / (above + below) - geo.optical_share) < 0.01
    assert slide.shapes.title.top == Inches(geo.title_top)


@pytest.mark.parametrize(("name", "title", "step", "acceptable"), [
    # «Черговість робіт» — перелік, а не ламана лінія графіка (MQ-D2).
    ("gemma_like", "Порядок дій під час обладнання позиції", 0, {"list-check", "clipboard-list"}),
    # «Координати вогневої позиції» — мітка на карті, а не нашивка звання (MQ-D2).
    ("topo", "Порядок дій старшого офіцера батареї", 2, {"map-pin", "current-location"}),
])
def test_step_icon_follows_the_item_in_the_deck(name: str, title: str, step: int,
                                                acceptable: set[str]) -> None:
    """Значок кроку в контексті колоди: штраф за повтори й заголовок не перебивають сам пункт."""
    pytest.importorskip("pymorphy3")
    slide = next(s for s in _deck(DECKS[name]).slides
                 if s.shapes.title is not None and s.shapes.title.text == title)
    names = [sh.name.removeprefix("Значок ") for sh in _leaves(slide.shapes) if sh.name.startswith("Значок ")]
    assert names[step] in acceptable, names


def test_notes_hold_slide_sources_and_answers_only() -> None:
    prs = _deck(INTERACTIVE)
    by_title = {s.shapes.title.text_frame.text: s for s in prs.slides}
    notes = by_title["Обов'язки СОБ"].notes_slide.notes_text_frame.text
    assert notes.startswith("Джерела слайда:")
    assert "[1] boyova Trofymenko, с. 93" in notes and "[2] Бойовий статут артилерії, с. 15" in notes
    quiz = by_title["Питання для самоперевірки"].notes_slide.notes_text_frame.text
    assert "1. Ділянка місцевості для ведення вогню [2]" in quiz and "2. Старший офіцер батареї [2]" in quiz
    plain_deck = _deck("# Д\n\n## Розділ\n- Перша теза без посилання\n- Друга теза без посилання")
    content = plain_deck.slides[1]
    assert not content.has_notes_slide or not content.notes_slide.notes_text_frame.text


def test_export_stays_offline() -> None:
    """Правило 1 контракту: експорт не ходить у мережу — ні імпортом, ні під гардом."""
    root = Path(render_pptx.__file__).parent
    banned = {"httpx", "urllib", "urllib3", "requests", "socket", "http", "aiohttp"}
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            else:
                continue
            assert not {name.split(".")[0] for name in names} & banned, (path.name, names)
    # Гард ставиться на весь процес — тому окремий процес, а не цей.
    code = ("import sys\nfrom datetime import date\nfrom app import net_guard\nnet_guard.install()\n"
            "from app.export.outline import parse_markdown\n"
            "from app.export.render import SourceRef, render_document\n"
            "text = sys.stdin.buffer.read().decode('utf-8')\n"
            "sources = {1: SourceRef(1, 'a', 'с. 1'), 2: SourceRef(2, 'b', 'с. 2')}\n"
            "out = render_document(parse_markdown(text, fallback_title='x'), 'pptx', sources, "
            "today=date(2026, 11, 23))\n"
            "print(sorted(out.stats.items()))\n")
    out = subprocess.run([sys.executable, "-c", code], input=INTERACTIVE.encode("utf-8"),
                         capture_output=True, check=True)
    assert out.stdout.decode().strip() == "[('questions', 2), ('slides', 4)]"
