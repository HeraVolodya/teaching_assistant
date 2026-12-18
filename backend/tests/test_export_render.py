"""Збирання .pptx / .docx / .xlsx і перевідкриття тими самими бібліотеками.

Перевідкриття — не формальність: файл, який python-pptx записав, а PowerPoint
не відкриє, виглядає в тестах як успіх. Тому тут читається те, що побачить
викладач: назви слайдів, стилі абзаців, комірки, список джерел.
"""

from __future__ import annotations

import ast
import io
import itertools
import re
import statistics
import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
from docx import Document
from openpyxl import load_workbook
from pptx import Presentation
from pptx.enum.dml import MSO_FILL
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Emu, Inches

from app.export import audit, fit, layout, render_pptx
from app.export.outline import MARKER_RE, markers, parse_markdown
from app.export.render import MEDIA_TYPES, SourceRef, cited_sources, document_filename, render_document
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


GEMMA_ASSERT = """# Інженерне обладнання вогневої позиції

## Обладнана позиція зберігає живучість батареї
- Інженерне обладнання підвищує живучість батареї під час бою [1].
- Укриття захищають особовий склад від уламків і стрілецької зброї [1].
- Підготовлена позиція скорочує час на відкриття вогню [2].

## Порядок обладнання починається з окопів для гармат
1. Командир визначає черговість робіт і розподіляє обов'язки [1].
2. Обслуги обладнують окопи для гармат [1].
3. Далі риють укриття для особового складу та боєприпасів [2].
4. Наприкінці маскують позицію місцевими матеріалами [2].

## Кожне укриття має своє призначення
- **Щілина** — швидке укриття обслуги поблизу гармати [1].
- **Бліндаж** — відпочинок і обігрів особового складу [1].
- **Погріб** — зберігання боєприпасів [2].

## Перекриття посилюють колодами й ґрунтом
- Колоди кладуть щільно, без проміжків [2].
- На перекриття насипають ґрунт товщиною до 1,5 м [2].
- Ґрунт утрамбовують шарами [1].
- Вхід до укриття прикривають від уламків [1].

## Маскування приховує позицію від розвідки
- Маскувальні сітки натягують над гарматами й технікою [2].
- Сліди руху техніки до позиції ретельно приховують [2].
- Хибні позиції відволікають розвідку противника [1].

## Бліндаж захищає і від уламків, і від куль
| Укриття | Призначення | Захист |
| --- | --- | --- |
| Щілина | Швидке укриття обслуги | Від уламків [1] |
| Бліндаж | Відпочинок і обігрів | Від уламків і куль [1] |
| Погріб | Зберігання боєприпасів | Від уламків і вогню [2] |

## Головне
- Обладнана позиція підвищує живучість батареї [1].
- Роботи починають з окопів для гармат і завершують маскуванням [1].
- Кожне укриття має своє призначення й рівень захисту [2].

## Питання для самоперевірки
- З чого починають обладнання позиції? — З окопів для гармат [1]
- Для чого обладнують бліндаж? — Для відпочинку та обігріву особового складу [1]
- Яку товщину ґрунту насипають на перекриття? — До 1,5 м [2]
"""

DECKS = {"topo": TOPO, "interactive": INTERACTIVE, "gemma_like": GEMMA_LIKE, "stress": STRESS,
         "gemma_assert": GEMMA_ASSERT}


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


def content_area(slide) -> tuple[float, float]:
    """Поле змісту слайда в дюймах (верх, низ): від низу заголовка + `gap_s` до `content_bottom`.
    Висота заголовка йде за його рядками, тож поле в кожного слайда своє (AL-P-10)."""
    geo = THEME.geometry
    title = slide.shapes.title
    return Emu(title.top + title.height).inches + geo.gap_s, geo.content_bottom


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
    assert len(sizes) == 1 and min(sizes) >= THEME.type.title[-1]
    assert len({(t.left, t.top, t.width) for t in titles}) == 1
    assert {t.text_frame.vertical_anchor for t in titles} == {MSO_ANCHOR.TOP}


def test_long_titles_keep_a_readable_size() -> None:
    assert len(DUTIES_TITLE) >= 70
    prs = _deck(f"# Д\n\n## {DUTIES_TITLE}\n- Теза [1]")
    title = prs.slides[1].shapes.title
    size = title.text_frame.paragraphs[0].runs[0].font.size.pt
    assert size >= THEME.type.title[-1]
    assert fit.line_count(DUTIES_TITLE, size, title.width.inches, bold=True) <= 2


@pytest.mark.parametrize("name", DECKS)
def test_sizes_and_font_come_from_the_theme(name: str) -> None:
    allowed = allowed_sizes()
    scale = THEME.type
    dense = _dense_slides(DECKS[name])
    for number, slide in enumerate(_deck(DECKS[name]).slides, start=1):
        top, bottom = content_area(slide) if not _is_dark(slide) else (0, 0)
        for shape in _leaves(slide.shapes):
            content = (not _is_dark(slide)
                       and shape.top.inches >= top - 0.01
                       and Emu(shape.top + shape.height).inches <= bottom + 0.01)
            for frame in _frames(shape):
                caption = frame.text.startswith("Рис.:")
                floor = (scale.table if shape.has_table else scale.caption if caption else scale.body)[-1]
                if number in dense and not caption:
                    floor = scale.body_dense           # щільна частина розділу чи таблиці (R3-10, R3-11)
                for run in (r for p in frame.paragraphs for r in p.runs):
                    assert run.font.name == "Calibri", (number, run.text)
                    assert run.font.size is not None and run.font.size.pt in allowed, (number, run.text)
                    if content and not MARKER_RE.fullmatch(run.text.strip()):
                        # Текст змісту — не дрібніше за нижній щабель своєї шкали (маркери [n] — дрібніше).
                        assert run.font.size.pt >= floor, (number, run.text)


def _dense_slides(text: str) -> set[int]:
    """Номери слайдів на щільному кеглі `body_dense` (R3-10)."""
    outline = parse_markdown(text, fallback_title="запасна")
    _, _, placed = render_pptx._render(outline, SOURCES, cited_sources(outline, SOURCES), day="23.11.2026")
    return {p.number for p in placed if p.dense}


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
            descr = picture._element.nvPicPr.cNvPr.get("descr", "")
            assert descr.startswith(("Значок: ", "Рисунок із джерела: ")), number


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
    assert len(slides) >= 3
    assert [s.shapes.title.text_frame.text.endswith("(продовження)") for s in slides] == (
        [False] + [True] * (len(slides) - 1))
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
    assert [len(q) for q in questions] in ([3, 2], [2, 2, 1])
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
                "- Бліндажі дають відпочинок [1]")
    slide = prs.slides[1]
    rows = [sh for sh in slide.shapes if sh.shape_type == MSO_SHAPE_TYPE.GROUP]
    assert len(rows) == 2
    top, bottom = content_area(slide)
    above = min(sh.top for sh in rows) - Inches(top)
    below = Inches(bottom) - max(sh.top + sh.height for sh in rows)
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


# ------------------------------------------ густота, ритм, візуал (раунд 2)
# Заморожені смуги медіани `used` (G0): колоди з еталоном — свої, решта — спільна.
FILL_BANDS = {"gemma_like": (0.531, 0.731), "topo": (0.531, 0.731), "gemma_assert": (0.560, 0.760)}
POOLED_BAND = THEME.fill.band                 # (0.533, 0.733): тест і рендерер — одне джерело
CHROME_TITLES = ("Зміст", "Джерела", "Джерела (продовження)")
RHYTHM = (THEME.geometry.inner_gap, THEME.geometry.gap_s, THEME.geometry.gap_l)
_MARKER_START = re.compile(r"^\[\d")


def _placed(text: str) -> list[audit.Placed]:
    outline = parse_markdown(text, fallback_title="запасна")
    _, _, placed = render_pptx._render(outline, SOURCES, cited_sources(outline, SOURCES), day="23.11.2026")
    return placed


def _light_content(prs):
    """Світлі слайди змісту без службових (як у deck_metrics.py)."""
    for number, slide in enumerate(prs.slides, start=1):
        if not _is_dark(slide) and slide.shapes.title.text_frame.text not in CHROME_TITLES:
            yield number, slide


@pytest.mark.parametrize("name", DECKS)
def test_slides_are_filled_like_claude_decks(name: str) -> None:
    """G3: слайд змісту заповнений не менше `Fill.min_slide` або позначений `sparse_unavoidable`;
    медіана колоди (без неуникно розріджених, G0-3) — у замороженій смузі."""
    fill = THEME.fill
    placed = _placed(DECKS[name])
    unavoidable = {f.slide for f in audit.check(placed) if f.code == "sparse_unavoidable"}
    for p in placed:
        if p.kind not in fill.exempt and not p.continuation:
            share = audit.used(p)
            assert share >= fill.min_slide or p.number in unavoidable, (p.number, p.kind, share)
    values = [audit.used(p) for p in placed if p.kind not in fill.exempt and p.number not in unavoidable]
    low, high = FILL_BANDS.get(name, POOLED_BAND)
    assert low <= statistics.median(values) <= high, values


def _overlaps(a, b) -> bool:
    return a.left < b.left + b.width and b.left < a.left + a.width and a.top < b.top + b.height \
        and b.top < a.top + a.height


@pytest.mark.parametrize("name", DECKS)
def test_no_empty_panels(name: str) -> None:
    """G7: заливка-прямокутник на ≥ 12 % слайда завжди несе текст (визначення deck_metrics.py)."""
    prs = _deck(DECKS[name])
    floor = 0.12 * prs.slide_width * prs.slide_height
    for number, slide in enumerate(prs.slides, start=1):
        leaves = list(_leaves(slide.shapes))
        texts = [sh for sh in leaves if sh.has_text_frame and sh.text_frame.text.strip()]
        for shape in leaves:
            if (shape.shape_type != MSO_SHAPE_TYPE.AUTO_SHAPE or shape.width * shape.height < floor
                    or shape.auto_shape_type not in (MSO_SHAPE.RECTANGLE, MSO_SHAPE.ROUNDED_RECTANGLE)
                    or shape.fill.type != MSO_FILL.SOLID):
                continue
            covered = shape in texts or any(_overlaps(shape, t) for t in texts if t is not shape)
            assert covered, (number, shape.name)


@pytest.mark.parametrize("name", DECKS)
def test_every_content_slide_has_a_dominant_visual(name: str) -> None:
    """G4: рисунок, таблиця чи діаграма, кегль ≥ 60, або коло чи значок на ≥ 15 % висоти вікна."""
    prs = _deck(DECKS[name])
    for number, slide in _light_content(prs):
        title = slide.shapes.title
        window = 0.9 * prs.slide_height - (title.top + title.height)
        leaves = list(_leaves(slide.shapes))
        big_run = any(r.font.size and r.font.size.pt >= 60 for sh in leaves if sh.has_text_frame
                      for p in sh.text_frame.paragraphs for r in p.runs)
        round_or_picture = [sh for sh in leaves if sh.shape_type == MSO_SHAPE_TYPE.PICTURE or (
            sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE and sh.auto_shape_type == MSO_SHAPE.OVAL)]
        dominant = any(min(sh.width, sh.height) >= 0.15 * window for sh in round_or_picture)
        assert big_run or dominant or any(sh.has_table or sh.has_chart for sh in leaves), number


def test_titles_drop_one_trailing_period() -> None:
    """A-15: заголовок-речення без крапки наприкінці; «…» і «..» лишаються."""
    assert render_pptx._slide_title("Укриття захищають обслугу.") == "Укриття захищають обслугу"
    assert render_pptx._slide_title("Інші заходи…") == "Інші заходи…"
    assert render_pptx._slide_title("Тощо..") == "Тощо.."
    for name in DECKS:
        titles = [s.shapes.title.text_frame.text for s in _deck(DECKS[name]).slides if s.shapes.title]
        assert not [t for t in titles if t.endswith(".") and not t.endswith("..")], name


def test_takeaways_and_stat_callout_render_and_animate() -> None:
    """«Головне» — рядок на висновок (галочка в колі й текст), клік на рядок; число з тезами —
    тези ліворуч по абзацу на клік, потім група з числом праворуч."""
    by_title = {s.shapes.title.text_frame.text: s for s in _deck(GEMMA_ASSERT).slides}
    takeaways = by_title["Головне"]
    rows = [sh for sh in takeaways.shapes if sh.shape_type == MSO_SHAPE_TYPE.GROUP]
    assert len(rows) == 3 and _clicks(takeaways) == 3
    assert [sh.name for sh in _leaves(takeaways.shapes) if sh.name.startswith("Значок ")] == (
        ["Значок circle-check"] * 3)
    sizes = {r.font.size.pt for row in rows for sh in row.shapes if sh.has_text_frame
             for p in sh.text_frame.paragraphs for r in p.runs if not MARKER_RE.fullmatch(r.text.strip())}
    assert sizes <= set(THEME.type.takeaway)
    callout = by_title["Перекриття посилюють колодами й ґрунтом"]
    assert _clicks(callout) == 4                                     # 3 тези + група з числом
    (group,) = [sh for sh in callout.shapes if sh.shape_type == MSO_SHAPE_TYPE.GROUP]
    value = next(sh for sh in group.shapes if sh.has_text_frame and sh.text_frame.text == "до\xa01,5\xa0м")
    run = value.text_frame.paragraphs[0].runs[0]
    assert run.font.size.pt in THEME.type.stat and str(run.font.color.rgb) == THEME.palette.primary
    assert any(sh.shape_type == MSO_SHAPE_TYPE.PICTURE for sh in group.shapes)


def test_assertion_headlines_fit_two_lines_at_a_large_size() -> None:
    """G6: заголовки-твердження вміщуються у два рядки, кегль колоди ≥ нижнього щабля шкали."""
    for _, slide in _light_content(_deck(GEMMA_ASSERT)):
        title = slide.shapes.title
        size = title.text_frame.paragraphs[0].runs[0].font.size.pt
        assert size >= THEME.type.title[-1]
        assert fit.line_count(title.text_frame.text, size, title.width.inches, bold=True) <= 2


def test_title_is_at_least_two_and_a_quarter_body() -> None:
    """G2b: найменший заголовок ≥ 2,25 × найбільшого основного тексту (SKILL)."""
    assert THEME.type.title[-1] / THEME.type.body[0] >= 2.25


@pytest.mark.parametrize("name", DECKS)
def test_vertical_gaps_follow_the_rhythm(name: str) -> None:
    """G3c: проміжки між рядами фігур верхнього рівня — лише inner_gap, gap_s чи gap_l
    (± 0.05; як у deck_metrics.py); решта місця — оптичний відступ над блоком."""
    prs = _deck(DECKS[name])
    height = prs.slide_height
    for number, slide in _light_content(prs):
        title = slide.shapes.title
        top, bottom = Emu(title.top + title.height).inches, 0.9 * Emu(height).inches
        spans = sorted((Emu(sh.top).inches, Emu(sh.top + sh.height).inches) for sh in slide.shapes
                       if top - 0.01 <= Emu(sh.top).inches < bottom and sh.top < 0.91 * height)
        bands: list[list[float]] = []
        for a, b in spans:
            if bands and a < bands[-1][1] - 0.01:
                bands[-1][1] = max(bands[-1][1], b)
            else:
                bands.append([a, b])
        for (_, end), (start, _) in itertools.pairwise(bands):
            gap = round((start - end) / 0.05) * 0.05
            if 0 < gap <= 1.0:
                assert any(abs(gap - g) <= 0.05 + 1e-6 for g in RHYTHM), (number, round(gap, 2))


def _paragraphs(slide):
    """Абзаци тексту поза плейсхолдерами (і в клітинках таблиць): (абзац, кегль, ширина рядка, дюйми)."""
    frames = [(sh.text_frame, sh.width.inches) for sh in _leaves(slide.shapes)
              if sh.has_text_frame and not sh.is_placeholder]
    frames += [(cell.text_frame, column.width.inches) for sh in _leaves(slide.shapes) if sh.has_table
               for row in sh.table.rows for cell, column in zip(row.cells, sh.table.columns, strict=True)]
    for frame, width in frames:
        margins = Emu((frame.margin_left or 0) + (frame.margin_right or 0)).inches
        for paragraph in frame.paragraphs:
            runs = [r for r in paragraph.runs if r.font.size]
            if runs:
                yield paragraph, runs, (width - margins) * THEME.geometry.width_factor


@pytest.mark.parametrize("name", DECKS)
def test_markers_never_start_a_line(name: str) -> None:
    """Кандидат 5: перед [n] — нерозривний пробіл, тож маркер не переходить на рядок сам."""
    for slide in _deck(DECKS[name]).slides:
        for paragraph, runs, width in _paragraphs(slide):
            if "[" not in paragraph.text:
                continue
            size = max(r.font.size.pt for r in runs)
            lines = fit.wrap(paragraph.text, size, width)
            assert not any(_MARKER_START.match(line) for line in lines[1:]), (paragraph.text, lines)


@pytest.mark.parametrize("name", DECKS)
def test_words_are_never_cut(name: str) -> None:
    """Жодне слово не ширше за рядок своєї рамки: PowerPoint не ріже його навпіл
    («інструмент/ом») і не переносить саму кому чи крапку на новий рядок."""
    for slide in _deck(DECKS[name]).slides:
        for paragraph, runs, width in _paragraphs(slide):
            words = [(word, run.font.size.pt, bool(run.font.bold)) for run in runs
                     for word in re.split(r" |(?<=-)", run.text) if word]
            wide = [w for w, size, bold in words if fit.text_width_pt(w, size, bold=bold) > width * 72]
            assert not wide, (paragraph.text, wide)


# ---------------------------------------------- цілі слова в кожному макеті (AL-C-1)
# Довгі неподільні токени, як у живих колодах: складні слова, число з нерозривними
# пробілами й слово, до якого нерозривним пробілом приклеєно маркер [n] (кандидат 5).
_NUMBER = "1\u00a0234\u00a0567\u00a0890"
_LONG = [
    "Забезпечення топогеодезичного [12] прив'язування позицій",
    "Загальновійськового бою командир визначає порядок [3]",
    f"Контрбатарейної боротьби дальність {_NUMBER} [2]",
    "Електронно-обчислювальної техніки найвисокоточнішого розрахунку [4]",
]
_FORCED = "Довгі слова"
_BODIES = {
    "cards": ["Топогеодезичного [12] — прив'язування найвисокоточнішого [3] розрахунку",
              "Загальновійськового [3] — бою командир визначає порядок",
              f"Контрбатарейної [2] — боротьби дальність {_NUMBER} [2]"],
    "icon_grid": _LONG[:3],
    "stats": [f"Дальність {_NUMBER} км топогеодезичного [12]", "Швидкість 90 км контрбатарейної [2]",
              "Час 15 хв загальновійськового [3]", "Точність 5 м найвисокоточнішого [4]"],
    "two_column": ["**Топогеодезичне забезпечення**", _LONG[0], _LONG[2], "**Загальновійськовий бій**",
                   _LONG[1], _LONG[3]],
    "stat_callout": [_LONG[0], _LONG[1], "Дальність стрільби до 15 км [2]"],
}
_TABLE = ("| Показник | Значення | Примітка | Джерело |\n|---|---|---|---|\n"
          f"| Топогеодезичного прив'язування | {_NUMBER} | найвисокоточнішого | [12] |\n"
          "| Загальновійськового бою | 15 | контрбатарейної | [3] |\n"
          "| Електронно-обчислювальної техніки | 27 | найвисокоточнішого | [4] |\n")
# Таблиця для діаграми (≤ 3 стовпці): мінімуми стовпців майже на всю ліву частину слайда.
_CHART = ("| Показник | Значення | Джерело |\n|---|---|---|\n"
          f"| Топогеодезичного прив'язування найвисокоточнішого | {_NUMBER} | [12] |\n"
          "| Загальновійськового бою | 15 | [3] |\n"
          "| Електронно-обчислювальної техніки | 27 | [4] |\n")
_QUIZ = ("- Що забезпечує топогеодезичного прив'язування? — Найвисокоточнішого [12] розрахунку "
         f"контрбатарейної боротьби {_NUMBER} [2]\n")
_LAYOUTS = ["icon_rows", "icon_grid", "cards", "steps_h", "steps_v", "stats", "two_column", "takeaways",
            "stat_callout", "quote", "bullets", "bullets_r", "figure_text", "table_chart", "table", "quiz"]
# Який макет нав'язати заголовку `_FORCED`: рисунок підставляє сам рендерер на місце списку,
# а широка таблиця поруч із діаграмою має поступитися таблиці на всю ширину, не різати слова.
_FORCE = {"figure_text": "bullets", "table": "table_chart"}
_REFS = {n: SourceRef(n, "Підручник", f"с. {n}", document_id="d", stored_path="d.pdf", content_sha="ab" * 32,
                      pages=(n,)) for n in (2, 3, 4, 12)}


def _long_deck(kind: str) -> str:
    if kind in ("table_chart", "table"):
        body = _CHART if kind == "table_chart" else _TABLE
    elif kind == "quiz":
        return f"# Колода\n\n## Питання для самоперевірки\n{_QUIZ}"
    else:
        body = "".join(f"- {item}\n" for item in _BODIES.get(kind, _LONG))
    return f"# Колода\n\n## {_FORCED}\n{body}"


def _tokens(runs) -> list[tuple[str, float]]:
    """Неподільні токени абзацу з шириною в пунктах — по кеглю й жирності кожного прогону:
    перенос можливий лише на пробілі й після дефіса; [n] із NBSP — частина слова."""
    out: list[tuple[str, float]] = []
    text, width = "", 0.0
    for run in runs:
        size, bold = run.font.size.pt, bool(run.font.bold)
        for ch in run.text:
            if ch == " ":
                if text:
                    out.append((text, width))
                text, width = "", 0.0
                continue
            text, width = text + ch, width + fit.text_width_pt(ch, size, bold=bold)
            if ch == "-":
                out.append((text, width))
                text, width = "", 0.0
    if text:
        out.append((text, width))
    return out


def _lines_width(slide):
    """Усі абзаци з текстом — і в плейсхолдерах, і в комірках таблиць: (абзац, прогони, ширина рядка, pt)."""
    frames = [(sh.text_frame, sh.width) for sh in _leaves(slide.shapes) if sh.has_text_frame]
    frames += [(cell.text_frame, column.width) for sh in _leaves(slide.shapes) if sh.has_table
               for row in sh.table.rows for cell, column in zip(row.cells, sh.table.columns, strict=True)]
    for frame, width in frames:
        inner = width - (frame.margin_left or 0) - (frame.margin_right or 0)
        for paragraph in frame.paragraphs:
            runs = [r for r in paragraph.runs if r.font.size]
            p_pr = paragraph._p.pPr
            indent = int(p_pr.get("marL", "0")) if p_pr is not None else 0
            if runs:
                yield paragraph, runs, Emu(inner - indent).inches * THEME.geometry.width_factor * 72


@pytest.mark.parametrize("kind", _LAYOUTS)
def test_у_жодному_макеті_слово_не_розрізане(kind: str, monkeypatch: pytest.MonkeyPatch,
                                              tmp_path: Path) -> None:
    """Найдовше неподільне слово кожного абзацу вміщується в його рядок: макет бере менший
    кегль чи інший макет, а не ріже слово посеред («топогеодезично/го»), як `fit.wrap`.
    Слово з маркером через NBSP («слово [n]», «1 234 567 890») — одне неподільне слово."""
    from app.export import figures, layout

    choose = layout.choose
    forced = _FORCE.get(kind, kind)
    monkeypatch.setattr(layout, "choose",
                        lambda plan, **kw: forced if plan.title == _FORCED else choose(plan, **kw))
    if kind == "figure_text":
        from PIL import Image

        buffer = io.BytesIO()
        Image.linear_gradient("L").resize((300, 200)).convert("RGB").save(buffer, format="PNG")
        image = tmp_path / "p12-1.png"
        image.write_bytes(buffer.getvalue())
        figure = figures.Figure(image, 300, 200, _REFS[12], 12, "k", buffer.getvalue())
        monkeypatch.setattr(figures, "available", lambda: True)
        monkeypatch.setattr(figures, "prepare", lambda refs: None)
        monkeypatch.setattr(figures, "find", lambda refs, used: figure if "k" not in used else None)
    outline = parse_markdown(_long_deck(kind), fallback_title="x")
    data, _, placed = render_pptx._render(outline, _REFS, cited_sources(outline, _REFS), day="01.01.2027")
    if kind in ("figure_text", "table_chart", "table", "quiz"):
        assert kind in [p.kind for p in placed], [p.kind for p in placed]
    cut = []
    for number, slide in enumerate(Presentation(io.BytesIO(data)).slides, start=1):
        for _, runs, width in _lines_width(slide):
            # Допуск 0,01 pt — округлення ширини стовпця до EMU (1 EMU ≈ 0,00008 pt).
            cut += [(number, word, round(w, 2), round(width, 2)) for word, w in _tokens(runs)
                    if w > width + 0.01]
    assert not cut, cut
    assert not [f for f in audit.check(placed) if f.code == "cut_word"]


# --------------------------------------------------- R3-10: щільний крок, записи таблиці, приріст
# 7 тез: на нижньому щаблі (19) — три слайди, на щільному (18) — два (проміжок `inner_gap` теж дає два,
# але задалеко від смуги заповнення, ARB-7); 12 коротших — три слайди за будь-якої спроби.
_DENSE_THESIS = ("Командир взводу перевіряє готовність гармат, зв'язок, маскування позиції, "
                 "запас боєприпасів, стан тягачів і роботу обслуг перед відкриттям [1]")
_LOOSE_THESIS = ("Командир взводу перевіряє готовність гармат, зв'язок, маскування позиції, "
                 "запас боєприпасів, стан тягачів і роботу [1]")


def _section_parts(items: list[str], dense: render_pptx._Dense | None) -> list:
    plan = render_pptx.SlidePlan(title="Обов'язки командира взводу", items=items)
    return render_pptx._item_parts("bullets", plan, THEME.type.title[0], numbered=False, dense=dense)


def test_щільний_кегль_лише_коли_заощаджує_слайд() -> None:
    assert len(_section_parts([_DENSE_THESIS] * 7, None)) == 3
    parts = _section_parts([_DENSE_THESIS] * 7, render_pptx._Dense(10**6))
    assert len(parts) == 2
    assert {p.size for p in parts} == {THEME.type.body_dense} and all(p.dense for p in parts)
    assert [i for p in parts for i in p.plan.items] == [_DENSE_THESIS] * 7


def test_щільний_кегль_не_береться_без_виграшу() -> None:
    budget = render_pptx._Dense(10**6)
    parts = _section_parts([_LOOSE_THESIS] * 12, budget)
    assert len(parts) == len(_section_parts([_LOOSE_THESIS] * 12, None)) == 3
    assert all(p.size >= THEME.type.body[-1] and not p.dense for p in parts)
    assert budget.used == 0


def _body_median(data: bytes, numbers: set[int]) -> float:
    """Медіана кегля тексту змісту, зважена символами (без заголовків і маркерів [n]), як у G2."""
    sizes: list[tuple[float, int]] = []
    for number, slide in enumerate(Presentation(io.BytesIO(data)).slides, start=1):
        if number not in numbers:
            continue
        top, bottom = content_area(slide)
        for shape in _leaves(slide.shapes):
            if shape.top.inches < top - 0.01 or Emu(shape.top + shape.height).inches > bottom + 0.01:
                continue
            for frame in _frames(shape):
                sizes += [(r.font.size.pt, len(r.text.strip())) for p in frame.paragraphs for r in p.runs
                          if r.text.strip() and not MARKER_RE.fullmatch(r.text.strip())]
    sizes.sort()
    half, total = sum(n for _, n in sizes) / 2, 0
    for size, n in sizes:
        total += n
        if total >= half:
            return size
    return 0


def test_щільний_кегль_у_межах_бюджету_колоди() -> None:
    """Три однакові розділи — по третині символів колоди: щільним стає лише перший
    (третина ≤ 40 %), другий уже вийшов би за бюджет. Медіана тексту лишається ≥ 19."""
    body = "".join(f"- {_DENSE_THESIS}\n" for _ in range(7))
    text = "# Колода\n\n" + "\n".join(f"## Обов'язки командира взводу {n}\n{body}" for n in (1, 2, 3))
    outline = parse_markdown(text, fallback_title="x")
    data, _, placed = render_pptx._render(outline, SOURCES, cited_sources(outline, SOURCES), day="23.11.2026")
    laid = render_pptx._lay_out(render_pptx._plan(outline))
    assert [[p.dense for p in parts] for _, parts in laid] == [[True, True], [False] * 3, [False] * 3]
    assert [p.number for p in placed if p.dense] == [placed[0].number, placed[0].number + 1]
    assert _body_median(data, {p.number for p in placed}) >= THEME.type.body[-1]


# Таблиця, чий рядок не вміщується на слайд навіть сам (комірки 96–177 знаків, заголовок у два рядки).
_RECORDS_TITLE = "Таблиця: відмінності в розпорядженнях посадових осіб батареї (приклади)"
_RECORDS = [
    ["**Основні дії**",
     "Уточнює обсяг інженерних робіт, їх послідовність і потребу в силах та засобах для обладнання [1]",
     "Намічає послідовність інженерного обладнання позиції, ставить завдання підлеглим і складає схему "
     "протитанкового вогню [2]",
     "Визначає завдання батареї і взводу, місце командно-спостережного пункту, району позицій і маршрут "
     "висування [3]"],
    ["**Обладнання**",
     "Обладнання виконується так, щоб забезпечувалися постійна бойова готовність і захист від усіх засобів "
     "ураження [1]",
     "Визначає позиції гармат, сектори обстрілу, порядок відкриття вогню по танках та інших броньованих "
     "машинах противника, місця розташування тягачів і машин для боєприпасів [2] ([3])",
     "Уточнює місце командно-спостережного пункту, району позицій, маршрут висування і порядок "
     "переміщення [3]"],
]
_RECORDS_HEADER = ["Об'єкт", "Старший офіцер батареї (загально)", "Командир протитанкового взводу",
                   "Командир взводу управління"]


def test_рядок_вищий_за_слайд_робить_таблицю_записами() -> None:
    rows = "".join(f"| {' | '.join(row)} |\n" for row in _RECORDS)
    text = (f"# Колода\n\n## Вступ\n- Коротко про головне [1]\n\n## {_RECORDS_TITLE}\n"
            f"| {' | '.join(_RECORDS_HEADER)} |\n|---|---|---|---|\n{rows}\n## Висновок\n- Підсумок [2]\n")
    outline = parse_markdown(text, fallback_title="x")
    data, _, placed = render_pptx._render(outline, SOURCES, cited_sources(outline, SOURCES), day="23.11.2026")
    slides = list(Presentation(io.BytesIO(data)).slides)
    numbers = [n for n, s in enumerate(slides, start=1)
               if s.shapes.title.text_frame.text.startswith(_RECORDS_TITLE.removesuffix(")"))]
    assert len(numbers) >= 2
    # Заголовок продовження продовжує дужку, а не додає другу пару (MQ-D3).
    titles = [slides[n - 1].shapes.title.text_frame.text for n in numbers[1:]]
    assert titles == [_RECORDS_TITLE.removesuffix(")") + ", продовження)"] * len(titles)
    assert {p.kind for p in placed if p.number in numbers} <= {"bullets", "bullets_r"}
    assert not [s for s in slides if any(sh.has_table for sh in s.shapes)]
    by_slide = [[(p.level, " ".join(p.text.replace("\xa0", " ").split()))
                 for p in slides[n - 1].placeholders[1].text_frame.paragraphs] for n in numbers]
    paragraphs = [text for slide in by_slide for _, text in slide]
    owner = {}
    for row in _RECORDS:
        head = row[0].replace("**", "")
        for column, cell in enumerate(row):
            text = cell.replace("**", "")
            expected = f"{_RECORDS_HEADER[column]}: {text}"             # голова — із шапкою стовпця (AL-C-9)
            assert paragraphs.count(expected) == 1, expected            # кожна комірка — рівно раз
            assert all(f"[{m}]" in expected for m in markers(cell))      # з маркерами [n]
            owner[expected] = head
    # Частина, що починається посеред запису, першим рядком повторює його голову (AL-C-8).
    repeated = 0
    for slide in by_slide:
        (level, first), (_, second) = slide[0], slide[1]
        assert level == 0, first                                         # не поле без своєї голови
        if first.endswith("(продовження)"):
            assert first == f"{_RECORDS_HEADER[0]}: {owner[second]} (продовження)"
            repeated += 1
    assert repeated >= 1
    assert len(paragraphs) == sum(len(row) for row in _RECORDS) + repeated
    assert not [f for f in audit.check(placed) if f.code == "overflow"]


def test_записи_зберігають_маркери_шапки_й_перший_стовпець() -> None:
    """Шапка першого стовпця — на голові запису; маркери [n] шапки — один раз, у першій мітці
    свого стовпця; маркери комірок — усюди (AL-C-9)."""
    header = ["Об'єкт [1]", "Дія [2]", "Строк"]
    rows = [["**Позиція**", "Окопати гармати [3]", "2 год"], ["Укриття", "Перекрити колодами [1]", ""]]
    items, groups = render_pptx._records(header, rows)
    sub = render_pptx.SUB
    assert items == ["**Об'єкт [1]: Позиція**", f"{sub}Дія [2]: Окопати гармати [3]", f"{sub}Строк: 2 год",
                     "**Об'єкт: Укриття**", f"{sub}Дія: Перекрити колодами [1]"]
    assert groups == [0, 0, 0, 1, 1]


def test_запис_не_ділиться_між_слайдами_якщо_вміщується() -> None:
    """Групи пунктів (записи таблиці) не розриваються: поділ — лише між ними."""
    item = "Командир взводу перевіряє готовність гармат, зв'язок і маскування позиції [1]"
    items = [f"**Запис {n}**" if k == 0 else f"{render_pptx.SUB}{item}" for n in range(3) for k in range(3)]
    groups = [n for n in range(3) for _ in range(3)]
    plan = render_pptx.SlidePlan(title="Записи", items=items)
    loose = render_pptx._item_parts("bullets", plan, THEME.type.title[0], numbered=False)
    parts = render_pptx._item_parts("bullets", plan, THEME.type.title[0], numbered=False, groups=groups)
    assert [len(p.plan.items) for p in loose] == [5, 4]                   # без груп запис 2 розірвано б
    assert [len(p.plan.items) for p in parts] == [6, 3]


def test_звичайна_таблиця_лишається_таблицею() -> None:
    for name in ("gemma_like", "topo"):
        assert "table" in [kind for kind, _ in _kinds(DECKS[name])], name
        tables = [sh.table for s in _deck(DECKS[name]).slides for sh in s.shapes if sh.has_table]
        assert len(tables) == 1 and len(tables[0].rows) >= 3, name
        # G8 заморожено: таблиця фікстури не щільна, кегль ≥ 19, заповнення ≥ 0,55.
        (table,) = [p for p in _placed(DECKS[name]) if p.kind == "table"]
        assert not table.dense and audit.used(table) >= 0.55, name
        sizes = {r.font.size.pt for row in tables[0].rows for c in row.cells for p in c.text_frame.paragraphs
                 for r in p.runs if r.text.strip() and not MARKER_RE.fullmatch(r.text.strip())}
        assert min(sizes) >= THEME.type.table[-1], (name, sizes)


def test_кількість_слайдів_фікстур_як_у_раунді_1() -> None:
    """GR-1 (R3-10): ні вага в поділі, ні щільний крок не змінюють колод, що вміщуються."""
    counts = {"topo": 8, "interactive": 8, "gemma_like": 11, "gemma_assert": 12}   # раунд 1 (alc2)
    assert {name: len(_deck(DECKS[name]).slides) for name in counts} == counts
    assert not any(_dense_slides(DECKS[name]) for name in counts)


# ------------------------------------------- AL-C-1: кожен вимір сам бачить слово, що не вміщується
_WIDE_WORD = "Електронно-обчислювальнотопогеодезичнонайвисокоточнішого"


def _narrow(width: float = 3.0) -> render_pptx.Box:
    area = render_pptx._area("Довгі слова", THEME.type.title[0])
    return render_pptx.Box(area.left, area.top, width, area.height)


@pytest.mark.parametrize("kind", ["icon_rows", "icon_grid", "quote", "takeaways"])
def test_вимір_макета_позначає_слово_що_не_вміщується(kind: str) -> None:
    """Слово, ширше за будь-який рядок макета, на жодному кеглі не дає «вмістилося»: без `force`
    виміру немає, з `force` — геометрія з ознакою `cut` (її читає аудит, AL-C-1). Кожен вимір має
    власну перевірку; тест колоди з довгими словами доходить не до всіх."""
    plan = render_pptx.SlidePlan(title="Довгі слова",
                                 items=[f"{_WIDE_WORD} [1]", f"**Термін** — {_WIDE_WORD}", "Звичайний пункт"])
    measure = render_pptx._MEASURE[kind]
    assert measure(plan, _narrow()) is None
    forced = measure(plan, _narrow(), force=True)
    assert forced is not None and forced.cut


@pytest.mark.parametrize("kind", ["bullets", "steps_v"])
def test_вимір_тез_і_кроків_позначає_слово_що_не_вміщується(kind: str) -> None:
    plan = render_pptx.SlidePlan(title="Довгі слова", items=[f"{_WIDE_WORD} [1]", "Звичайний пункт"])
    measure = render_pptx._measure_steps_v if kind == "steps_v" else render_pptx._measure_bullets
    assert measure(plan, _narrow()) is None
    forced = measure(plan, _narrow(), force=True)
    assert forced is not None and forced.cut


def test_вимір_вікторини_позначає_слово_що_не_вміщується() -> None:
    plan = render_pptx.SlidePlan(title="Питання", quiz=[(f"Що таке {_WIDE_WORD}?", f"{_WIDE_WORD} [1]")])
    assert render_pptx._quiz_geom(plan, _narrow()).cut


@pytest.mark.parametrize("kind, items", [
    ("stats", [f"Дальність 15 км {_WIDE_WORD} [1]", f"Точність 90 % {_WIDE_WORD} [2]"]),
    ("cards", [f"**Укриття** — {_WIDE_WORD} [1]", f"**Окопи** — {_WIDE_WORD} [2]",
               "**Щілини** — для обслуг [1]"]),
    ("two_column", ["**Розвідка**", f"{_WIDE_WORD} [1]", "Огляд місцевості", "**Зайняття**", "Окопування [2]",
                    "Маскування"]),
    ("stat_callout", [f"{_WIDE_WORD} [1]", "Дальність 15 км [2]"]),
])
def test_вимір_плиток_колонок_і_числа_позначає_слово_що_не_вміщується(kind: str, items: list[str]) -> None:
    """Те саме для плиток чисел і карток (`_Content`), двох колонок і числа поруч із тезами (AQ-2)."""
    plan = render_pptx.SlidePlan(title="Довгі слова", items=items)
    measure = render_pptx._MEASURE[kind]
    assert measure(plan, _narrow(8.0)) is None
    forced = measure(plan, _narrow(8.0), force=True)
    assert forced is not None and forced.cut


def test_вимір_тез_із_рисунком_позначає_слово_що_не_вміщується() -> None:
    from types import SimpleNamespace

    figure = SimpleNamespace(width_px=800, height_px=600, source=SourceRef(1, "Підручник", "с. 1"))
    plan = render_pptx.SlidePlan(title="Довгі слова", items=[f"{_WIDE_WORD} [1]", "Звичайний пункт"])
    assert render_pptx._measure_figure_text(plan, _narrow(8.0), figure) is None
    forced = render_pptx._measure_figure_text(plan, _narrow(8.0), figure, force=True)
    assert forced is not None and forced.cut


# ------------------------------------------- MQ-D5: число з прийменником і одиницею — одним словом
def test_число_з_одиницею_одним_словом() -> None:
    """«до 15 км» не переноситься між прийменником, числом і одиницею — ні в заголовку картки
    з числа, ні в числі поруч із тезами: пробіли нерозривні вже у вимірі (MQ-D5)."""
    stats = render_pptx.SlidePlan(title="Можливості батареї", items=[
        "Дальність стрільби до 15 км [1]", "Імовірність ураження цілі 90 % [2]",
        "Час розгортання 2–3 хв [1]"])
    assert [term for term, _ in render_pptx._card_pairs(stats)] == ["до\xa015\xa0км", "90\xa0%", "2–3\xa0хв"]
    _, right = render_pptx._callout_split(render_pptx.SlidePlan(title="Т", items=[
        "Перекриття посилюють колодами [1]", "Товщина ґрунту до 1,5 м [2]"]))
    assert right == [("до\xa01,5\xa0м", "Товщина ґрунту [2]")]
    slide = next(s for s in _deck(DECKS["stress"]).slides
                 if s.shapes.title.text_frame.text == "Можливості батареї")
    heads = [sh.text_frame for sh in _leaves(slide.shapes)
             if sh.has_text_frame and "км" in sh.text_frame.text]
    assert [frame.text for frame in heads] == ["до\xa015\xa0км"]


# ----------------------------------------------- AQ-1: перша частина — під власним заголовком
# Синтетична копія розділу з живої колоди 21-maskuvannia-B (16 пунктів).
_ENGINEERING = [
    "При організації інженерного обладнання та маскування вогневої позиції старший офіцер батареї:",
    f"{render_pptx.SUB}Уточнює обсяг робіт, послідовність їх виконання та визначає потребу у силах "
    "та засобах [1].",
    f"{render_pptx.SUB}Доводить завдання особовому складу [1].",
    "Роботи щодо обладнання вогневої позиції проводять із додержанням заходів маскування [2].",
    "**Перша черга обладнання:**",
    f"{render_pptx.SUB}Обладнати окопи для гармат зі щілинами для обслуг [2].",
    f"{render_pptx.SUB}Окоп для машини старшого офіцера батареї та щілини для водіїв [2].",
    f"{render_pptx.SUB}Окопи для спостережних постів [2].",
    "**Друга черга обладнання:**",
    f"{render_pptx.SUB}Обладнати бліндажі та укриття (сховище) [2].",
    f"{render_pptx.SUB}Погрібці для боєприпасів [2].",
    f"{render_pptx.SUB}Укриття (сховище) для тягачів, окопи та ходи зв'язку для охорони та самооборони [2].",
    f"{render_pptx.SUB}Окоп для командира вогневого взводу [2].",
    "Після обладнання:",
    f"{render_pptx.SUB}Гарматні окопи замаскувати сітями і підручним матеріалом [2].",
    f"{render_pptx.SUB}Решту споруд та сліди руху машин — рослинністю та ґрунтом у фон місцевості, що оточує "
    "вогневу позицію [2].",
]


def test_перша_частина_міряється_під_власним_заголовком() -> None:
    """Перший слайд розділу — під заголовком без «(продовження)», тож вищий: 16 пунктів стають
    4 × 4, а не 3 + 3 + 4 + 3 + 3, як коли й перша частина мірялась під тіснішим заголовком (AQ-1)."""
    plan = render_pptx.SlidePlan(title="Порядок організації інженерного обладнання та маскування ВП",
                                 items=_ENGINEERING)
    parts = render_pptx._item_parts("bullets", plan, THEME.type.title[-1], numbered=False)
    assert [len(p.plan.items) for p in parts] == [4, 4, 4, 4]
    assert not any(p.compact or p.dense for p in parts)


# --------------------------------- R3-11: компактність перед поділом; ARB-7: смуга заповнення
_STRESS_STEPS = "Порядок підготовки батареї до стрільби"
_STRESS_DUTIES = "Обов'язки номерів обслуги гаубиці під час підготовки та ведення її вогню"


def _laid(text: str) -> tuple[int, dict[str, list]]:
    sections = render_pptx._plan(parse_markdown(text, fallback_title="x"))
    size, laid = render_pptx._titled_layout(sections)
    return size, {section.title: parts for section, parts in laid}


def _distance(parts: list, title_size: int) -> float:
    return render_pptx._band_dist(render_pptx._section_fill(parts, title_size))


def test_компактні_кроки_заощаджують_слайд(monkeypatch: pytest.MonkeyPatch) -> None:
    """Кроки 3 + 2 + 2 легкі (медіана нижче смуги): з проміжком `inner_gap` — 4 + 3 тим самим
    кеглем шкали тексту й колом кроку, і медіана заповнення не далі від смуги (R3-11, ARB-7)."""
    size, laid = _laid(DECKS["stress"])
    parts = laid[_STRESS_STEPS]
    assert [len(p.plan.items) for p in parts] == [4, 3]
    assert all(p.compact and not p.dense and p.size in THEME.type.body for p in parts)
    for part in parts:
        geom = render_pptx._geometry(part, render_pptx._area(part.plan.title, size))
        assert (geom.gap, geom.circle) == (THEME.geometry.inner_gap, THEME.geometry.step_circle_v)
    monkeypatch.setattr(render_pptx, "_COMPACT_TRIES", ())
    normal = _laid(DECKS["stress"])[1][_STRESS_STEPS]
    assert [len(p.plan.items) for p in normal] == [3, 2, 2]
    assert _distance(parts, size) <= _distance(normal, size)


def test_компактність_без_виграшу_не_береться() -> None:
    """Жодна спроба не дає менше слайдів — звичайні проміжки (`gap_l`/`gap_s`), без позначок (R3-11)."""
    parts = _section_parts([_LOOSE_THESIS] * 12, render_pptx._Dense(10**6))
    assert len(parts) == 3 and not any(p.compact or p.dense for p in parts)
    area = render_pptx._area(parts[0].plan.title, THEME.type.title[0])
    assert render_pptx._geometry(parts[0], area).gap in (THEME.geometry.gap_l, THEME.geometry.gap_s)


def test_тези_stress_не_тісніші_за_смугу() -> None:
    """Тези stress по 2 на слайді вже в смузі; з `inner_gap` вони стали б 3 на слайді з заповненням
    0,855 — далі від смуги, тож спроба відкидається, а розкладка звичайна (ARB-7, тести 1 і 5)."""
    _, laid = _laid(DECKS["stress"])
    assert [len(p.plan.items) for p in laid[_STRESS_DUTIES]] == [2] * 7
    plan = render_pptx._plan(parse_markdown(DECKS["stress"], fallback_title="x"))
    duties = next(s for s in plan if s.title == _STRESS_DUTIES)
    parts = render_pptx._item_parts("bullets", duties, THEME.type.title[-1], numbered=False,
                                    dense=render_pptx._Dense(10**6))
    assert len(parts) == 7 and not any(p.compact or p.dense for p in parts)


def test_відкинута_спроба_поступається_наступній(caplog: pytest.LogCaptureFixture) -> None:
    """Проміжок `inner_gap` дає 2 слайди, але переповнені (далі від смуги) — спроба відкидається,
    і береться наступна: щільний кегль із тими самими 2 слайдами в смузі (ARB-7, тест 3)."""
    caplog.set_level("DEBUG", logger=render_pptx.log.name)
    parts = _section_parts([_DENSE_THESIS] * 7, render_pptx._Dense(10**6))
    assert len(parts) == 2 and all(p.dense and not p.compact for p in parts)
    notes = [r.getMessage() for r in caplog.records if r.getMessage().startswith("compact:")]
    outcomes = [n.split("»")[1].split(":")[0].strip() for n in notes]
    assert outcomes == ["compact rejected (fill)", "dense taken"]


# Синтетична копія розділу кроків E2E-колоди (заголовок у три рядки).
_E2E_STEPS_TITLE = "Порядок зайняття непідготовленої вогневої позиції з попередньою розвідкою"
_E2E_STEPS = [
    "Старший офіцер батареї зупиняє колону за 100–200 м від району вогневої позиції та викликає "
    "необхідний персонал: командира вогневого взводу, командирів гармат, старшого обчислювача, старшого "
    "водія (командира відділення тяги), номерів обслуги з приладами РХБР і міношукачем [5].",
    "Віддаються вказівки щодо перевірки місцевості на міни та проведення РХБР [5].",
    "Визначаються найменші дальності, на яких можлива стрільба, та робиться висновок про придатність "
    "району [5].",
    "Після цього віддається розпорядження, яке включає: основний напрямок стрільби та його місце "
    "розташування; місця для кожної гармати (фронт батареї та інтервали) і точки наводки; місце машини "
    "старшого офіцера батареї; місце бусолі, спосіб топогеодезичної прив'язки та орієнтири; місця для "
    "боєприпасів та їх кількість; місця укриття для тягачів і машин; порядок виїзду і зайняття вогневої "
    "позиції [5].",
    "Старший офіцер батареї подає команду: \"Зайняти вогневу позицію. До бою\" [5].",
]


def test_рівність_у_смузі_береться(monkeypatch: pytest.MonkeyPatch) -> None:
    """Кроки E2E: звичайні 1 + 2 + 2 з одним проміжком на розділ (AL-C-12) — трохи нижче смуги;
    `inner_gap` і щільний кегль дають 3 + 2 у смузі — береться (R3-11, тест 1 на живому
    розділі). Рівна відстань до смуги (обидві розкладки в смузі) — теж береться (ARB-7, тест 4)."""
    plan = render_pptx.SlidePlan(title=_E2E_STEPS_TITLE, items=_E2E_STEPS, ordered=True)
    size = THEME.type.title[-1]
    parts = render_pptx._item_parts("steps_v", plan, size, numbered=True, dense=render_pptx._Dense(10**6))
    assert [len(p.plan.items) for p in parts] == [3, 2]
    assert all(p.compact and p.dense for p in parts)
    monkeypatch.setattr(render_pptx, "_COMPACT_TRIES", ())
    normal = render_pptx._item_parts("steps_v", plan, size, numbered=True, dense=render_pptx._Dense(10**6))
    assert [len(p.plan.items) for p in normal] == [1, 2, 2]
    assert _distance(parts, size) == 0 < _distance(normal, size)
    monkeypatch.setattr(render_pptx, "_section_fill", lambda parts, title_size: 0.6)
    assert render_pptx._take(plan, normal, parts, size, render_pptx._Dense(10**6))


_QUIZ_Q = "Які обов'язки старшого офіцера батареї під час зайняття?"
_QUIZ_A = ("Він зупиняє колону, викликає командирів гармат, ставить завдання, перевіряє маскування, зв'язок "
           "і готовність [1]")


def _answer_gaps(slide) -> list[float]:
    """Проміжок над кожною рамкою відповіді: від нижнього з (питання, коло значка, що закінчується
    над рамкою) до верху рамки, у дюймах."""
    shapes = list(slide.shapes)
    gaps = []
    for index, shape in enumerate(shapes):
        if not (shape.has_text_frame and shape.text_frame.text.startswith("Відповідь:")):
            continue
        question, circle = shapes[index - 1], shapes[index - 3]
        assert question.text_frame.text[0].isdigit() and circle.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE
        above = [question.top + question.height]
        if circle.top + circle.height <= shape.top:
            above.append(circle.top + circle.height)
        gaps.append(Emu(shape.top - max(above)).inches)
    return gaps


def test_компактна_вікторина_і_проміжок_до_відповіді(monkeypatch: pytest.MonkeyPatch) -> None:
    """Три питання 2 + 1 (друга частина легка) — з `inner_gap` між питаннями на одному слайді.
    Від питання (чи кола, що закінчується між питанням і відповіддю) до рамки відповіді —
    `inner_gap` на кожній картці, компактній чи ні (R3-11, MQ-D4)."""
    plan = render_pptx.SlidePlan(title=render_pptx.QUIZ_TITLE, quiz=[(_QUIZ_Q, _QUIZ_A)] * 3)
    parts = render_pptx._quiz_parts(plan, THEME.type.title[-1])
    assert len(parts) == 1 and parts[0].compact
    text = "# Колода\n\n## Питання для самоперевірки\n" + "".join(f"- {_QUIZ_Q} — {_QUIZ_A}\n" for _ in "абв")

    def quiz_slides(deck_text: str) -> list:
        return [s for s in _deck(deck_text).slides if s.shapes.title is not None
                and s.shapes.title.text_frame.text.startswith(render_pptx.QUIZ_TITLE)]

    (compact,) = quiz_slides(text)
    # Питання у два рядки нижче за коло значка: коло закінчується між питанням і відповіддю (MQ-D4).
    two_lines = "Що визначає старший офіцер батареї перед відкриттям вогню на вогневій позиції?"
    (short,) = quiz_slides(text.split("- ")[0] + f"- {two_lines} — {_QUIZ_A}\n" * 2)
    shapes = list(short.shapes)
    lower = [shapes[i - 3].top + shapes[i - 3].height > shapes[i - 1].top + shapes[i - 1].height
             for i, shape in enumerate(shapes)
             if shape.has_text_frame and shape.text_frame.text.startswith("Відповідь:")]
    assert len(lower) == 2 and all(lower)
    fixtures = [s for name in ("interactive", "gemma_assert") for s in quiz_slides(DECKS[name])]
    gaps = [g for s in (compact, short, *fixtures) for g in _answer_gaps(s)]
    assert len(gaps) >= 8
    assert all(abs(g - THEME.geometry.inner_gap) < 1e-3 for g in gaps), gaps
    monkeypatch.setattr(render_pptx, "_take", lambda *args: False)
    assert [len(p.plan.quiz) for p in render_pptx._quiz_parts(plan, THEME.type.title[-1])] == [2, 1]


_TABLE_CELL = ("Командир взводу перевіряє готовність гармат, зв'язок, маскування позиції, запас боєприпасів "
               "і стан тягачів перед відкриттям вогню,")
_TABLE_HEADER = ["Посада", "Обов'язки", "Примітка"]


def test_щільна_таблиця_заощаджує_слайд() -> None:
    """Таблиця, що на 19 займає 3 слайди, а на 18 — 2, лишається таблицею на 18 (щільна частина),
    і бюджет колоди рахує її символи. Рядок, вищий за слайд і на 18, — записи (R3-11)."""
    rows = [[f"Посада {i}", _TABLE_CELL, _TABLE_CELL] for i in range(6)]
    plan = render_pptx.SlidePlan(title="Обов'язки посадових осіб", table=(_TABLE_HEADER, rows))
    size = THEME.type.title[-1]
    normal = render_pptx._table_parts(plan, "table", size)
    assert [len(p.plan.table[1]) for p in normal] == [2, 2, 2] and not any(p.dense for p in normal)
    budget = render_pptx._Dense(10**6)
    parts = render_pptx._table_parts(plan, "table", size, dense=budget)
    assert [p.kind for p in parts] == ["table", "table"]
    assert all(p.dense and p.size == THEME.type.body_dense for p in parts)
    assert budget.used == render_pptx._chars(plan) > sum(len(c) for c in _TABLE_HEADER)
    giant = " ".join([_TABLE_CELL] * 5)
    tall = render_pptx.SlidePlan(title="Обов'язки", table=(_TABLE_HEADER, [["Позиція", giant, giant]]))
    kinds = {p.kind for p in render_pptx._table_parts(tall, "table", size, dense=render_pptx._Dense(10**6))}
    assert kinds <= {"bullets", "bullets_r"}


# ---------------------------------------------- «твердження» (R3-11, ARB-8, MQ-D6)
_BU_NONE = "{http://schemas.openxmlformats.org/drawingml/2006/main}buNone"
# Форма слайда E2E: одна теза ~115 знаків під довгим заголовком.
_E2E_TITLE = "Порядок зайняття непідготовленої вогневої позиції з ходу (без попередньої розвідки)"
_E2E_ITEM = ("Обслуги приводять гармати у бойове положення, а командири гармат доповідають по радіо "
             "або голосом: \"Така-то готова\" [4]")
_STATEMENT = ("Вогнева позиція — ділянка місцевості, з якої батарея веде вогонь по цілях противника "
              "у визначеній смузі [1]")
# Форма 24-vohon-A s4: дві тези, разом ~300 знаків.
_LONG_PAIR = [
    "Бойова артилерійська підготовка може складатися з кількох вогневих нальотів артилерії у поєднанні "
    "з вогнем засобів, що виконують завдання стрільбою прямою наводкою [4]",
    "За необхідності під час артилерійської підготовки атаки може виділятися час для виконання "
    "вогневих завдань високоточними боєприпасами [4]",
]


def _one_part(plan: render_pptx.SlidePlan, kind: str = "bullets", numbered: bool = False):
    (part,) = render_pptx._item_parts(kind, plan, THEME.type.title[0], numbered=numbered)
    return part


def _body_block(plan: render_pptx.SlidePlan) -> float:
    """Висота блоку тексту на кеглі тексту — саме її правило порівнює з колом."""
    geom = render_pptx._measure_bullets(plan, render_pptx._area(plan.title, THEME.type.title[0]))
    assert geom is not None and geom.size in THEME.type.body
    return geom.text_h


def _statement_slides(text: str) -> list[int]:
    """Номери слайдів, де теза без маркера кеглем висновків (у полі змісту)."""
    out = []
    for number, slide in enumerate(_deck(text).slides, start=1):
        for shape in slide.placeholders:
            if shape.placeholder_format.idx == 0 or not shape.has_text_frame:
                continue
            for paragraph in shape.text_frame.paragraphs:
                sizes = {r.font.size.pt for r in paragraph.runs if r.font.size is not None
                         and r.text.strip() and not MARKER_RE.fullmatch(r.text.strip())}
                ppr = paragraph._p.pPr
                bare = ppr is not None and ppr.find(_BU_NONE) is not None
                if sizes and sizes <= set(THEME.type.takeaway) and bare:
                    out.append(number)
    return out


@pytest.mark.parametrize("kind", ["bullets", "bullets_r"])
def test_твердження_одна_теза_нижча_за_коло(kind: str) -> None:
    """Слайд E2E: одна теза, чий блок на кеглі тексту нижчий за коло поруч, хоч і заповнює слайд
    (used ≥ min_slide), — найбільшим кеглем висновків, без маркера, у тому ж макеті."""
    plan = render_pptx.SlidePlan(title=_E2E_TITLE, items=[_E2E_ITEM])
    assert _body_block(plan) < THEME.geometry.panel_circle
    part = _one_part(plan, kind)
    area = render_pptx._area(plan.title, THEME.type.title[0])
    assert part.statement and part.kind == kind
    assert render_pptx._geometry(part, area).size == max(THEME.type.takeaway)
    assert render_pptx._dry_used(replace(part, statement=False), area) >= THEME.fill.min_slide
    slide = next(s for s in _deck(f"# Колода\n\n## {_E2E_TITLE}\n- {_E2E_ITEM}\n").slides
                 if s.shapes.title.text_frame.text == _E2E_TITLE)
    (paragraph,) = slide.placeholders[1].text_frame.paragraphs
    assert {r.font.size.pt for r in paragraph.runs
            if r.text.strip() and not MARKER_RE.fullmatch(r.text.strip())} == {
        max(THEME.type.takeaway)}
    assert paragraph._p.pPr.find(_BU_NONE) is not None


def test_твердження_дві_тези_найбільшим_кеглем_що_вміщується() -> None:
    """Межі в знаках немає: дві тези понад 200 знаків, нижчі за коло, — твердження найбільшим
    кеглем висновків, що вміщується; не вміщується жодним (заголовок у два рядки) — кегль тексту.
    Сам вибір кегля: 28 не вміщується, 27 вміщується — 27."""
    short = render_pptx.SlidePlan(title="Вогнева позиція", items=[_STATEMENT, _STATEMENT])
    assert render_pptx._chars(short) > 200 and _body_block(short) < THEME.geometry.panel_circle
    part = _one_part(short)
    assert part.statement
    assert render_pptx._geometry(part, render_pptx._area(short.title, THEME.type.title[0])).size == max(
        THEME.type.takeaway)
    tall = replace(short, title=_E2E_TITLE)
    assert _body_block(tall) < THEME.geometry.panel_circle
    area = render_pptx._area(tall.title, THEME.type.title[0])
    assert all(render_pptx._measure_bullets(tall, area, sizes=(size,), statement=True) is None
               for size in THEME.type.takeaway)
    part = _one_part(tall)
    assert not part.statement and render_pptx._geometry(part, area).size in THEME.type.body
    big, small = THEME.type.takeaway
    lines = render_pptx._statement_lines(short)
    width = render_pptx._bullets_body_w(area)
    need = {size: render_pptx._block(lines, size, width, space_after=THEME.geometry.gap_s * 72)
            for size in (big, small)}
    assert need[small] < need[big]
    between = render_pptx.Box(area.left, area.top, area.width, (need[small] + need[big]) / 2)
    assert render_pptx._measure_bullets(short, between, statement=True).size == small


@pytest.mark.parametrize("items", [_LONG_PAIR, [" ".join(_LONG_PAIR)]], ids=["дві тези", "одна теза"])
def test_твердження_не_для_блоку_вищого_за_коло(items: list[str]) -> None:
    """Блок тексту ≥ кола (форма 24-vohon-A s4: ~300 знаків) — звичайні тези кеглем тексту,
    хоч кеглем висновків вони й уміщуються."""
    plan = render_pptx.SlidePlan(title="Артилерійська підготовка атаки", items=items)
    assert _body_block(plan) >= THEME.geometry.panel_circle
    area = render_pptx._area(plan.title, THEME.type.title[0])
    assert render_pptx._measure_bullets(plan, area, statement=True) is not None
    part = _one_part(plan)
    assert not part.statement and render_pptx._geometry(part, area).size in THEME.type.body


@pytest.mark.parametrize("items", [
    ["Окоп для гармати [1]", "Окоп для обслуги [1]", "Погрібець для боєприпасів [2]"],
    ["Окоп для гармати [1]", f"{render_pptx.SUB}з нішею для боєприпасів [1]"],
    ["**Укриття**", "Окоп для обслуги [1]"],
], ids=["три тези", "підпункт", "підзаголовок"])
def test_твердження_лише_одна_чи_дві_прості_тези(items: list[str]) -> None:
    """Три тези, підпункт чи підзаголовок — звичайні тези, навіть коли блок нижчий за коло
    (тут — компактний проміжок `inner_gap`, щоб умову перевіряла сама кількість і форма тез)."""
    plan = render_pptx.SlidePlan(title="Обладнання позиції", items=items)
    assert not _one_part(plan).statement
    size = THEME.type.title[0]
    part = render_pptx._Part("bullets", plan, size=THEME.type.body[0], compact=True)
    area = render_pptx._area(plan.title, size)
    assert render_pptx._geometry(part, area).text_h < THEME.geometry.panel_circle
    assert render_pptx._statement(part, size) is part


@pytest.mark.parametrize("case", ["продовження", "нумерований"])
def test_твердження_не_на_продовженні_й_не_в_нумерованому(case: str) -> None:
    """Продовження (один кегль на розділ) і нумерований перелік — звичайні тези."""
    plan = render_pptx.SlidePlan(title="Вогнева позиція", items=[_STATEMENT])
    assert _body_block(plan) < THEME.geometry.panel_circle
    if case == "нумерований":
        assert not _one_part(plan, numbered=True).statement
        return
    tail = render_pptx._Part("bullets", replace(plan, continuation=True), size=THEME.type.body[0])
    assert render_pptx._statement(tail, THEME.type.title[0]) is tail


def test_твердження_не_змінює_фікстур() -> None:
    """Фікстури (GR-1, 35/35) — без жодного твердження: ні в розкладці, ні в колоді."""
    for name, text in DECKS.items():
        laid = render_pptx._lay_out(render_pptx._plan(parse_markdown(text, fallback_title="запасна")))
        assert not any(part.statement for _, parts in laid for part in parts), name
        assert _statement_slides(text) == [], name
    assert _statement_slides(f"# Колода\n\n## {_E2E_TITLE}\n- {_E2E_ITEM}\n")


# ---------------------------------------- ARB-7 / AQ-1: бюджет щільного кроку й перший слайд
_BUDGET_ITEM = ("Командир взводу перевіряє готовність гармат, зв'язок, маскування позиції, "
                "запас боєприпасів, стан тягачів і роботу обслуг перед відкриттям [1]")[:142] + " [1]"


def test_відкинута_щільна_спроба_не_витрачає_бюджет() -> None:
    """Щільна спроба, відкинута охоронною умовою заповнення, бюджет колоди не зменшує: бюджет
    платять лише за спробу, яку беруть (ARB-7). Бюджету вистачає рівно на один розділ — якби
    відкинута спроба його з'їла, наступна («компактно й щільно») поступилася б бюджету."""
    plan = render_pptx.SlidePlan(title="Обов'язки командира взводу", items=[_BUDGET_ITEM] * 5)
    chars = render_pptx._chars(plan)
    dense = render_pptx._Dense(int(1.5 * chars / render_pptx.theme.DENSE_SHARE))
    parts = render_pptx._item_parts("bullets", plan, THEME.type.title[0], numbered=False, dense=dense)
    assert len(parts) == 1 and parts[0].dense and parts[0].compact
    assert dense.used == chars


def test_розділ_що_вміщується_під_власним_заголовком_лишається_одним_слайдом() -> None:
    """Усе вміщується на першому слайді (заголовок без «(продовження)» нижчий), хоч під тіснішим
    заголовком продовження не вмістилося б: поділу немає (AQ-1)."""
    title = "Порядок " + " ".join(["зайняття"] * 5)
    own = render_pptx._area(title, THEME.type.title[0])
    tight = render_pptx._tighter(THEME.type.title[0], title, f"{title} (продовження)")
    assert own.height > tight.height
    items = [f"Командир взводу перевіряє готовність гармат і зв'язок {i} [1]" for i in range(5)]
    weights, capacity = render_pptx._item_weights("bullets", items, tight)
    assert capacity < sum(weights) <= render_pptx._item_weights("bullets", items, own)[1]
    plan = render_pptx.SlidePlan(title=title, items=items)
    assert len(render_pptx._item_parts("bullets", plan, THEME.type.title[0], numbered=False)) == 1


# ------------------------------------------------ один проміжок на розділ (AL-C-12)
def _section_gaps(laid, title_size: int) -> list[set[float]]:
    """Проміжки між пунктами в частинах кожного поділеного розділу тез чи кроків."""
    out = []
    for _, parts in laid:
        if len(parts) > 1 and parts[0].kind in ("bullets", "bullets_r", "steps_v"):
            out.append({render_pptx._geometry(p, render_pptx._area(p.plan.title, title_size)).gap
                        for p in parts})
    return out


def test_один_проміжок_на_всі_частини_розділу(monkeypatch: pytest.MonkeyPatch) -> None:
    """Кожна частина поділеного розділу — з тим самим проміжком між пунктами (R3-11, AL-C-12):
    кроки E2E 1 + 2 + 2 окремо взяли б 0.67, 0.67 і 0.40; разом — 0.40, бо з 0.67 третя частина
    не вміщується. Так і на stress, і в звичайній розкладці, і в компактній чи щільній."""
    plan = render_pptx.SlidePlan(title=_E2E_STEPS_TITLE, items=_E2E_STEPS, ordered=True)
    size = THEME.type.title[-1]
    monkeypatch.setattr(render_pptx, "_COMPACT_TRIES", ())
    normal = render_pptx._item_parts("steps_v", plan, size, numbered=True)
    alone = [render_pptx._geometry(replace(p, gap=None), render_pptx._area(p.plan.title, size)).gap
             for p in normal]
    assert len(set(alone)) > 1
    assert {p.gap for p in normal} == {THEME.geometry.gap_s}
    assert _section_gaps([(plan, normal)], size) == [{THEME.geometry.gap_s}]
    monkeypatch.undo()
    for text in (STRESS, f"# Колода\n\n## {_E2E_STEPS_TITLE}\n" + "".join(f"{n}. {s}\n" for n, s in
                                                                     enumerate(_E2E_STEPS, 1))):
        sections = render_pptx._plan(parse_markdown(text, fallback_title="запасна"))
        title_size, laid = render_pptx._titled_layout(sections)
        gaps = _section_gaps(laid, title_size)
        assert gaps and all(len(g) == 1 for g in gaps), gaps


_LIGHT_11 = """# Зайняття вогневої позиції

## Зайняття підготовленої вогневої позиції (з попередньою розвідкою)
- Старший офіцер батареї зупиняє колону вогневих взводів поблизу вогневої позиції, бажано в \
укритому місці [4].
- Викликаються командир вогневого взводу, командири гармат, топогеодезист з бусоллю та старший водій \
(командир відділення тяги) [4].
- На вогневій позиції визначають: основний напрямок стрільби, місця кожної гармати та точки наводки, \
основні кутоміри для основної гармати, місце машини (пункту управління) старшого офіцера батареї, місце \
бусолі та орієнтирні напрямки [4].
- Старший офіцер батареї подає команду: "Приготуватися до зайняття вогневої позиції" [4].
"""


def test_спільний_проміжок_не_робить_частину_розрідженою() -> None:
    """11-zaniattia-A s3–s4: з малим проміжком перша частина нижча за `min_slide` (0.487), хоч
    сума відхилень від цілі в нього менша; великий вміщує обидві частини й тримає їх не нижче
    `min_slide` — береться він (GR-2 важить більше за близькість до цілі)."""
    sections = render_pptx._plan(parse_markdown(_LIGHT_11, fallback_title="x"))
    title_size, laid = render_pptx._titled_layout(sections)
    (parts,) = [ps for s, ps in laid if s.title.startswith("Зайняття підготовленої")]
    assert len(parts) == 2 and {p.gap for p in parts} == {THEME.geometry.gap_l}

    def used(gap: float) -> list[float]:
        return [render_pptx._dry_used(replace(p, gap=gap), render_pptx._area(p.plan.title, title_size))
                for p in parts]

    large, small = used(THEME.geometry.gap_l), used(THEME.geometry.gap_s)
    assert min(large) >= THEME.fill.min_slide > min(small), (large, small)
    target = THEME.fill.target_median
    assert sum(abs(u - target) for u in small) < sum(abs(u - target) for u in large)


# ------------------------------------- повтор голови запису — теж абзац у MAX_ITEMS (AL-C-13)
def test_повтор_голови_рахується_в_межі_пунктів() -> None:
    """Запис, вищий за слайд, із короткими полями: компактно за вагою на продовження влізло б
    сім абзаців, але повтор голови рахується, тож частина — не більше `MAX_ITEMS` абзаців."""
    size = THEME.type.title[0]
    items = ["**Об'єкт: Окоп для гармати**"] + [f"**Поле {n}:** коротке значення [1]" for n in range(1, 21)]
    group = [0] * len(items)
    heads = render_pptx._record_heads(items, group)
    own = render_pptx._area("Записи", size)
    area = render_pptx._tighter(size, "Записи", layout.continued_title("Записи"))
    gap = THEME.geometry.inner_gap
    weights, capacity = render_pptx._item_weights("bullets", items[1:8], area, THEME.type.body[-1], gap)
    head = render_pptx._item_weights("bullets", [heads[1]], area, THEME.type.body[-1], gap)[0][0]
    assert sum(weights) + head <= capacity
    chunks = render_pptx._group_chunks("bullets", items, group, own, area, THEME.type.body[-1],
                                       gap=gap, heads=heads)
    full, new = render_pptx._with_heads(items, group, chunks, heads)
    assert len(new) > 1 and new[1] and full[new[1][0]] == heads[chunks[1][0]]
    assert all(len(chunk) <= render_pptx.MAX_ITEMS for chunk in new), [len(c) for c in new]
    # 12 легких пунктів по 6: без повтору — 6 + 6; з повтором голови на продовженні
    # друга частина мала б 7 абзаців, тож частин три.
    assert [len(c) for c in fit.balanced_chunks([0.1] * 12, 1.0, 6)] == [6, 6]
    assert [len(c) for c in fit.balanced_chunks([0.1] * 12, 1.0, 6, lead=[0] + [0.1] * 11)] == [4, 4, 4]


# ------------------------------------ підзаголовок чи вступ «…:» не закінчує частину (MQ-D7)
_ORPHAN_21B = """# Інженерне обладнання ВП

## Порядок організації інженерного обладнання та маскування ВП
- При організації інженерного обладнання та маскування вогневої позиції старший офіцер батареї:
 1. Уточнює обсяг робіт, послідовність їх виконання та визначає потребу у силах та засобах [1].
 2. Доводить завдання особовому складу [1].
- Роботи щодо обладнання вогневої позиції проводять із додержанням заходів маскування [2].
- **Перша черга обладнання:**
 1. Обладнати окопи для гармат зі щілинами для обслуг [2].
 2. Окоп для машини старшого офіцера батареї та щілини для водіїв [2].
 3. Окопи для спостережних постів [2].
- **Друга черга обладнання:**
 1. Обладнати бліндажі та укриття (сховище) [2].
 2. Погрібці для боєприпасів [2].
 3. Укриття (сховище) для тягачів, окопи та ходи зв'язку для охорони та самооборони [2].
 4. Окоп для командира вогневого взводу [2].
- Після обладнання:
 1. Гарматні окопи замаскувати сітями і підручним матеріалом [2].
 2. Решту споруд та сліди руху машин — рослинністю та ґрунтом у фон місцевості, що оточує вогневу позицію [2].
"""


@pytest.mark.parametrize("compact", [False, True], ids=["звичайний", "компактний"])
def test_підзаголовок_не_лишається_внизу_частини(monkeypatch: pytest.MonkeyPatch, compact: bool) -> None:
    """21-maskuvannia-B s4: «**Перша черга обладнання:**» був останнім рядком слайда, а його
    пункти — на наступному. Підзаголовок і вступ «…:» не закінчують частину; розділ лишається
    на найменшій кількості частин, яку дозволяють ці одиниці (MQ-D7)."""
    if not compact:
        monkeypatch.setattr(render_pptx, "_COMPACT_TRIES", ())
    (section,) = [s for s in render_pptx._plan(parse_markdown(_ORPHAN_21B, fallback_title="x"))
                  if s.title.startswith("Порядок організації")]
    size = THEME.type.title[0]
    parts = render_pptx._item_parts("bullets", section, size, numbered=False, dense=render_pptx._Dense(10**6))
    assert len(parts) > 1
    assert not any(layout.keeps_with_next(p.plan.items[-1]) for p in parts), [p.plan.items[-1] for p in parts]
    items = [i for p in parts for i in p.plan.items]
    for index, item in enumerate(items[:-1]):
        if layout.keeps_with_next(item):
            assert any(item in p.plan.items and items[index + 1] in p.plan.items for p in parts), item
    # Мінімальність: менше частин не дає жоден поділ, що не ріже одиниць.
    first = parts[0]
    gap = THEME.geometry.inner_gap if first.compact else THEME.geometry.gap_s
    floor = THEME.type.body_dense if first.dense else THEME.type.body[-1]
    area = render_pptx._tighter(size, section.title, layout.continued_title(section.title))
    weights, capacity = render_pptx._item_weights("bullets", section.items, area, floor, gap)
    group = list(range(len(section.items)))
    units, counts = render_pptx._split_units(section.items, group, weights, capacity)
    assert any(len(u) > 1 for u in units)
    for cuts in itertools.combinations(range(1, len(units)), len(parts) - 2):
        bounds = (0, *cuts, len(units))
        chunks = [[i for u in units[bounds[k]:bounds[k + 1]] for i in u] for k in range(len(bounds) - 1)]
        plans = layout.continued(section, "bullets", chunks)
        fits = all(render_pptx._measure_bullets(plan, render_pptx._area(plan.title, size), sizes=(floor,),
                                                gaps=(gap,)) is not None
                   and sum(counts[n] for n in range(bounds[k], bounds[k + 1])) <= render_pptx.MAX_ITEMS
                   for k, plan in enumerate(plans))
        assert not fits, [len(c) for c in chunks]


def test_підзаголовок_окремо_якщо_з_пунктом_не_вміщується() -> None:
    """Одиниця «підзаголовок + перший пункт» — лише якщо разом вони вміщуються на слайді."""
    items = ["**Перша черга обладнання:**", "Обладнати окопи [2].", "Після обладнання:", "Замаскувати [2]."]
    units, counts = render_pptx._split_units(items, [0, 1, 2, 3], [0.3, 0.3, 0.3, 0.3], 1.0)
    assert units == [[0, 1], [2, 3]] and counts == [2, 2]
    units, counts = render_pptx._split_units(items, [0, 1, 2, 3], [0.3, 0.8, 0.3, 0.3], 1.0)
    assert units == [[0], [1], [2, 3]] and counts == [1, 1, 2]


# ------------------------------- AL-C-12 / AL-C-13 / MQ-D7: правила вибору проміжку, одиниць і лічильника
_GAP_POOL = [
    "Командир взводу перевіряє готовність гармат [1]",
    "Старший офіцер батареї зупиняє колону за сто метрів від району вогневої позиції та викликає "
    "необхідний персонал для оцінки місцевості [2]",
    "Обслуги готують окопи [1]",
    "Розвідник уточнює координати орієнтирів, дальності до них і напрямок вітру на висоті польоту "
    "снаряда, а також повідомляє про зміни обстановки старшому на позиції [3]",
]


def _independent_gap(kind: str, plans: list, size: int, title_size: int) -> float:
    """Той самий критерій, перераховано окремо: найменше частин нижче `min_slide`, далі найближче
    до цілі в сумі по частинах; за рівності — більший проміжок."""
    fill = THEME.fill
    best: tuple[int, float] | None = None
    choice = render_pptx._gaps()[-1]
    for gap in render_pptx._gaps():
        light, cost, fits = 0, 0.0, True
        for plan in plans:
            area = render_pptx._area(plan.title, title_size)
            geom = render_pptx._geometry(render_pptx._Part(kind, plan, size=size, gap=gap), area)
            if geom is None:
                fits = False
                break
            light += audit.share_of(render_pptx._content_box(geom, area), area) < fill.min_slide
            cost += abs(audit.share(geom.ink.width, geom.ink.height, area) - fill.target_median)
        if fits and (best is None or (light, round(cost, 9)) < (best[0], round(best[1], 9))):
            best, choice = (light, cost), gap
    return choice


def test_проміжок_розділу_за_критерієм_найменше_розріджених_потім_ближче_до_цілі() -> None:
    """Вибір одного проміжку на розділ збігається з незалежним перебором обох проміжків на
    випадкових розділах з двох частин, і обидва проміжки справді обираються (AL-C-12)."""
    import random

    from app.export import layout

    rng = random.Random(11)
    title_size = THEME.type.title[0]
    chosen = set()
    for _ in range(80):
        counts = (rng.randint(1, 5), rng.randint(1, 5))
        size = rng.choice(THEME.type.body)
        plans = [render_pptx.SlidePlan(title="Розділ" if i == 0 else layout.continued_title("Розділ"),
                                       items=[rng.choice(_GAP_POOL) for _ in range(n)])
                 for i, n in enumerate(counts)]
        got = render_pptx._section_gap("bullets", plans, size, title_size)
        assert got == _independent_gap("bullets", plans, size, title_size), (counts, size)
        chosen.add(got)
    assert chosen == set(render_pptx._gaps())


def test_одиниці_поділу_підзаголовок_вступ_і_запис() -> None:
    """`_split_units`: підзаголовок без двокрапки теж іде з наступним пунктом; ланцюжок
    «підзаголовок → вступ → пункт» зливається; повний запис не приєднує наступну одиницю, навіть
    коли закінчується вступом; злитий з записом підзаголовок далі не приєднує наступне (MQ-D7)."""
    units = render_pptx._split_units
    weights = [1.0] * 4
    assert units(["**Перша черга**", "пункт 1", "пункт 2", "пункт 3"], [0, 1, 2, 3], weights, 10) == (
        [[0, 1], [2], [3]], [2, 1, 1])
    assert units(["**Черга**", "Вступ:", "пункт", "кінець"], [0, 1, 2, 3], weights, 10) == (
        [[0, 1, 2], [3]], [3, 1])
    assert units(["**Заголовок запису**", "Вступ запису:", "інше"], [0, 0, 1], [1.0] * 3, 10) == (
        [[0, 1], [2]], [1, 1])
    assert units(["**Черга**", "a", "Вступ:", "x"], [0, 1, 1, 2], weights, 10) == ([[0, 1, 2], [3]], [2, 1])


def test_межа_пунктів_рахує_абзаци_одиниць_і_повтор_голови() -> None:
    """У кожній частині абзаців (одиниці з кількома абзацами й повтор голови) не більше
    `max_items`, коли частина має понад одну одиницю (AL-C-13)."""
    import random

    rng = random.Random(5)
    for _ in range(2000):
        n = rng.randint(2, 14)
        weights = [rng.choice([0.2, 0.5, 1.0]) for _ in range(n)]
        counts = [rng.choice([1, 1, 2, 3]) for _ in range(n)]
        lead = [rng.choice([0, 0, 0.3]) for _ in range(n)]
        max_items = rng.choice([4, 5, 6])
        capacity = rng.choice([2.0, 3.0, 4.0])
        chunks = fit.balanced_chunks(weights, capacity, max_items, counts=counts, lead=lead)
        for index, chunk in enumerate(chunks):
            if len(chunk) > 1:
                paragraphs = sum(counts[i] for i in chunk) + (1 if index and lead[chunk[0]] > 0 else 0)
                assert paragraphs <= max_items, (weights, counts, lead, max_items, chunks)


@pytest.mark.parametrize("count", [7, 10])
def test_щільний_розділ_теж_має_один_проміжок_на_частини(count: int) -> None:
    """Розділ на щільному кеглі (не компактний) на кількох слайдах має спільний проміжок між
    пунктами, як і звичайний: частини не обирають його кожна своє (AL-C-12)."""
    plan = render_pptx.SlidePlan(title="Обов'язки командира взводу", items=[_DENSE_THESIS] * count)
    parts = render_pptx._item_parts("bullets", plan, THEME.type.title[0], numbered=False,
                                    dense=render_pptx._Dense(10**7))
    assert len(parts) > 1 and all(p.dense and not p.compact for p in parts)
    gaps = {p.gap for p in parts}
    assert len(gaps) == 1 and None not in gaps


def test_посилання_на_сторінку_не_рветься_після_скорочення() -> None:
    """MQ-D11: «(с. 217–218)» — для виміру й для PowerPoint одне слово після «с.»: на жодній ширині
    рядок не закінчується «(с.», хоча без нерозривного пробілу закінчувався б. Видимі знаки ті самі."""
    text = "Гарматні окопи замасковують сітями та підручним матеріалом [2] (с. 217–218)."
    glued, _level, _bold = render_pptx._Line(text).measure()
    assert glued.replace("\u00a0", " ") == text
    plain_ends, glued_ends = set(), set()
    for width in (w / 20 for w in range(60, 160)):
        plain_ends |= {row.rsplit(" ", 1)[-1] for row in fit.wrap(text, 20, width)}
        glued_ends |= {row.rsplit(" ", 1)[-1] for row in fit.wrap(glued, 20, width)}
    assert "(с." in plain_ends
    assert not any(end.endswith("(с.") for end in glued_ends)


def test_діапазон_значень_не_рветься_перед_тире() -> None:
    """MQ-D13, AL-C-19: у «20 - 40 м» пробіл перед тире нерозривний, тож рядок не починається з тире.
    Після тире пробіл звичайний: PowerPoint переносить там навіть перед NBSP, тож `fit.wrap` теж може
    перенести «20 -» / «40 м», але без NBSP на початку рядка. Видимі знаки ті самі; число з одиницею
    й дефіс у позначенні не склеюються."""
    text = ("Допускається розташування гармат на встановлених інтервалах: 20 - 40 м (для гармат і "
            "мінометів), 50 – 100 м (для БМР та гармат великої потужності) [7]")
    glued, _level, _bold = render_pptx._Line(text).measure()
    assert glued.replace("\u00a0", " ") == text
    assert "20\u00a0- 40 м" in glued and "50\u00a0– 100 м" in glued
    assert render_pptx._glue("Д - 30, 15 км - це, 20 -40") == "Д - 30, 15 км - це, 20 -40"
    plain_heads, glued_heads, glued_tails = set(), set(), set()
    for width in (w / 100 for w in range(300, 800)):
        plain_heads |= {row[:2] for row in fit.wrap(text, 20, width)[1:]}
        rows = fit.wrap(glued, 20, width)
        glued_heads |= {row[:2] for row in rows[1:]}
        glued_tails |= {row[-4:] for row in rows[:-1]}
    assert {"- ", "– "} & plain_heads                  # без склеювання рядок починається з тире
    assert not {"- ", "– "} & glued_heads
    assert not any(head.startswith("\u00a0") for head in glued_heads)
    assert "20\u00a0-" in glued_tails                  # перенос після тире, як у PowerPoint


def test_діапазон_21b_переноситься_після_тире_без_відступу() -> None:
    """AL-C-19, пункт 21-B s4 (21 pt): PowerPoint (COM) переніс «…інтервалах: 20 -» / « 40 м …» навіть
    із NBSP після тире, і NBSP відкрив новий рядок відступом. Тепер після тире пробіл звичайний, тож на
    ширині цього рядка `fit.wrap` переносить там само, а новий рядок починається просто з «40 м»."""
    text = ("Допускається розташування гармат на встановлених інтервалах: 20 - 40 м (для гармат і "
            "мінометів), 50 - 100 м (для БМР та гармат великої потужності) або 100 м і більше (для "
            "гармат з навігаційною апаратурою) [7] ([5]).")
    glued, _level, _bold = render_pptx._Line(text, level=0).measure()
    first = "Допускається розташування гармат на встановлених інтервалах: 20\u00a0-"
    rows = fit.wrap(glued, 21, fit.text_width_pt(first, 21) / 72 + 0.05)
    assert rows[0] == first
    assert rows[1].startswith("40 м (для гармат")
    assert not any(row.startswith(("\u00a0", "-", "–")) for row in rows[1:])


def test_після_тире_немає_нерозривного_пробілу() -> None:
    """AL-C-19: після дефіса чи тире PowerPoint переносить навіть перед NBSP, і NBSP відкриває новий
    рядок відступом. Тож жодне склеювання — діапазон значень, посилання, маркер [n], велике число —
    не лишає NBSP одразу після тире. Видимі знаки ті самі."""
    dash_nbsp = re.compile("[\u2010\u2013\u2014\u2212-]\u00a0")
    for text in ("Інтервали 20 - 40 м, 50 – 100 м і 100 — 200 м [1].", "Див. (п. 45 − 47) [1]",
                 "Див. с. 12 – 15 [2].", "Див. с. 7 \u2010 9 [3].", "Так і є — [1]",
                 "Уже з NBSP: 20 -\u00a040 м"):
        glued = render_pptx._glue(text)
        assert glued.replace("\u00a0", " ") == text.replace("\u00a0", " ")
        assert not dash_nbsp.search(glued), glued
    assert render_pptx._glue("Див. с. 12 – 15 [2].") == "Див. с.\u00a012\u00a0– 15\u00a0[2]."
    for value in ("20 – 40 м", "−5 – +10 °C", "від −5 до +10 °C", "до 15 км"):
        stat = render_pptx._stat_value(value)
        assert stat.replace("\u00a0", " ") == value
        assert not dash_nbsp.search(stat), stat
    assert render_pptx._stat_value("−5 – +10 °C") == "−5\u00a0– +10\u00a0°C"
