"""Скорочення тексту під названу кількість слайдів (`app/export/shorten.py`, TASK-20261213).

Інструкція — з виміряних бюджетів (тези й слова, знаки лише в дужках), прийняття — шість
правил, і на кожне правило свій тест відмови (R3-4, R3-5 плану). Дві страховки rev 4: понижена
вікторина знову стає заголовком (R4-1, R4-7.3), службові речення моделі не потрапляють на слайди
(R4-2, вузьке правило R4-7.1 і захист вікторини R4-7.2).
"""

from __future__ import annotations

import pytest

from app.export import count, render_pptx
from app.export.intent import SlideTarget
from app.export.outline import parse_markdown
from app.export.render_pptx import FitReport, SectionFit
from app.export.shorten import (
    CHARS_PER_WORD,
    WORDS_PER_THESIS,
    Verdict,
    accept,
    drop_meta_lines,
    instruction,
    repair_quiz_heading,
)

FIRST = """# Прив'язка вогневої позиції

## Визначення
- Перша теза [1].
- Друга теза [1].

## Елементи
- Третя теза [2].

## Порядок
- Четверта теза [1].

## Документи
- П'ята теза [2].
"""


def _report(total: int, target: SlideTarget, sections: list[SectionFit], *, extra: int = 0, quiz: int = 0,
            written: int | None = None) -> FitReport:
    return FitReport(total=total, target=target, sections=tuple(sections), extra_sections=extra,
                     quiz_parts=quiz, written_sections=len(sections) if written is None else written)


def _sections(*parts: int) -> list[SectionFit]:
    names = ["Визначення", "Елементи", "Порядок", "Документи", "П'ятий", "Шостий"]
    return [SectionFit(names[i], p, 400, 514) for i, p in enumerate(parts)]


# ------------------------------------------------------------------ інструкція
def test_ті_самі_розділи_й_бюджет_лише_для_тих_що_не_вміщуються() -> None:
    target = SlideTarget(6, 6, 6)
    text = instruction(FIRST, _report(8, target, _sections(1, 1, 2, 1), quiz=2), target)
    assert text.startswith("Скороти цю презентацію, щоб вона вмістилася на 6 слайдів. ")
    assert "Залиш перший рядок «# …» без змін і рівно 4 розділи змісту «## …» з тими самими назвами." in text
    # 514 знаків на слайд × 0.85 = 436 → 430; 430 // (8 слів × 7.5) = 7 → не більше 5 тез.
    assert "Розділ «Порядок» — до 5 тез, кожна ≈ 8 слів (разом до ≈ 430 знаків)." in text
    assert "«Визначення»" not in text and "об'єднай" not in text
    assert ("Маркери [n] лишай лише ті, що вже є в тексті, і там, де вони стоять; нових фактів і нових "
            "маркерів не додавай.") in text
    assert "Кожна теза — одне речення без вступних слів." in text
    assert "Питання для самоперевірки — 3, відповіді до 80 знаків." in text
    assert text.endswith("Поверни лише Markdown.")


def test_злиття_без_тих_самих_назв() -> None:
    target = SlideTarget(3, 3, 3)
    sections = [SectionFit("Визначення", 1, 310, 470), SectionFit("Елементи", 1, 418, 511),
                SectionFit("Порядок", 2, 882, 514), SectionFit("Документи", 1, 605, 573)]
    text = instruction(FIRST, _report(6, target, sections, extra=2), target)
    assert ("Залиш перший рядок «# …» без змін. Зроби рівно 2 розділи змісту «## …»: об'єднай близькі за "
            "змістом, назву об'єднаного розділу склади з наявних назв.") in text
    assert "з тими самими назвами" not in text and "ті самі назви" not in text
    # Бюджет кожного розділу — з найменшої місткості: 470 × 0.85 = 399 → 390 → 6 → 5 тез.
    assert "Кожен розділ — до 5 тез, кожна ≈ 8 слів (разом до ≈ 390 знаків)." in text
    assert "Питань для самоперевірки не додавай." in text      # для H = 3 слоту вікторини немає


def test_злиття_й_тоді_коли_рендерер_уже_злив_розділи() -> None:
    target = SlideTarget(4, 4, 4)
    text = instruction(FIRST, _report(5, target, _sections(2, 1, 1), written=4), target)
    assert "Зроби рівно 3 розділи змісту «## …»: об'єднай" in text and "з тими самими назвами" not in text


def test_таблиця_в_рядках() -> None:
    target = SlideTarget(6, 6, 6)
    sections = [*_sections(1, 1, 1), SectionFit("Види вогню", 2, 900, 450, table_rows=6)]
    text = instruction(FIRST, _report(7, target, sections, quiz=1), target)
    assert "Розділ «Види вогню» — до 6 рядків таблиці, у клітинці ≈ 8 слів." in text
    assert "Питання для самоперевірки лиши без змін." in text


@pytest.mark.parametrize(("capacity", "theses", "budget"), [(514, 5, 430), (310, 4, 260), (150, 2, 120),
                                                             (80, 2, 60)])
def test_бюджет_у_тезах(capacity: int, theses: int, budget: int) -> None:
    target = SlideTarget(6, 6, 6)
    sections = [SectionFit("Порядок", 2, 900, capacity)]
    text = instruction(FIRST, _report(7, target, sections), target)
    # «до 4 тез»: після «до» — родовий відмінок.
    assert (f"Розділ «Порядок» — до {theses} тез, кожна ≈ {WORDS_PER_THESIS} слів "
            f"(разом до ≈ {budget} знаків).") in text
    assert CHARS_PER_WORD == 7.5 and count.REWRITE_SHRINK == 0.85


QUIZ = "## Питання для самоперевірки\n- Що таке вогнева позиція? — Ділянка місцевості [1].\n"
FIRST_QUIZ = f"{FIRST}\n{QUIZ}"
QUIZ_APART = ("Розділ «## Питання для самоперевірки» до них не входить: лиши його окремим заголовком "
              "«## Питання для самоперевірки» після розділів змісту.")


def test_вікторина_окремим_заголовком_лише_зі_слотом_і_вікториною() -> None:
    target = SlideTarget(6, 6, 6)
    report = _report(8, target, _sections(1, 1, 2, 1), quiz=1)
    # Одразу після речення про розділи: «рівно S розділів» інакше читається й про вікторину (R4-1).
    assert f"рівно 4 розділи змісту «## …» з тими самими назвами. {QUIZ_APART} Маркери" in instruction(
        FIRST_QUIZ, report, target)
    merge = instruction(FIRST_QUIZ, _report(8, target, _sections(1, 1, 1, 1, 1), quiz=1, extra=1), target)
    assert f"назву об'єднаного розділу склади з наявних назв. {QUIZ_APART}" in merge
    assert QUIZ_APART not in instruction(FIRST, report, target)                  # у першому тексті її немає
    small = SlideTarget(4, 4, 4)                                                 # слоту немає
    assert QUIZ_APART not in instruction(FIRST_QUIZ, _report(6, small, _sections(1, 2, 1)), small)


@pytest.mark.parametrize(("quiz", "clause"), [(0, "Питань для самоперевірки не додавай."),
                                              (1, "Питання для самоперевірки лиши без змін."),
                                              (2, "Питання для самоперевірки — 3, відповіді до 80 знаків.")])
def test_вікторина_зі_слотом(quiz: int, clause: str) -> None:
    target = SlideTarget(6, 6, 6)
    assert clause in instruction(FIRST, _report(8, target, _sections(1, 1, 2, 1), quiz=quiz), target)


# ------------------------------------------------------------------ прийняття
SECOND = """# Прив'язка вогневої позиції

## Визначення
- Перша теза [1].

## Елементи
- Третя теза [2].

## Порядок
- Четверта теза [1].

## Документи
- П'ята теза [2].
"""
TARGET = SlideTarget(6, 6, 6)
PLAN = count.plan_for(TARGET)                      # 4 розділи, слот вікторини є
FIRST_REPORT = _report(8, TARGET, _sections(1, 1, 2, 1), quiz=1)


def _accept(second: str = SECOND, report: FitReport | None = None, *, unresolved: list[str] | None = None,
            second_ords: set[int] | None = None) -> Verdict:
    return accept(FIRST, second, FIRST_REPORT, _report(6, TARGET, _sections(1, 1, 1, 1), quiz=1)
                  if report is None else report, PLAN, unresolved=unresolved or [], first_ords={1, 2},
                  second_ords={1, 2} if second_ords is None else second_ords)


def test_приймає_коротший_чинний_текст() -> None:
    assert _accept() == Verdict(True, "accepted")


def test_відкидає_нерозвʼязаний_маркер() -> None:
    assert _accept(unresolved=["[14]"]) == Verdict(False, "unresolved")


def test_відкидає_новий_номер_джерела() -> None:
    assert _accept(second_ords={1, 2, 3}) == Verdict(False, "new_marker")


@pytest.mark.parametrize("second",
                         ["Ось скорочений варіант без заголовка.", "# Прив'язка вогневої позиції\n"])
def test_відкидає_те_що_не_розбирається(second: str) -> None:
    assert _accept(second).reason == "parse"


def test_відкидає_текст_що_не_зібрався() -> None:
    assert accept(FIRST, SECOND, FIRST_REPORT, None, PLAN, unresolved=[], first_ords={1, 2},
                  second_ords={1, 2}) == Verdict(False, "parse")


def test_відкидає_іншу_назву() -> None:
    assert _accept(SECOND.replace("# Прив'язка", "# Інша прив'язка")) == Verdict(False, "title")


def test_назва_порівнюється_без_зайвих_пробілів() -> None:
    assert _accept(SECOND.replace("# Прив'язка вогневої", "#  Прив'язка   вогневої")).accepted


@pytest.mark.parametrize("total", [8, 9])
def test_відкидає_не_коротший(total: int) -> None:
    report = _report(total, TARGET, _sections(1, 1, 1, 1), quiz=1)
    assert _accept(report=report) == Verdict(False, "not_shorter")


def test_відкидає_менше_розділів_ніж_просили() -> None:
    report = _report(5, TARGET, _sections(1, 1, 1), quiz=1)
    assert _accept(report=report) == Verdict(False, "sections")


def test_відкидає_зниклу_вікторину_коли_для_неї_є_слот() -> None:
    report = _report(6, TARGET, _sections(1, 1, 1, 1), quiz=0)
    assert _accept(report=report) == Verdict(False, "quiz")


def test_перший_текст_без_назви_приймається_за_змістом() -> None:
    # Назва першого — із запасної (рядка «# » немає): правило 2 — лише «розбирається», 3 — немає (SC-C-8).
    first = FIRST.split("\n", 1)[1]
    second = SECOND.split("\n", 1)[1]
    verdict = accept(first, second, FIRST_REPORT, _report(6, TARGET, _sections(1, 1, 1, 1), quiz=1), PLAN,
                     unresolved=[], first_ords={1, 2}, second_ords={1, 2})
    assert verdict == Verdict(True, "accepted")
    assert accept(first, SECOND, FIRST_REPORT, _report(6, TARGET, _sections(1, 1, 1, 1), quiz=1), PLAN,
                  unresolved=[], first_ords={1, 2}, second_ords={1, 2}).accepted


def test_без_слоту_вікторина_може_зникнути() -> None:
    target = SlideTarget(4, 4, 4)
    plan = count.plan_for(target)
    assert not plan.quiz
    first = _report(6, target, _sections(1, 2, 1), quiz=0, written=4)
    second = _report(4, target, _sections(1, 1, 1), quiz=0)
    assert accept(FIRST, SECOND, first, second, plan, unresolved=[], first_ords={1, 2},
                  second_ords={1}).accepted


# ------------------------------------------------------------------ R4-1: понижена вікторина
_QUESTIONS = "- Що таке вогнева позиція? — Ділянка місцевості [1].\n- Хто її обирає? — Командир [2].\n"


def test_одне_визначення_вікторини_з_рендерером() -> None:
    assert render_pptx._QUIZ_HEADING is count.QUIZ_HEADING


# Форми, у які модель понижувала «## Питання для самоперевірки» в iter-1 (10 відмов `quiz`), і ще дві.
@pytest.mark.parametrize("demoted", ["**Питання для самоперевірки**", "**Питання для самоперевірки:**",
                                     "### Питання для самоперевірки", "Питання для самоперевірки:"])
def test_понижена_вікторина_знову_заголовок(demoted: str) -> None:
    second = f"{SECOND}{demoted}\n{_QUESTIONS}"
    text, repaired = repair_quiz_heading(FIRST_QUIZ, second, PLAN)
    assert repaired and demoted not in text.split("\n")
    assert f"- П'ята теза [2].\n\n## Питання для самоперевірки\n{_QUESTIONS}" in text
    # Рендерер знову бачить вікторину, а правило 6 її знаходить.
    assert render_pptx.fit_report(parse_markdown(text), {}, TARGET).quiz_parts > 0


def test_заголовок_першого_тексту_дослівно() -> None:
    first = FIRST_QUIZ.replace("## Питання для самоперевірки", "## Контрольні питання")
    text, repaired = repair_quiz_heading(first, f"{SECOND}\n**Контрольні питання**\n{_QUESTIONS}", PLAN)
    assert repaired and "\n\n## Контрольні питання\n" in text and "**Контрольні питання**" not in text


def test_не_лагодить_коли_заголовок_уже_є() -> None:
    second = f"{SECOND}\n## Питання для самоперевірки\n**Питання для самоперевірки**\n{_QUESTIONS}"
    assert repair_quiz_heading(FIRST_QUIZ, second, PLAN) == (second, False)


def test_не_лагодить_двох_кандидатів() -> None:
    second = f"{SECOND}\n**Питання для самоперевірки**\n{_QUESTIONS}\n**Контрольні питання**\n{_QUESTIONS}"
    assert repair_quiz_heading(FIRST_QUIZ, second, PLAN) == (second, False)


# R4-7.3: лише повна назва вікторини й лише з питаннями після неї.
@pytest.mark.parametrize(
    "tail",
    [
        f"Самоконтроль особового складу\n{_QUESTIONS}",
        f"Перевірте себе перед виходом\n{_QUESTIONS}",
        "**Питання для самоперевірки**\n- Ділянка місцевості для гармат [1].\n",
        f"**Питання для самоперевірки**\n\n## Висновок\n{_QUESTIONS}",
    ],
)
def test_не_лагодить_звичайний_рядок_чи_назву_без_питань(tail: str) -> None:
    second = f"{SECOND}\n{tail}"
    assert repair_quiz_heading(FIRST_QUIZ, second, PLAN) == (second, False)


@pytest.mark.parametrize("line", ["- **Питання для самоперевірки**", "* Питання для самоперевірки:",
                                  "**Питання для самоперевірки: що таке ВП?**",
                                  "**Питання для самоперевірки [1]**"])
def test_не_лагодить_пункт_питання_чи_рядок_з_маркером(line: str) -> None:
    second = f"{SECOND}\n{line}\n{_QUESTIONS}"
    assert repair_quiz_heading(FIRST_QUIZ, second, PLAN) == (second, False)


def test_не_лагодить_коли_в_першому_тексті_вікторини_не_було() -> None:
    second = f"{SECOND}\n**Питання для самоперевірки**\n{_QUESTIONS}"
    assert repair_quiz_heading(FIRST, second, PLAN) == (second, False)


def test_не_лагодить_без_слоту() -> None:
    plan = count.plan_for(SlideTarget(4, 4, 4))
    assert not plan.quiz
    second = f"{SECOND}\n**Питання для самоперевірки**\n{_QUESTIONS}"
    assert repair_quiz_heading(FIRST_QUIZ, second, plan) == (second, False)


# ------------------------------------------------------------------ R4-2 / R4-7.1: службові речення моделі
# Таблиця R4-7.1: кожен службовий рядок з усіх збережених текстів iter-1 і iter-2 та E2E — дослівно,
# без виділення. Більше нічого правило не прибирає (V2 протоколу R4-7.6).
OBSERVED_META = [
    "Надані уривки достатньо для формування 4 слайдів з 3 розділами.",
    "Недостатньо джерел для повного розкриття теми.",
    "У завантажених матеріалах немає інформації для створення третього слайда.",
    "В завантажених матеріалах немає інформації для створення третього слайда.",
    "У завантажених матеріалах немає інформації для створення четвертого слайда, що деталізувало б лише "
    "топогеодезичну прив'язку.",
    "У наданих джерелах немає інформації для створення третього слайда, який би деталізував порядок "
    "зайняття вогневої позиції батареєю.",
    "У наданих джерелах немає матеріалу для створення четвертого слайда.",
    "У завантажених матеріалах цього немає.",
    "З наданих матеріалів немає інформації про порядок зайняття вогневої позиції (непідготовлена з "
    "попередньою розвідкою) у форматі об'єднання в три розділи.",
    "Пояснення: В завантажених матеріалах немає інформації для створення третього розділу з назвою "
    "\"Підготовка до ведення вогню на позиції\", оскільки його зміст частково об'єднано у третій розділ, щоб "
    "відповідати вимозі про три розділи.",
]
# Зміст на ту саму тему без [n] — лишається (R4-7.1, «Must keep»): про матеріали, джерела, документи
# підрозділу, а не про надані моделі уривки.
MUST_KEEP = [
    "Маскувальних матеріалів має бути достатньо для всіх машин.",
    "Поблизу вогневої позиції немає джерел води.",
    "Джерела живлення відсутні на закритій позиції.",
    "Документи керування вогнем не містять поправок на вітер.",
    "Документів прив'язки немає — дані беруть з карти.",
    "Матеріали маскування бракує у підрозділі.",
    "Фрагментація снаряда відсутня при малих кутах.",
    "Слайд-проектор використовують на заняттях.",
    "Наданих підрозділу матеріалів маскування недостатньо — запитують у старшого начальника.",
    "Надані підрозділу матеріали маскування розподіляють між екіпажами.",
    "Знайдені документи противника негайно передають у штаб.",
    "Завантажені боєприпаси перевіряють перед стрільбою.",
    "Недостатньо матеріалів маскування для всіх машин.",
    "Немає інформації про противника — посилюють розвідку.",
    "Довідкові документи не містять даних про висоти — уточнюють за картою.",
    "Джерела світла на позиції не допускаються.",
    "У документах прив'язки відсутні дані про висоти — їх уточнюють.",
    # Ітерація 3c (SC-C-12): «відповідно» — не «відповідь»; між «наданих» і «документах» — не займенник.
    "Немає даних метеобюлетеня — поправки визначають відповідно до таблиць стрільби.",
    "В наданих штабом документах відсутні дані про мінні поля — їх уточнюють розвідкою.",
    "У наданих командиром матеріалах немає координат цілі — їх визначають засічкою.",
    "Немає відомостей про противника — призначають відповідальних за розвідку.",
    "Недостатньо матеріалів для маскування — відповідно до наказу їх запитують у тилу.",
    # Ітерація 3d: «питання» в сенсі «справа» — теж зміст.
    "Бракує відомостей про противника — це питання розвідки.",
    "Недостатньо часу — питання вирішує командир.",
    "Немає даних про погоду — питання стрільби вирішує старший офіцер.",
    "Недостатньо матеріалів для обладнання позиції — питання постачання вирішує тил.",
]
_BODY = "# Т\n\n## Перший\n- Теза перша [1].\n- Теза друга [2].\n\n## Другий\n- Теза третя [1].\n"


@pytest.mark.parametrize("form", ["{}", "- {}", "*{}*", "**{}**"])
@pytest.mark.parametrize("line", OBSERVED_META)
def test_службове_речення_прибирається(line: str, form: str) -> None:
    text = _BODY.replace("- Теза друга [2].\n", f"- Теза друга [2].\n{form.format(line)}\n")
    assert drop_meta_lines(text) == (_BODY.strip(), 1)


def test_зразки_службових_рядків_не_повторюються() -> None:
    assert len(OBSERVED_META) == len(set(OBSERVED_META)) == 10


# M1 із займенником між словами й M3 з іменником «відповідь» у відмінку — теж службові (SC-C-12).
@pytest.mark.parametrize("line", ["У ваших завантажених матеріалах цього немає.",
                                  "У наданих вами документах цього немає.",
                                  "Недостатньо джерел для повної відповіді.",
                                  "Недостатньо інформації, щоб відповісти на це питання."])
def test_службове_речення_із_займенником_чи_відповіддю(line: str) -> None:
    text = f"{_BODY}{line}\n"
    assert drop_meta_lines(text) == (_BODY.strip(), 1)


def test_розділювач_перед_службовим_реченням_іде_разом_із_ним() -> None:
    text = f"{_BODY}\n***\n\n{OBSERVED_META[0]}\n"
    assert drop_meta_lines(text) == (_BODY.strip(), 1)
    # Розділювач перед змістом лишається.
    kept = f"{_BODY}\n---\n\n- Теза четверта [2].\n"
    assert drop_meta_lines(kept) == (kept, 0)


def test_розділ_що_спорожнів_іде_разом_із_заголовком() -> None:
    text = f"{_BODY}\n## Третій\n\n***\n\n{OBSERVED_META[-2]}\n"
    assert drop_meta_lines(text) == (_BODY.strip(), 1)


@pytest.mark.parametrize(
    "text",
    [
        # Теза з [n] про слайди — зміст, а не службове речення.
        f"{_BODY}- На слайді карти позначають вогневі позиції [1].\n",
        f"{_BODY}- **Документи** немає потреби дублювати [2].\n",
        # Без [n], але й без службових слів.
        f"{_BODY}- Вогнева позиція обладнується заздалегідь.\n",
        # Відповіді вікторини без [n] — навіть зі службовими словами.
        f"{_BODY}\n## Питання для самоперевірки\n- Чи достатньо одного документа? — Ні, немає.\n"
        "Скільки слайдів має карта? — Жодного.\n",
        # Клітинки таблиці.
        f"{_BODY}\n| Документ | Відмітка |\n|---|---|\n| Картка прив'язки | немає |\n",
    ],
)
def test_зміст_лишається(text: str) -> None:
    assert drop_meta_lines(text) == (text, 0)


@pytest.mark.parametrize("form", ["{}", "- {}"])
@pytest.mark.parametrize("line", MUST_KEEP)
def test_зміст_без_маркера_на_тему_матеріалів_лишається(line: str, form: str) -> None:
    text = f"{_BODY}{form.format(line)}\n"
    assert drop_meta_lines(text) == (text, 0)


# R4-7.2: вікторина, понижена моделлю, теж захищена — і тоді, коли ремонт заголовка не спрацював.
_QUIZ_META = "- Чого немає в наданих матеріалах? — Даних про висоти."


@pytest.mark.parametrize("heading", ["### Питання для самоперевірки", "**Питання для самоперевірки**",
                                     "Контрольні питання:"])
def test_понижена_вікторина_захищена(heading: str) -> None:
    for line in ("- Які матеріали? Матеріалів немає.", _QUIZ_META):
        text = f"{_BODY}\n{heading}\n{line}\n"
        assert drop_meta_lines(text) == (text, 0)
    # Той самий рядок поза вікториною — службовий (M1): захист дає саме вікторина.
    assert drop_meta_lines(f"{_BODY}{_QUIZ_META}\n") == (_BODY.strip(), 1)


def test_захист_вікторини_до_наступного_розділу() -> None:
    text = f"{_BODY}\n### Питання для самоперевірки\n{_QUIZ_META}\n\n## Висновок\n{OBSERVED_META[2]}\n"
    kept = f"{_BODY}\n### Питання для самоперевірки\n{_QUIZ_META}"
    assert drop_meta_lines(text) == (kept, 1)
