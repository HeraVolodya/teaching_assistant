"""Презентація під названу кількість слайдів (`render_pptx._fit_to_target`, TASK-20261213).

Викладач пише «на 4 слайди» й рахує всі слайди файлу, з титулом (Q1). Рендерер доводить колоду
до цілі сам: ущільнює розділи до 18 pt, зливає зайві, вікторину без слоту кладе в нотатки. Що
не вмістилося, перевищує ціль із причиною в `stats` — текст не губиться ніколи. Без кількості
колода та сама, що до зміни: кожна частина з тим самим змістом.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest
from PIL import Image
from pptx import Presentation
from pptx.util import Emu

from app.export import count, render_pptx
from app.export.intent import SlideTarget
from app.export.outline import MARKER_RE, parse_markdown, plain, strip_markers
from app.export.render import SourceRef, cited_sources, render_document
from app.export.theme import THEME
from tests.test_export_render import DAY, DECKS, QUOTE, SOURCES, _frames, _is_dark, _leaves, content_area

# Живий Markdown користувача (13.12.2026, перевірено: без персональних даних) — крок 0 плану.
TOPO_USER = """# Топогеодезична прив'язка вогневих позицій

## Визначення та завдання топогеодезичної підготовки
- Топогеодезична підготовка артилерії включає забезпечення підрозділів вихідними топогеодезичними даними [1].
- Вона передбачає проведення заходів для забезпечення своєчасності та якості виконання топогеодезичної \
прив'язки [1].
- Основні етапи: топогеодезична прив'язка вогневих позицій (пунктів) та контроль цієї прив'язки [1].

## Елементи топогеодезичної прив'язки вогневої позиції
- Прив'язка вогневої позиції вимагає визначення:
 - Прямокутних координат (Х, Y) та абсолютної висоти (h) точки стояння основної гармати [1].
 - Кутомірів із точки стояння основної гармати по основній та запасних точках наводки [1].
 - Дирекційних кутів одного-двох орієнтирних напрямків із точки стояння бусолі (візира машини) старшого \
офіцера батареї [1].
- Може бути провішено основний напрямок стрільби з точки стояння основної гармати [1].

## Порядок постановки завдання на прив'язку вогневої позиції
- **При постановці завдання на здійснення топогеодезичної прив'язки вогневої позиції обслузі машини старшого \
офіцера батареї (групі самоприв'язки) старший офіцер батареї зазначає:** [1].
 - Точки стояння основної гармати та бусолі (машини) старшого офіцера батареї, а також порядок їх \
закріплення на місцевості [1].
 - Дирекційний кут основного напрямку стрільби; точки наводки й орієнтирні напрямки (орієнтири); спосіб \
визначення координат та дирекційних кутів орієнтирних напрямків [1].
 - Початкові контурні точки та способи контролю виконаної роботи, а також час початку і закінчення роботи [1].
- **При топогеодезичній прив'язці топогеодезичним підрозділом старший офіцер батареї вказує:** [1].
 - Точки стояння основної гармати та бусолі (машини) старшого офіцера батареї, порядок закріплення цих точок \
на місцевості [1].
 - Точки наводки й орієнтирні напрямки; місце і час одержання результатів топогеодезичної прив'язки [1].

## Документування та контроль топогеодезичної прив'язки
- **Картка топогеодезичної прив'язки (Ктп):** документ, що відображає результати топоприв'язування позиції, \
пунктів та постів [2].
 - У ній зазначаються координати точок, їх абсолютні висоти, дирекційні кути орієнтирних напрямів та способи \
їх визначення [2].
 - Ктп також може містити координати точок у сусідній зоні, значення поправки у дирекційний кут за перехід \
із зони в зону, а також широту і зближення меридіанів точки, що прив'язується [2].
 - У картці контролю топоприв'язування міститься номер підрозділу, що контролює способи контролю координат і \
дирекційних кутів та розбіжності між визначеними і контрольними даними [2].

## Питання для самоперевірки
- Які три основні елементи включає топогеодезична прив'язка вогневої позиції? — Визначення прямокутних \
координат (Х, Y) та абсолютної висоти (h) точки стояння основної гармати; кутомірів по точках наводки; \
дирекційних кутів орієнтирних напрямків [1].
- Які дані зазначаються у картці топогеодезичної прив'язки? — Координати точок, їх абсолютні висоти, \
дирекційні кути орієнтирних напрямів та способи їх визначення [2].
- Хто повинен визначити координати вогневої позиції після прибуття на неї? — Старший офіцер батареї \
(командир вогневого взводу) або група самоприв'язки [1].
"""
TOPO_SOURCES = {1: SourceRef(1, "Підручник з топогеодезичної підготовки", "с. 10"),
                2: SourceRef(2, "Посібник з топогеодезії", "с. 20")}
_REASONS = ("over", "over_quiz", "over_sources", "extra", "quiz_notes", "short")


def _render(text: str, target: SlideTarget | None, sources: dict[int, SourceRef] = SOURCES):
    return render_document(parse_markdown(text, fallback_title="запасна"), "pptx", sources, today=DAY,
                           target=target)


def _digest(data: bytes) -> str:
    """sha256 усіх частин pptx, крім docProps (час створення), — як у знімку кроку 0."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        lines = "".join(f"{n}:{hashlib.sha256(z.read(n)).hexdigest()}\n" for n in sorted(z.namelist())
                        if not n.startswith("docProps/"))
    return hashlib.sha256(lines.encode()).hexdigest()


def _reasons(stats: dict[str, int]) -> dict[str, int]:
    return {k: v for k, v in stats.items() if k in _REASONS}


_SQUASH = re.compile(r"[^\w]+")


def _squash(text: str) -> str:
    return _SQUASH.sub("", strip_markers(plain(text))).lower()


def _deck_text(data: bytes) -> str:
    """Увесь текст колоди й нотаток доповідача, без розділових знаків і маркерів [n]."""
    out: list[str] = []
    for slide in Presentation(io.BytesIO(data)).slides:
        for shape in _leaves(slide.shapes):
            out += [frame.text for frame in _frames(shape)]
        if slide.has_notes_slide:
            out.append(slide.notes_slide.notes_text_frame.text)
    return _squash(" ".join(out))


def _pieces(text: str) -> list[str]:
    """Тези, рядки таблиць і пари вікторини («Питання? — Відповідь» — двома шматками)."""
    outline = parse_markdown(text, fallback_title="запасна")
    out: list[str] = []
    for block in outline.blocks:
        texts = [*block.items, *block.header, *(cell for row in block.rows for cell in row)]
        if block.kind == "paragraph":
            texts.append(block.text)
        out += [piece for t in texts for piece in t.split(" — ") if _squash(piece)]
    return out


def _missing(text: str, data: bytes) -> list[str]:
    blob = _deck_text(data)
    return [piece for piece in _pieces(text) if _squash(piece) not in blob]


def _body_sizes(data: bytes) -> dict[int, set[float]]:
    """Кеглі тексту змісту кожного світлого слайда (без заголовків і маркерів [n])."""
    out: dict[int, set[float]] = {}
    for number, slide in enumerate(Presentation(io.BytesIO(data)).slides, start=1):
        if _is_dark(slide):
            continue
        top, bottom = content_area(slide)
        sizes: set[float] = set()
        for shape in _leaves(slide.shapes):
            if shape.top.inches < top - 0.01 or Emu(shape.top + shape.height).inches > bottom + 0.01:
                continue
            for frame in _frames(shape):
                sizes |= {r.font.size.pt for p in frame.paragraphs for r in p.runs
                          if r.text.strip() and not MARKER_RE.fullmatch(r.text.strip()) and r.font.size}
        out[number] = sizes
    return out


# ------------------------------------------------------------- без кількості
# Знімок кроку 0 (до зміни): зміст кожної частини колоди й підсумок для кожної колоди DECKS.
# Порівнюється зміст, а не байти, бо байти пишуть бібліотеки, різні на різних ОС: XML — lxml,
# а її колеса для Linux і macOS несуть libxml2 2.14, для Windows — 2.11; PNG стискає zlib-ng
# із Pillow. Тому XML — у канонічній формі C14N 2.0 без пробілів між елементами, PNG — режим,
# розмір і пікселі, решта частин — як є. Колоду без кількості змінено навмисно — перезаписати
# знімок із backend/: `python -m tests.test_export_render_count`.
_GOLDEN_PATH = Path(__file__).with_name("export_no_count_golden.json")
# Час створення й зміни в docProps/core.xml — це datetime.now() рендера, а не зміст колоди.
_STAMPS = ("{http://purl.org/dc/terms/}created", "{http://purl.org/dc/terms/}modified")
# Зонд частини у знімку — довжина й короткі (_HASH знаків) хеші кожних _CHUNK байт змісту. За ним
# повідомлення про падіння показує ділянку навколо першої різниці: на CI колоду не відкрити.
_CHUNK, _HASH = 128, 6


def _content(name: str, data: bytes) -> bytes:
    """Зміст частини pptx без слідів бібліотеки, що її записала."""
    if name.endswith((".xml", ".rels")):
        root = ElementTree.fromstring(data)
        if name == "docProps/core.xml":
            for stamp in [e for e in root if e.tag in _STAMPS]:
                root.remove(stamp)
        for element in root.iter():
            if len(element):  # XML-пробіли між елементами — не зміст; текст листків лишається як є
                if element.text is not None and not element.text.strip(" \t\r\n"):
                    element.text = None
                for child in element:
                    if child.tail is not None and not child.tail.strip(" \t\r\n"):
                        child.tail = None
        return ElementTree.canonicalize(ElementTree.tostring(root, encoding="unicode"),
                                        rewrite_prefixes=True).encode()
    if name.endswith(".png"):
        with Image.open(io.BytesIO(data)) as image:
            return f"{image.mode} {image.size} {sorted(image.info.items())!r}\n".encode() + image.tobytes()
    return data


def _contents(name: str) -> tuple[dict[str, int], dict[str, bytes]]:
    """Підсумок і зміст кожної частини колоди без кількості."""
    rendered = _render(DECKS[name], None)
    with zipfile.ZipFile(io.BytesIO(rendered.data)) as z:
        return rendered.stats, {n: _content(n, z.read(n)) for n in sorted(z.namelist())}


def _probe(name: str, content: bytes) -> str:
    """Зонд змісту: PNG — режим, розмір і хеш пікселів; решта — довжина й хеші шматків по _CHUNK байт."""
    if name.endswith(".png"):
        header, _, pixels = content.partition(b"\n")
        return f"{header.decode()}, пікселі {hashlib.sha256(pixels).hexdigest()[:12]}"
    chunks = (content[i:i + _CHUNK] for i in range(0, len(content), _CHUNK))
    return f"{len(content)} " + "".join(hashlib.sha256(chunk).hexdigest()[:_HASH] for chunk in chunks)


def _change(name: str, was: str | None, now: bytes | None) -> str:
    """Що сталося з частиною, одним рядком: було → стало, а для тексту — ділянка біля першої різниці."""
    if now is None:
        return "частини більше немає"
    if name.endswith(".png"):
        return f"{was or 'нова'} → {_probe(name, now)}"
    length, _, old = (was or "— ").partition(" ")
    new = _probe(name, now).partition(" ")[2]
    step = range(0, len(new), _HASH)
    start = next((i for i in step if new[i:i + _HASH] != old[i:i + _HASH]), len(new)) // _HASH * _CHUNK
    excerpt = now[max(0, start - 36):start + _CHUNK + 36].decode("utf-8", "replace")
    return f"довжина {length} → {len(now)}, перша різниця в байтах {start}–{start + _CHUNK - 1}: {excerpt!r}"


def _differences(was: dict[str, str], now: dict[str, bytes], probes: dict[str, str]) -> list[str]:
    """Змінені частини: перша з кожної теки з поясненням і скільки ще змінилося в тій теці."""
    folders: dict[str, list[str]] = {}
    for n in sorted(was.keys() | now.keys()):
        if n not in now or was.get(n) != hashlib.sha256(now[n]).hexdigest():
            folders.setdefault(n.rpartition("/")[0], []).append(n)
    lines = []
    for first, *rest in folders.values():
        more = f" (і ще {len(rest)} у цій теці)" if rest else ""
        lines.append(f"  {first}{more}: {_change(first, probes.get(was.get(first, '')), now.get(first))}")
    return lines


def _libraries() -> str:
    from lxml import etree
    from PIL import __version__ as pillow
    from PIL import features

    lxml, libxml2 = (".".join(map(str, v[:3])) for v in (etree.LXML_VERSION, etree.LIBXML_VERSION))
    return f"lxml {lxml}, libxml2 {libxml2}, Pillow {pillow}, zlib {features.version('zlib')}"


@pytest.mark.parametrize("name", DECKS)
def test_без_кількості_колода_як_була(name: str) -> None:
    golden = json.loads(_GOLDEN_PATH.read_text(encoding="utf-8"))
    stats, contents = _contents(name)
    assert stats == golden["decks"][name]["stats"]
    changed = _differences(golden["decks"][name]["parts"], contents, golden["probes"])
    assert not changed, f"«{name}»: змінилися частини ({_libraries()}):\n" + "\n".join(changed)


# ------------------------------------------------------------- TOPO_USER
# Очікування кроку 0.5 (зафіксовані до реалізації): слайдів усього й причини перевищення.
@pytest.mark.parametrize(
    ("n", "total", "reasons"),
    [
        (3, 6, {"over": 1, "extra": 2, "quiz_notes": 1}),
        (4, 6, {"over": 1, "extra": 1, "quiz_notes": 1}),
        (6, 8, {"over": 1, "over_quiz": 1}),
        (10, 11, {"over": 1, "over_quiz": 1}),
    ],
)
def test_живий_текст_користувача_дає_виміряні_числа(n: int, total: int, reasons: dict[str, int]) -> None:
    rendered = _render(TOPO_USER, SlideTarget(n, n, n), TOPO_SOURCES)
    assert len(Presentation(io.BytesIO(rendered.data)).slides) == total
    assert rendered.stats["total"] == total
    assert (rendered.stats["target_lo"], rendered.stats["target_hi"], rendered.stats["asked"]) == (n, n, n)
    assert _reasons(rendered.stats) == reasons
    assert _missing(TOPO_USER, rendered.data) == []
    # Той самий підсумок дає й `fit_report` — без запису pptx (тригер скорочення), і збирання
    # повертає саме його, без другого проходу підгонки (SC-C-9).
    outline = parse_markdown(TOPO_USER, fallback_title="запасна")
    report = render_pptx.fit_report(outline, TOPO_SOURCES, SlideTarget(n, n, n))
    assert report.total == report.counted == total and report.written_sections == 4
    assert rendered.fit == report
    assert _render(TOPO_USER, None, TOPO_SOURCES).fit is None


def test_вікторина_без_слоту_в_нотатках_останнього_слайда_змісту() -> None:
    rendered = _render(TOPO_USER, SlideTarget(4, 4, 4), TOPO_SOURCES)
    slides = list(Presentation(io.BytesIO(rendered.data)).slides)
    notes = slides[-1].notes_slide.notes_text_frame.text
    assert "Питання для самоперевірки (без окремого слайда):" in notes
    assert "Відповідь: Координати точок" in notes
    assert all("Питання для самоперевірки" not in (s.shapes.title.text_frame.text if s.shapes.title else "")
               for s in slides)
    # Без слайда-підсумку походження файлу — у нотатках титулу.
    assert "Сформовано асистентом викладача" in slides[0].notes_slide.notes_text_frame.text


def test_джерела_питань_у_нотатках_повними_назвами() -> None:
    # [2] — лише у вікторині: слайда джерел на 2 слайди немає, тож повна назва — у нотатках (SC-C-2).
    text = ("# Т\n\n## Розділ\n- Теза перша [1].\n- Теза друга [1].\n\n"
            "## Питання для самоперевірки\n- Що таке вогнева позиція? — Ділянка місцевості [1][2].\n")
    rendered = _render(text, SlideTarget(2, 2, 2), TOPO_SOURCES)
    assert rendered.stats.get("quiz_notes") == 1 and rendered.stats["total"] == 2
    notes = list(Presentation(io.BytesIO(rendered.data)).slides)[-1].notes_slide.notes_text_frame.text
    assert f"Джерела слайда:\n[1] {TOPO_SOURCES[1].full()}" in notes
    assert notes.endswith(f"Джерела питань:\n[2] {TOPO_SOURCES[2].full()}")
    assert notes.count(TOPO_SOURCES[1].full()) == 1                # [1] уже в «Джерелах слайда»


@pytest.mark.parametrize("n", [3, 4])
def test_без_слоту_й_без_вікторини_картка_про_це_каже(n: int) -> None:
    text = "# Т\n\n## Перший\n- Теза перша [1].\n\n## Другий\n- Теза друга [2].\n"
    stats = _render(text, SlideTarget(n, n, n), TOPO_SOURCES).stats
    assert stats["quiz_omitted"] == 1 and "quiz_notes" not in stats
    # Вікторину написано — вона в нотатках, а не «пропущена».
    stats = _render(TOPO_USER, SlideTarget(n, n, n), TOPO_SOURCES).stats
    assert stats["quiz_notes"] == 1 and "quiz_omitted" not in stats


def test_зі_слотом_вікторину_не_оголошують_пропущеною() -> None:
    text = "# Т\n\n## Перший\n- Теза перша [1].\n\n## Другий\n- Теза друга [2].\n"
    assert "quiz_omitted" not in _render(text, SlideTarget(5, 5, 5), TOPO_SOURCES).stats


_MANY = {i: SourceRef(i, f"Настанова з бойової роботи, частина {i}", f"с. {10 * i}") for i in range(1, 11)}


@pytest.mark.parametrize("n", [6, 7])
def test_добір_до_нижньої_межі_не_виходить_за_верхню(n: int) -> None:
    # Мало змісту й десять джерел — список джерел на два слайди. На 6 він не вміщується (5 + 2 > 6):
    # замість нього — слайд змісту; на 7 джерела в плані з самого початку (SC-C-4).
    text = ("# Т\n\n" + "\n\n".join(
        f"## Розділ {s}\n" + "\n".join(f"- Коротка теза {s}.{i} [{3 * s + i - 3}]." for i in range(1, 4))
        for s in range(1, 4)) + "\n\n## Питання для самоперевірки\n- Що таке ВП? — Ділянка [10].\n")
    stats = _render(text, SlideTarget(n, n, n), _MANY).stats
    assert stats["total"] <= n and "over_sources" not in stats and "over" not in stats


@pytest.mark.parametrize(
    ("target", "total", "reasons"),
    [(SlideTarget(5, 7, 7), 9, {"over": 1, "over_quiz": 1}),
     (SlideTarget(2, 6, 6), 8, {"over": 1, "over_quiz": 1})],
)
def test_діапазон_і_межа(target: SlideTarget, total: int, reasons: dict[str, int]) -> None:
    rendered = _render(TOPO_USER, target, TOPO_SOURCES)
    assert rendered.stats["total"] == total and _reasons(rendered.stats) == reasons
    assert (rendered.stats["target_lo"], rendered.stats["target_hi"]) == (target.lo, target.hi)


@pytest.mark.parametrize(("target", "total"), [(SlideTarget(5, 7, 7), 6), (SlideTarget(2, 6, 6), 5)])
def test_діапазон_що_вміщується_без_причин(target: SlideTarget, total: int) -> None:
    rendered = _render(DECKS["topo"], target)
    assert rendered.stats["total"] == total and _reasons(rendered.stats) == {}


def test_замало_змісту_на_нижню_межу() -> None:
    rendered = _render(DECKS["topo"], SlideTarget(10, 10, 10))
    assert rendered.stats["total"] < 10 and _reasons(rendered.stats) == {"short": 1}
    assert _missing(DECKS["topo"], rendered.data) == []


def test_детерміновано() -> None:
    first = _render(TOPO_USER, SlideTarget(4, 4, 4), TOPO_SOURCES)
    second = _render(TOPO_USER, SlideTarget(4, 4, 4), TOPO_SOURCES)
    assert _digest(first.data) == _digest(second.data) and first.stats == second.stats


# ----------------------------------------------------- кегль: більший, поки не коштує слайда
_WORDS = ["вогнева", "позиція", "батареї", "обладнується", "з", "урахуванням", "маскування", "рельєфу",
          "місцевості", "та", "захисту", "особового", "складу"]


def _section(items: int, words: int) -> str:
    out = []
    for i in range(items):
        text = " ".join(_WORDS[(i + j) % len(_WORDS)] for j in range(words))
        out.append(f"- {text.capitalize()} [{1 + i % 2}].")
    return "\n".join(out)


COMPACT = _section(4, 19)       # уміщується на один слайд з проміжком `inner_gap`, кегль той самий
DENSE = _section(4, 24)         # уміщується на один слайд лише на щільному кеглі 18 pt


def _attempts(body: str) -> dict[str, int]:
    plan = render_pptx._plan(parse_markdown(f"# Т\n\n## Розділ\n{body}"))[0]
    kind = render_pptx.layout.candidates(plan)[0]
    return {a: len(render_pptx._attempt_parts(kind, plan, None, THEME.type.title[-1], a))
            for a in ("normal", "compact", "dense")}


def test_щільний_кегль_лише_там_де_без_нього_не_вміщується() -> None:
    # Передумови фікстур: перший розділ стискається проміжком, другий — лише кеглем.
    assert _attempts(COMPACT)["normal"] == 2 and _attempts(COMPACT)["compact"] == 1
    assert _attempts(DENSE)["compact"] == 2 and _attempts(DENSE)["dense"] == 1
    text = f"# Обладнання позиції\n\n## Перший розділ\n{COMPACT}\n\n## Другий розділ\n{DENSE}"
    rendered = _render(text, SlideTarget(3, 3, 3))
    assert rendered.stats["total"] == 3 and _reasons(rendered.stats) == {}
    sizes = _body_sizes(rendered.data)
    assert min(sizes[2]) >= THEME.type.body[-1]                  # ≥ 19 pt: проміжок, а не кегль
    assert sizes[3] == {THEME.type.body_dense}                   # 18 pt — лише цей розділ


# ------------------------------------------------------------------ злиття
def _plans(text: str) -> list[render_pptx.SlidePlan]:
    return render_pptx._plan(parse_markdown(text, fallback_title="запасна"))


def test_таблиця_вікторина_цитата_й_числа_не_зливаються() -> None:
    text = (f"# Т\n\n## Слова класика\n> {QUOTE} [1]\n\n"
            "## Таблиця\n| Вид | Дальність |\n|---|---|\n| Гаубиця | 15 км [1] |\n| Міномет | 7 км [2] |\n\n"
            "## Цифри\n- Дальність стрільби до 15 км [1]\n- Імовірність ураження цілі 90 % [2]\n\n"
            "## Питання для самоперевірки\n- Що таке ВП? — Ділянка місцевості [1]\n")
    assert not any(render_pptx._mergeable(p) for p in _plans(text))
    # Три розділи змісту на два слоти: злити нічого — колода перевищує ціль із причиною.
    rendered = _render(text, SlideTarget(3, 3, 3))
    assert rendered.stats.get("extra") == 1 and rendered.stats["total"] > 3
    # Числа стають великою цифрою з підписом і без кількості — порівнюємо з колодою без неї.
    assert _missing(text, rendered.data) == _missing(text, _render(text, None).data)


def test_злитий_підзаголовок_без_маркерів_а_джерело_в_маркерах_заголовка() -> None:
    first, second = _plans("# Т\n\n## Перший\n- Теза перша [1]\n\n## Другий [2]\n- Теза друга [2]\n")
    merged = render_pptx._merged(first, second)
    assert merged.title == first.title
    assert merged.items == ["Теза перша [1]", "**Другий**", "Теза друга [2]"]
    assert 2 in merged.title_markers


def test_нумерований_і_ненумерований_не_нумеруються() -> None:
    ordered, plain_ = _plans("# Т\n\n## Кроки\n1. Перший [1]\n2. Другий [1]\n\n## Тези\n- Теза [2]\n")
    assert ordered.ordered and not plain_.ordered
    assert not render_pptx._merged(ordered, plain_).ordered


def test_два_нумеровані_після_підзаголовка_нумеруються_знову() -> None:
    text = ("# Т\n\n## Перший етап\n1. Оглянути місцевість [1]\n2. Визначити місця гармат [1]\n\n"
            "## Другий етап\n1. Обладнати окопи [2]\n2. Замаскувати техніку [2]\n")
    one, two = _plans(text)
    merged = render_pptx._merged(one, two)
    assert merged.ordered
    rendered = _render(text, SlideTarget(2, 2, 2))
    assert rendered.stats["total"] == 2 and _reasons(rendered.stats) == {}
    slide = Presentation(io.BytesIO(rendered.data)).slides[1]
    body = ["Оглянути місцевість [1]", "Визначити місця гармат [1]", "Другий етап", "Обладнати окопи [2]",
            "Замаскувати техніку [2]"]
    bullets = {}
    for shape in _leaves(slide.shapes):
        for frame in _frames(shape):
            for paragraph in frame.paragraphs:
                text = paragraph.text.replace("\xa0", " ").strip()
                if text in body and paragraph._p.pPr is not None:
                    bullets[text] = {child.tag.rsplit("}", 1)[-1] for child in paragraph._p.pPr}
    assert list(bullets) == body
    # Підзаголовок без номера, обидві групи — автонумерація з першого: після абзацу без номера
    # PowerPoint починає лік знову (перевірено COM, крок 8).
    assert "buNone" in bullets["Другий етап"] and "buAutoNum" not in bullets["Другий етап"]
    assert all("buAutoNum" in bullets[t] for t in body if t != "Другий етап")


def test_злиття_не_перевищує_max_items() -> None:
    text = ("# Т\n\n## Перший\n- А [1]\n- Б [1]\n- В [1]\n\n## Другий\n- Г [2]\n- Д [2]\n- Е [2]\n")
    content = _plans(text)
    assert render_pptx._merge_once(content, {}, THEME.type.title[-1]) is None
    rendered = _render(text, SlideTarget(2, 2, 2))
    assert rendered.stats.get("extra") == 1


# ------------------------------------------------- живий Markdown × кількість
_CASES = [("topo_user", TOPO_USER, TOPO_SOURCES), *((name, text, SOURCES) for name, text in DECKS.items())]


@pytest.mark.parametrize("n", [3, 4, 6, 10])
@pytest.mark.parametrize(("name", "text", "sources"), _CASES, ids=[c[0] for c in _CASES])
def test_з_кількістю_не_дрібніше_18_і_без_втрат(name: str, text: str, sources: dict[int, SourceRef],
                                                n: int) -> None:
    target = SlideTarget(n, n, n)
    rendered = _render(text, target, sources)
    assert len(Presentation(io.BytesIO(rendered.data)).slides) == rendered.stats["total"]
    sizes = _body_sizes(rendered.data)
    assert all(size >= THEME.type.body_dense for slide in sizes.values() for size in slide), name
    # Без кількості цього тексту видно стільки ж: з кількістю не губиться нічого.
    assert _missing(text, rendered.data) == _missing(text, _render(text, None, sources).data)
    outline = parse_markdown(text, fallback_title="запасна")
    _, _, placed = render_pptx._render(outline, sources, cited_sources(outline, sources), day="23.11.2026",
                                       target=target)
    assert not any(p.overflow or p.cut for p in placed)
    # Ціль або досягнуто, або перевищення пояснено причиною.
    total = rendered.stats["total"]
    assert target.lo <= total <= target.hi or _reasons(rendered.stats), (name, total)


# ------------------------------------------------------------- обидва прочитання
@pytest.mark.parametrize(
    ("n", "counted", "reasons"),
    [
        (3, 7, {"over": 1, "over_quiz": 1, "extra": 2}),
        (4, 7, {"over": 1, "over_quiz": 1, "extra": 1}),
        (6, 7, {"over": 1, "over_quiz": 1}),
        (10, 10, {}),
    ],
)
def test_прочитання_лише_слайди_змісту(monkeypatch: pytest.MonkeyPatch, n: int, counted: int,
                                       reasons: dict[str, int]) -> None:
    monkeypatch.setattr(count, "MODE", "content")
    rendered = _render(TOPO_USER, SlideTarget(n, n, n), TOPO_SOURCES)
    assert count.counted_total(rendered.stats) == rendered.stats["slides"] == counted
    assert _reasons(rendered.stats) == reasons
    assert len(Presentation(io.BytesIO(rendered.data)).slides) == rendered.stats["total"]
    report = render_pptx.fit_report(parse_markdown(TOPO_USER, fallback_title="запасна"), TOPO_SOURCES,
                                    SlideTarget(n, n, n))
    assert report.counted == counted
    assert _missing(TOPO_USER, rendered.data) == []


if __name__ == "__main__":
    golden: dict[str, dict[str, Any]] = {"decks": {}, "probes": {}}
    for deck in DECKS:
        stats, contents = _contents(deck)
        parts = {n: hashlib.sha256(c).hexdigest() for n, c in contents.items()}
        golden["decks"][deck] = {"stats": stats, "parts": parts}
        golden["probes"].update({parts[n]: _probe(n, c) for n, c in contents.items()})
    _GOLDEN_PATH.write_text(json.dumps(golden, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                            encoding="utf-8", newline="\n")
