"""Перевірка розміщення (`audit.py`): частка заповнення, коди знахідок, перерозкладка в межах родини.

Коробки тут зібрано вручну — такі, які рендерер записує в `Placed` після малювання.
Колоди — ті самі фікстури, що в `test_export_render.py`.
"""

from __future__ import annotations

import time
from dataclasses import replace
from itertools import pairwise

import pytest

from app.export import audit, render_pptx, theme
from app.export.audit import Placed, check, share, used
from app.export.layout import SlidePlan
from app.export.outline import parse_markdown
from app.export.render import SourceRef, cited_sources
from app.export.theme import THEME, Box
from tests.test_export_render import DECKS

GEO = THEME.geometry
FILL = THEME.fill
# Поле слайда з однорядковим заголовком 54 pt; вікно метрики починається на `gap_s` вище.
AREA = Box(GEO.margin, GEO.content_top(1, 54), GEO.content_w, GEO.content_bottom - GEO.content_top(1, 54))
WINDOW = Box(FILL.window_x * GEO.slide_w, AREA.top - GEO.gap_s, GEO.slide_w * (1 - 2 * FILL.window_x),
             FILL.window_bottom * GEO.slide_h - (AREA.top - GEO.gap_s))
SOURCES = {1: SourceRef(1, "Бойова робота артилерії", "с. 72–73"), 2: SourceRef(2, "Бойовий статут", "с. 15")}


def _placed(kind: str = "icon_rows", share_w: float = 0.8, share_h: float = 0.8, **kwargs) -> Placed:
    content = Box(WINDOW.left, WINDOW.top, WINDOW.width * share_w, WINDOW.height * share_h)
    fields = {"panels": (), "icons": (), "overflow": False, **kwargs}
    return Placed(kind, AREA, content, **fields)


def _render(text: str) -> list[Placed]:
    outline = parse_markdown(text, fallback_title="запасна")
    _, _, placed = render_pptx._render(outline, SOURCES, cited_sources(outline, SOURCES), day="01.01.2027")
    return placed


# ------------------------------------------------------------------ used()
def test_частка_рахується_у_вікні_метрики() -> None:
    assert used(_placed(share_w=1, share_h=1)) == pytest.approx(1)
    assert used(_placed(share_w=0.5, share_h=0.8)) == pytest.approx(0.4)
    # Що виходить за вікно (нижче 90 % висоти чи за поле), не рахується.
    spill = Box(WINDOW.left, WINDOW.top + WINDOW.height / 2, WINDOW.width, WINDOW.height)
    assert used(Placed("icon_rows", AREA, spill, (), (), False)) == pytest.approx(0.5)
    # `share` — та сама частка для коробки, ще не поставленої на слайд.
    assert share(WINDOW.width / 2, WINDOW.height, AREA) == pytest.approx(0.5)


# -------------------------------------------------------------- коди знахідок
PANEL = Box(1, 2, 6, 3)                       # 18 in² — більше за 12 % слайда


@pytest.mark.parametrize(("deck", "code"), [
    ([_placed(overflow=True)], "overflow"),
    ([_placed(share_w=0.5, share_h=0.5)], "sparse"),
    ([_placed("icon_rows", 0.5, 0.5, exhausted=True)], "sparse_unavoidable"),
    ([_placed("quiz", 0.5, 0.5)], "sparse_unavoidable"),
    ([_placed(panels=((PANEL, False),))], "empty_panel"),
    ([_placed("icon_rows"), _placed("icon_rows")], "repeat_kind"),
    ([_placed(icons=("shield", "shield"))], "repeat_icon"),
    ([_placed("bullets", 0.3, 0.3, continuation=True)], "sparse_unavoidable"),
    ([_placed(cut=True)], "cut_word"),
], ids=["overflow", "sparse", "exhausted", "fixed-form", "empty-panel", "repeat-kind", "repeat-icon",
        "continuation-tail", "cut-word"])
def test_кожен_код_знахідки(deck: list[Placed], code: str) -> None:
    assert [f.code for f in check(deck)] == [code]


@pytest.mark.parametrize("deck", [
    [_placed("contents", 0.3, 0.3)],                          # службові слайди звільнено (Fill.exempt)
    [_placed("quote", 0.3, 0.3)],
    [_placed("bullets", continuation=True)],                  # повний хвіст продовження
    [_placed("table"), _placed("table")],                     # таблиця й вікторина поспіль — нормально
    [_placed("quiz"), _placed("quiz")],
    [_placed("takeaways", icons=("circle-check",) * 3)],      # галочки висновків однакові навмисно
    [_placed(panels=((PANEL, True),))],                       # панель із текстом
    [_placed("icon_rows"), _placed("icon_rows", continuation=True)],
], ids=["contents", "quote", "continuation", "tables", "quizzes", "takeaways", "panel-with-text",
        "continued"])
def test_без_знахідок(deck: list[Placed]) -> None:
    assert check(deck) == []


# ------------------------------------------------- перерозкладка (R3-1)
GRID4 = SlidePlan("Укриття", ["Щілини [1]", "Бліндажі [2]", "Погреби [2]", "Окопи [1]"])
STEPS3 = SlidePlan("Порядок дій", ["Оглянути позицію [1]", "Окопати гармати [2]", "Замаскувати [1]"],
                   ordered=True)


def test_розріджений_слайд_бере_інший_макет_своєї_родини(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(theme, "AUDIT_RELAYOUT", False)
    (_, [before]), = render_pptx._lay_out([GRID4], 54)
    monkeypatch.setattr(theme, "AUDIT_RELAYOUT", True)
    (_, [after]), = render_pptx._lay_out([GRID4], 54)
    area = render_pptx._area(GRID4.title, 54)
    assert before.kind == "icon_rows" and render_pptx._dry_used(before, area) < FILL.min_slide
    assert after.kind == "icon_grid" and render_pptx._dry_used(after, area) >= FILL.min_slide


def test_кроки_лишаються_кроками_а_не_тезами() -> None:
    (_, [part]), = render_pptx._lay_out([STEPS3], 54)
    assert part.kind in ("steps_h", "steps_v")
    if render_pptx._dry_used(part, render_pptx._area(STEPS3.title, 54)) < FILL.min_slide:
        assert part.exhausted                                   # → sparse_unavoidable, не sparse


def test_таблиця_з_рядком_і_вікторина_з_двох_питань_неуникно_розріджені() -> None:
    placed = _render("# Д\n\n## Дальність\n| Калібр | Опис |\n| --- | --- |\n| 122 мм | Гаубиця [1] |\n\n"
                     "## Питання для самоперевірки\n- Що таке ВП? — Ділянка [1]\n- Хто СОБ? — Офіцер [2]\n")
    assert [(p.kind, f.code) for p in placed for f in check(placed) if f.slide == p.number] == [
        ("table", "sparse_unavoidable"), ("quiz", "sparse_unavoidable")]



# Синтетична копія розділу з живої колоди (крок 7): чотири довгі кроки → два слайди steps_v,
# перший легший за `min_slide`.
SPLIT = ("# Д\n\n## Зайняття підготовленої вогневої позиції відбувається так\n"
         "1. Старший офіцер батареї зупиняє колону вогневих взводів поблизу ВП у укритому місці [2].\n"
         "2. Викликаються командир вогневого взводу, командири гармат, топогеодезист з бусоллю та старший "
         "водій (командир відділення тяги) [2].\n"
         "3. Старший офіцер батареї висувається з ними на ВП та надає вказівки щодо перевірки місцевості, "
         "основного напрямку стрільби, місць гармат і точки наводки, а також порядку зайняття й залишення "
         "позиції [2].\n"
         "4. Старший офіцер батареї подає команду: \"Приготуватися до зайняття вогневої позиції\" [2].\n")


def test_легка_частина_поділеного_розділу_неуникна(monkeypatch: pytest.MonkeyPatch) -> None:
    """Розділ на кілька слайдів не перекладається (R3-8): частини вичерпані, макет той самий."""
    placed = _render(SPLIT)
    assert [(p.kind, p.continuation) for p in placed] == [("steps_v", False), ("steps_v", True)]
    assert used(placed[0]) < FILL.min_slide
    [finding] = check(placed)
    assert finding.code == "sparse_unavoidable" and finding.detail.startswith("split part: steps_v")
    # Без перерозкладки нічого не змінюється: та сама частина — звичайний `sparse`.
    monkeypatch.setattr(theme, "AUDIT_RELAYOUT", False)
    off = _render(SPLIT)
    assert [p.kind for p in off] == [p.kind for p in placed]
    plain = finding.detail.removeprefix("split part: ")
    assert [(f.code, f.detail) for f in check(off)] == [("sparse", plain)]


def test_легкий_хвіст_продовження_видно_в_аудиті() -> None:
    """Хвіст продовження не перекладається (R3-8), але й не зникає з журналу: легкий хвіст —
    `sparse_unavoidable` «split part:» (INFO), з перерозкладкою й без неї (AL-C-6)."""
    tail = _placed("steps_v", 0.3, 0.3, continuation=True)
    [finding] = check([_placed("steps_v"), tail])
    assert (finding.slide, finding.code) == (2, "sparse_unavoidable")
    assert finding.detail.startswith("split part: steps_v: used ")


def test_слово_ширше_за_будь_яку_рамку_дає_знахідку() -> None:
    """Слово, ширше за рядок навіть найширшого макета на нижньому кеглі, не ріжеться мовчки:
    колода збирається, а аудит дає `cut_word` (AL-C-1)."""
    token = "_".join(["ДОДАТОК"] * 14)
    placed = _render(f"# Д\n\n## Файли наказу\n- Наказ {token}.pdf [1]\n- Друга теза слайда [2]\n")
    cut = [(p.kind, f.detail) for p in placed for f in check(placed)
           if f.slide == p.number and f.code == "cut_word"]
    assert len(cut) == 1 and cut[0][0] in ("bullets", "bullets_r"), cut


# ------------------------------------------------------------- фікстури
@pytest.mark.parametrize("name", DECKS)
def test_фікстури_без_знахідок_крім_неуникних(name: str) -> None:
    placed = _render(DECKS[name])
    findings = check(placed)
    unavoidable = [(f.slide, f.detail) for f in findings if f.code == "sparse_unavoidable"]
    print(name, "sparse_unavoidable:", unavoidable)
    assert [f for f in findings if f.code != "sparse_unavoidable"] == []


@pytest.mark.parametrize("name", DECKS)
def test_аудит_і_перерозкладка_швидкі(name: str) -> None:
    """≤ 100 мс на колоду (теплий, найкращий із трьох): розкладка з перерозкладкою й перевірка."""
    sections = render_pptx._plan(parse_markdown(DECKS[name], fallback_title="запасна"))
    placed = _render(DECKS[name])
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        render_pptx._titled_layout(sections)
        audit.check(placed)
        best = min(best, time.perf_counter() - start)
    assert best <= 0.1, best


# ------------------------------------------------- обмін із попереднім слайдом (R3-7)
# Синтетична копія розділів gemma_like: «Маскування» (4 тези) і за ним «Заходи безпеки» (3 тези).
MASK = SlidePlan("Маскування вогневої позиції", [
    "Маскувальні сітки натягують над гарматами й технікою [2].",
    "Сліди руху техніки до позиції ретельно приховують [2].",
    "Демаскувальні ознаки перевіряють спостереженням з боку противника [1].",
    "Хибні позиції відволікають розвідку противника [1]."])
SAFETY = SlidePlan("Заходи безпеки під час робіт", [
    "Роботи ведуть лише справним шанцевим інструментом [1].",
    "Стінки котлованів укріплюють, щоб запобігти обвалам [2].",
    "Під час робіт виставляють спостерігачів за повітрям [2]."])


def _kinds(sections: list[SlidePlan]) -> list[str]:
    return [part.kind for _, parts in render_pptx._lay_out(sections, 54) for part in parts]


def _part(kind: str, plan: SlidePlan, **kwargs) -> render_pptx._Part:
    return render_pptx._Part(kind, plan, **kwargs)


def _fake_fill(monkeypatch: pytest.MonkeyPatch, fills: dict[tuple[str, str], float]) -> None:
    """Заповнення «до малювання» з таблиці: (заголовок, макет) → частка; решта — розріджені 0.4."""
    def fake(part: render_pptx._Part, area: Box) -> float:
        return fills.get((part.plan.title, part.kind), 0.4)

    monkeypatch.setattr(render_pptx, "_dry_used", fake)


def test_обмін_із_попереднім_слайдом_заповнює_обидва() -> None:
    laid = render_pptx._lay_out([MASK, SAFETY], 54)
    parts = [part for _, section_parts in laid for part in section_parts]
    assert [p.kind for p in parts] == ["icon_grid", "icon_rows"]
    assert all(p.relaid and not p.exhausted for p in parts)
    for part in parts:
        assert render_pptx._dry_used(part, render_pptx._area(part.plan.title, 54)) >= FILL.min_slide
    placed = _render(f"# Д\n\n## {MASK.title}\n" + "".join(f"- {i}\n" for i in MASK.items)
                     + f"\n## {SAFETY.title}\n" + "".join(f"- {i}\n" for i in SAFETY.items))
    assert [p.kind for p in placed] == ["icon_grid", "icon_rows"]
    assert check(placed) == []                                  # ні repeat_kind, ні sparse


def test_без_обміну_через_розділ_із_продовженням() -> None:
    first = replace(MASK, items=MASK.items[:2])
    second = replace(MASK, items=MASK.items[2:], continuation=True)
    exhausted = [_part("icon_grid", SAFETY, exhausted=True)]
    single = [(MASK, [_part("icon_rows", MASK)])]
    continued = [(MASK, [_part("icon_rows", first), _part("icon_rows", second)])]
    assert render_pptx._look_back(single, exhausted, 54) is not None
    assert render_pptx._look_back(continued, exhausted, 54) is None
    # Слайд, який уже міняв аудит, і фіксована форма теж не обмінюються.
    assert render_pptx._look_back([(MASK, [_part("icon_rows", MASK, relaid=True)])], exhausted, 54) is None
    assert render_pptx._look_back([(MASK, [_part("cards", MASK)])], exhausted, 54) is None


def test_без_обміну_якщо_ламає_сусіда_n_мінус_2_чи_заповнення(monkeypatch: pytest.MonkeyPatch) -> None:
    exhausted = [_part("icon_grid", SAFETY, exhausted=True)]
    # Перший кандидат для N−1 (icon_grid) збігся б із N−2.
    before = [(SAFETY, [_part("icon_grid", SAFETY)]), (MASK, [_part("icon_rows", MASK)])]
    fills = {(MASK.title, "icon_grid"): 0.6, (MASK.title, "bullets"): 0.4, (SAFETY.title, "icon_rows"): 0.6}
    _fake_fill(monkeypatch, fills)
    assert render_pptx._look_back(before, exhausted, 54) is None
    # Без N−2 той самий icon_grid підходить — обмін є.
    assert render_pptx._look_back(before[1:], exhausted, 54) is not None
    # Жоден інший макет N−1 не заповнений до порога — обміну немає.
    fills[(MASK.title, "icon_grid")] = 0.4
    assert render_pptx._look_back(before[1:], exhausted, 54) is None


def test_обмін_обмежений_одним_кроком(monkeypatch: pytest.MonkeyPatch) -> None:
    """Три розріджені прості слайди поспіль: кожен міняється не більше разу, N−2 після обміну не чіпають."""
    plans = [SlidePlan(title, ["Щілини риють біля гармат [1]", "Бліндажі для відпочинку [2]",
                               "Погреби для боєприпасів [2]"]) for title in ("А", "Б", "В", "Г")]
    fills = {("А", "icon_rows"): 0.6, ("А", "icon_grid"): 0.6, ("А", "bullets"): 0.6,
             ("Б", "icon_rows"): 0.6, ("В", "icon_rows"): 0.6, ("Г", "icon_rows"): 0.6}
    _fake_fill(monkeypatch, fills)
    changes: list[str] = []
    relayout, look_back = render_pptx._relayout, render_pptx._look_back

    def spy_relayout(parts, previous, title_size):
        out = relayout(parts, previous, title_size)
        changes.extend(p.plan.title for p, q in zip(parts, out, strict=True) if p.kind != q.kind)
        return out

    def spy_look_back(out, parts, title_size):
        swap = look_back(out, parts, title_size)
        if swap is not None:
            changes.extend(p.plan.title for p in swap)
        return swap

    monkeypatch.setattr(render_pptx, "_relayout", spy_relayout)
    monkeypatch.setattr(render_pptx, "_look_back", spy_look_back)
    laid = render_pptx._lay_out(plans, 54)
    kinds = [parts[0].kind for _, parts in laid]
    assert changes == ["А", "Б", "Г"]                           # кожен — щонайбільше раз
    assert kinds == ["icon_grid", "icon_rows", "icon_grid", "icon_rows"]
    assert laid[2][1][0].exhausted                              # В: Б уже обмінювався → sparse_unavoidable
    assert all(a != b for a, b in pairwise(kinds))


def test_розкладка_детермінована() -> None:
    def build() -> tuple[int, list]:
        sections = render_pptx._plan(parse_markdown(DECKS["gemma_like"], fallback_title="запасна"))
        return render_pptx._titled_layout(sections)

    first, second = build(), build()
    assert first[0] == second[0]
    assert [p.kind for _, ps in first[1] for p in ps] == [p.kind for _, ps in second[1] for p in ps]
    assert "icon_rows" in [p.kind for _, ps in first[1] for p in ps]


def test_без_перерозкладки_немає_й_обміну(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(theme, "AUDIT_RELAYOUT", False)
    laid = render_pptx._lay_out([MASK, SAFETY], 54)
    parts = [part for _, section_parts in laid for part in section_parts]
    assert [p.kind for p in parts] == ["icon_rows", "icon_grid"]
    assert not any(p.relaid or p.exhausted for p in parts)


# ------------------------------------- AL-C-7: перерозкладка не губить ієрархію пунктів
_INTRO = SlidePlan("Перед стрільбою",
                   ["Ознайомити з:", f"{render_pptx.SUB}напрямком стрільби [1]", "Доповісти [2]"])
_RECORD = SlidePlan("Позиції", render_pptx._records(["Об'єкт", "Дія"], [["Окоп", "Обладнати [1]"]])[0])


@pytest.mark.parametrize("plan", [_INTRO, _RECORD], ids=["підпункт", "запис"])
def test_розріджені_тези_з_ієрархією_лишаються_тезами(plan: SlidePlan) -> None:
    """Тези з підпунктом і запис таблиці не стають рядками чи плитками зі значками: ті не
    передають ієрархії. Розріджений слайд лишається тезами й позначений `sparse_unavoidable`."""
    (_, [part]), = render_pptx._lay_out([plan], 54)
    assert part.kind in ("bullets", "bullets_r")
    assert render_pptx._dry_used(part, render_pptx._area(plan.title, 54)) < FILL.min_slide
    assert part.exhausted
    assert render_pptx.layout.family_alternatives(part.kind, plan) == []


@pytest.mark.parametrize("plan", [_INTRO, _RECORD], ids=["підпункт", "запис"])
def test_перерозкладка_не_бере_значків_навіть_заповнених(monkeypatch: pytest.MonkeyPatch,
                                                       plan: SlidePlan) -> None:
    """Навіть коли рядки й плитки зі значками заповнили б слайд, перерозкладка (R3-1) їх не бере
    для тез з ієрархією: слайд лишається тезами й вичерпаним (AL-C-7)."""
    _fake_fill(monkeypatch, {(plan.title, kind): 0.6 for kind in ("icon_rows", "icon_grid")})
    monkeypatch.setattr(render_pptx, "_single", lambda kind, plan, area: True)
    (_, [part]), = render_pptx._lay_out([plan], 54)
    assert part.kind in ("bullets", "bullets_r") and part.exhausted
    plain = replace(plan, items=MASK.items)                      # без ієрархії — значки є
    (_, [other]), = render_pptx._lay_out([plain], 54)
    assert other.kind in ("icon_rows", "icon_grid")


def test_обмін_не_ставить_тези_з_підпунктом_у_значки(monkeypatch: pytest.MonkeyPatch) -> None:
    """R3-7: попередній слайд із підпунктом не міняє тези на рядки чи плитки зі значками (AL-C-7)."""
    _fake_fill(monkeypatch, {(_INTRO.title, "icon_rows"): 0.6, (_INTRO.title, "icon_grid"): 0.6,
                             (SAFETY.title, "bullets"): 0.6, (MASK.title, "icon_rows"): 0.6,
                             (MASK.title, "icon_grid"): 0.6})
    monkeypatch.setattr(render_pptx, "_single", lambda kind, plan, area: True)
    exhausted = [_part("icon_rows", SAFETY, exhausted=True)]
    assert render_pptx._look_back([(_INTRO, [_part("bullets", _INTRO)])], exhausted, 54) is None
    plain = replace(_INTRO, title=MASK.title, items=MASK.items)      # те саме без підпункту — обмін є
    assert render_pptx._look_back([(plain, [_part("bullets", plain)])], exhausted, 54) is not None


# ------------------------------------------- AQ-3: охоронні умови обміну R3-7 — кожна окремо
def _families(monkeypatch: pytest.MonkeyPatch, families: dict[str, list[str]]) -> None:
    """Родини макетів із таблиці, кожен макет уміщується, кожен слайд заповнений до порога:
    обмін тоді стримують лише охоронні умови `_look_back`."""
    monkeypatch.setattr(render_pptx.layout, "family_alternatives", lambda kind, plan: families.get(kind, []))
    monkeypatch.setattr(render_pptx, "_single", lambda kind, plan, area: True)
    monkeypatch.setattr(render_pptx, "_dry_used", lambda part, area: FILL.min_slide)


def test_обмін_за_охоронних_умов_є(monkeypatch: pytest.MonkeyPatch) -> None:
    _families(monkeypatch, {"icon_grid": ["icon_rows"], "icon_rows": ["bullets"]})
    swap = render_pptx._look_back([(MASK, [_part("icon_rows", MASK)])], [_part("icon_grid", SAFETY)], 54)
    assert swap is not None and [p.kind for p in swap] == ["bullets", "icon_rows"]


def test_без_обміну_з_продовженням_попереднього(monkeypatch: pytest.MonkeyPatch) -> None:
    _families(monkeypatch, {"icon_grid": ["icon_rows"], "icon_rows": ["bullets"]})
    tail = replace(MASK, continuation=True)
    exhausted = [_part("icon_grid", SAFETY)]
    assert render_pptx._look_back([(MASK, [_part("icon_rows", tail)])], exhausted, 54) is None


@pytest.mark.parametrize("kind", ["sources", "quote", "cards", "takeaways"])
def test_без_обміну_з_винятком_чи_фіксованою_формою(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """Попередній слайд — виняток заповнення (`sources` — лише виняток, `quote` — і те, і те) чи
    фіксована форма: не міняється, навіть якби родина щось пропонувала."""
    _families(monkeypatch, {"icon_grid": [kind], kind: ["bullets"]})
    assert render_pptx._look_back([(MASK, [_part(kind, MASK)])], [_part("icon_grid", SAFETY)], 54) is None


def test_обмін_лише_на_два_перші_макети_родини(monkeypatch: pytest.MonkeyPatch) -> None:
    _families(monkeypatch, {"icon_grid": ["bullets", "steps_v", "icon_rows"], "icon_rows": ["bullets"]})
    prev = [(MASK, [_part("icon_rows", MASK)])]
    assert render_pptx._look_back(prev, [_part("icon_grid", SAFETY)], 54) is None
    _families(monkeypatch, {"icon_grid": ["bullets", "icon_rows"], "icon_rows": ["bullets"]})
    assert render_pptx._look_back(prev, [_part("icon_grid", SAFETY)], 54) is not None


def test_без_обміну_для_розділу_на_кількох_слайдах(monkeypatch: pytest.MonkeyPatch) -> None:
    _families(monkeypatch, {"icon_grid": ["icon_rows"], "icon_rows": ["bullets"]})
    prev = [(MASK, [_part("icon_rows", MASK)])]
    split = [_part("icon_grid", SAFETY), _part("icon_grid", replace(SAFETY, continuation=True))]
    assert render_pptx._look_back(prev, split, 54) is None
