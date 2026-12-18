"""Значки слайдів: каталог Tabler, вибір за лемами, тонування, самоперевірка постачання.

Золотий набір нижче — реальні тези з тем застосунку (прив'язка, основи бойової
роботи, зв'язок і управління, інженерне обладнання). Значок має бути одним із
доречних; поріг 80 % — не «ідеальна відповідність», а гарантія, що значки
не випадкові. Частку запасних значків видно з `-s`.
"""

from __future__ import annotations

import io
import json
import sys
import time
from importlib import resources

import pytest

from app.export import icons

ASSETS = resources.files("app.export").joinpath("assets", "icons")

GOLD: list[tuple[str, str, set[str]]] = [
    ("Що включає прив'язка",
     "Визначення прямокутних координат (X, Y) і висоти точки стояння основної гармати [1].",
     {"current-location"}),
    ("Що включає прив'язка",
     "Визначення кутомірів з точки стояння основної гармати на точки наводки [1].", {"angle", "crosshair"}),
    ("Що включає прив'язка", "Визначення дирекційних кутів орієнтирних напрямків [2].", {"compass", "angle"}),
    ("Порядок дій старшого офіцера батареї",
     "Ставить завдання оператору-топогеодезисту й визначає основний напрямок стрільби [1].",
     {"compass", "list-check", "headset", "current-location"}),
    ("Порядок дій старшого офіцера батареї",
     "Контролює рух командирської машини за навігаційною апаратурою [1].",
     {"gps", "truck", "clipboard-check", "route"}),
    # Не нашивка звання: пункт про координати позиції (MQ-D2).
    ("Порядок дій старшого офіцера батареї",
     "Визначає координати вогневої позиції або ставить завдання командиру взводу [2].",
     {"current-location", "map-pin"}),
    # Не ламана лінія: черговість робіт і обов'язки — перелік (MQ-D2).
    ("Порядок дій під час обладнання позиції",
     "Командир визначає черговість робіт і розподіляє обов'язки [1].", {"list-check", "clipboard-list"}),
    ("Основні поняття", "Бойова робота — дії на вогневій позиції [1]", {"swords", "flame", "map-pin"}),
    ("Основні поняття", "Вогнева позиція — ділянка місцевості [2]", {"map-pin", "mountain", "flame"}),
    ("Основні поняття", "Найменший приціл — перелітання гребеня [1]", {"crosshair", "mountain"}),
    ("Обов'язки СОБ", "Приймає команди [1]", {"speakerphone", "message"}),
    ("Обов'язки СОБ", "Визначає координати [2]", {"current-location"}),
    ("Зв'язок і управління", "Радіозв'язок забезпечує управління підрозділами в русі [1].",
     {"antenna", "radio", "hierarchy"}),
    ("Зв'язок і управління", "Провідний зв'язок використовують на стаціонарних пунктах управління [1].",
     {"phone", "antenna"}),
    ("Зв'язок і управління", "Командир батареї організовує зв'язок з вогневими взводами [2].",
     {"antenna", "military-rank", "users-group"}),
    ("Зв'язок і управління", "Радіостанції працюють на запасних частотах у разі придушення [2].",
     {"radio", "antenna"}),
    ("Зв'язок і управління", "Документи зв'язку зберігають з дотриманням таємності [1].",
     {"lock", "file-text"}),
    ("Зв'язок і управління", "Сигнали оповіщення доводять до всіх номерів обслуги [2].",
     {"broadcast", "bell", "users-group"}),
    ("Зв'язок і управління", "Супутникові термінали забезпечують зв'язок на великих відстанях [1].",
     {"satellite", "antenna", "gps"}),
    ("Укриття для особового складу", "Щілини відривають поблизу гармат для швидкого укриття обслуги [1].",
     {"shield", "shovel"}),
    ("Маскування вогневої позиції", "Маскувальні сітки натягують над гарматами й технікою [2].", {"eye-off"}),
    ("Маскування вогневої позиції", "Демаскувальні ознаки перевіряють спостереженням з боку противника [1].",
     {"eye", "binoculars", "checklist"}),
    ("Заходи безпеки під час робіт", "Роботи ведуть лише справним шанцевим інструментом [1].",
     {"shovel", "tool", "tools"}),
    ("Заходи безпеки під час робіт", "Під час робіт виставляють спостерігачів за повітрям [2].",
     {"binoculars", "plane"}),
    ("Порядок дій під час обладнання позиції", "Обслуги спочатку обладнують окопи для гармат [1].",
     {"shovel"}),
    ("Порядок дій під час обладнання позиції", "Наприкінці маскують позицію місцевими матеріалами [2].",
     {"eye-off"}),
    ("Медичне забезпечення", "Пораненим надають першу допомогу на місці [1].",
     {"first-aid-kit", "medical-cross"}),
    ("Медичне забезпечення", "Евакуацію поранених організовують у найближчий медпункт [2].",
     {"ambulance", "medical-cross", "first-aid-kit"}),
    ("Метеорологічні умови", "Вітер і температура повітря впливають на дальність польоту снаряда [1].",
     {"wind", "temperature", "ruler-measure", "bomb"}),
    ("Розвідка цілей", "Безпілотники виявляють цілі та передають їх координати [1].",
     {"drone", "target-arrow"}),
    ("Розвідка цілей", "Радіолокаційні станції визначають координати стріляючих батарей противника [2].",
     {"radar", "current-location"}),
    ("Нічні дії", "Уночі позицію займають без світла фар [1].", {"moon", "map-pin"}),
    ("Підготовка даних", "Обчислювач розраховує поправки на відхилення умов стрільби [1].", {"math"}),
]


def _catalog_json() -> dict:
    return json.loads(ASSETS.joinpath("icons.json").read_text(encoding="utf-8"))


def test_кожне_ключове_слово_нормальна_форма_лематизатора() -> None:
    """Слово, якого лематизатор ніколи не видає першою формою, не збіжеться з жодним текстом."""
    pytest.importorskip("pymorphy3")
    from app.ingestion.lemmatize import analyze_text
    from app.ingestion.normalize_uk import normalize_uk

    wrong = [(icon.name, k, analyze_text(k).lemmas) for icon in icons.catalog() for k in sorted(icon.keywords)
             if analyze_text(k).lemmas[:1] != [normalize_uk(k)]]
    assert not wrong


def test_каталог_цілісний_і_кожна_маска_на_місці() -> None:
    data = _catalog_json()
    names = [item["name"] for item in data["icons"]]
    assert len(names) == len(set(names)) and len(names) >= 90
    assert all(item["label"] and item["keywords"] for item in data["icons"])
    for name in {*names, *data["fallback"], *data["roles"].values()}:
        assert ASSETS.joinpath(f"{name}.png").is_file(), name
    assert set(data["roles"]) == {"sources", "quiz", "contents", "quote"}
    assert icons.role_icon("quiz").name == "help-circle"


def test_значки_пунктів_на_слайді_не_повторюються() -> None:
    texts = ["Приймає команди [1]", "Передає команди без змін [1]", "Повторює команди [2]",
             "Записує команди в журнал [1]"]
    chosen = icons.pick(texts, title="Обов'язки СОБ")
    assert len({icon.name for icon in chosen}) == len(texts)


def test_штраф_колоди_змінює_вибір_за_нічиєї() -> None:
    # «стрільба» і «напрямок» дають по одному збігу двом значкам — нічия.
    text = "Основний напрямок стрільби [1]"
    first = icons.pick([text])[0]
    again = icons.pick([text], used={first.name: 1})[0]
    assert again.name != first.name


def test_без_збігів_запасний_значок_по_колу() -> None:
    nothing = "Абвгд еєжз"
    first = icons.pick([nothing])[0]
    assert first.name in {i.name for i in icons._load().fallback}
    second = icons.pick([nothing], used={first.name: 1})[0]
    assert second.name != first.name
    assert icons.match(nothing) is None


def test_заголовок_розв_язує_нічию_пункту() -> None:
    # Пункт сам по собі нейтральний; значок дає заголовок.
    assert icons.pick(["Перша теза [1]"], title="Маскування вогневої позиції")[0].name == "eye-off"


def test_золотий_набір_значків(capsys) -> None:
    pytest.importorskip("pymorphy3")
    fallback_names = {icon.name for icon in icons._load().fallback}
    hits, misses, fallbacks = 0, [], 0
    for title, text, acceptable in GOLD:
        chosen = icons.pick([text], title=title)[0].name
        if chosen in acceptable:
            hits += 1
        else:
            misses.append((text, chosen))
        fallbacks += chosen in fallback_names
    report = f"\nзначки: влучних {hits}/{len(GOLD)}, запасних {fallbacks}; промахи: {misses}"
    with capsys.disabled():
        # Консоль Windows із перенаправленим виводом — cp1252: кирилиця йде екрануванням.
        encoding = sys.stdout.encoding or "utf-8"
        print(report.encode(encoding, "backslashreplace").decode(encoding))
    assert len(GOLD) >= 24
    assert hits / len(GOLD) >= 0.8, misses


def test_тонування_дає_rgba_256_у_потрібному_кольорі() -> None:
    from PIL import Image

    image = Image.open(io.BytesIO(icons.png("target-arrow", (63, 90, 54))))
    assert image.mode == "RGBA" and image.size == (256, 256)
    raw = image.tobytes()
    opaque = [tuple(raw[i:i + 4]) for i in range(0, len(raw), 4) if raw[i + 3] == 255]
    assert opaque and all(px[:3] == (63, 90, 54) for px in opaque)
    assert image.getpixel((0, 0))[3] == 0                     # кут прозорий


def test_самоперевірка_постачання() -> None:
    assert icons.self_check() > 50


def test_двісті_пунктів_швидко_коли_словник_завантажено() -> None:
    pytest.importorskip("pymorphy3")
    icons.pick([GOLD[0][1]], title=GOLD[0][0])            # словник у пам'яті
    texts = [f"{text} {n}" for n in range(7) for _, text, _ in GOLD][:200]

    def run() -> float:
        start = time.perf_counter()
        for index in range(0, len(texts), 4):
            icons.pick(texts[index:index + 4], title="Зв'язок і управління")
        return time.perf_counter() - start

    # Найкращий із трьох прогонів: разовий стрибок навантаження CI не валить тест.
    assert min(run() for _ in range(3)) < 0.1
