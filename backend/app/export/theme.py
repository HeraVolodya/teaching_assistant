"""Дизайн-система презентації: палітра, шрифти, шкала кеглів і геометрія — в одному місці.

Колода будується за правилами, які Claude застосовує до своїх презентацій:
домінантна оливкова палітра з одним гострим акцентом, «сендвіч» (темні
титул і підсумок, світлі слайди змісту), наскрізний мотив — значки в
заповнених колах, — і жодних ліній під заголовками чи кольорових смуг.

Кеглі — лише зі шкал нижче, і це шкала SKILL у pt13 (кегль на полотні 13,333 × 7,5:
SKILL 36–44 → 48–58,7, 14–16 → 18,7–21,3). Текст, що не вміщується навіть на
нижньому щаблі, не дрібнішає далі, а переходить на наступний слайд (`fit.py`,
`render_pptx.py`). Порожнє місце заповнюють більші елементи, а не довільні
проміжки: проміжки між блоками — лише `gap_s` і `gap_l`, усередині блоку — `inner_gap`.

Модуль не імпортує python-pptx: він потрібен і чистим модулям вимірювання та
вибору макета. Шаблон .potx Інституту, якщо з'явиться, замінить саме цей файл.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

__all__ = [
    "AUDIT_RELAYOUT",
    "CHARTS_ENABLED",
    "DENSE_SHARE",
    "FIGURES_ENABLED",
    "FIGURES_PER_DECK",
    "FIGURE_BACKOFF_S",
    "FIGURE_BITMAPS_PER_DECK",
    "FIGURE_LIMITS",
    "FIGURE_PAGES_PER_REF",
    "FIGURE_TIMEOUT_S",
    "THEME",
    "Box",
    "Fill",
    "Fonts",
    "Geometry",
    "Palette",
    "Theme",
    "TypeScale",
    "allowed_sizes",
    "level_size",
    "marker_size",
]

# Вимикачі — це правки коду й перезбирання інсталятора, а не налаштування в застосунку.
# Нативна діаграма поруч із числовою таблицею. Вимикач — на випадок,
# якщо якась версія PowerPoint відкриє її з «відновленням».
CHARTS_ENABLED = True
# Перевірка розміщення після розкладки (`audit.py`) і заміна макета розрідженого слайда.
AUDIT_RELAYOUT = True
# Рисунки зі сторінок процитованих PDF (`figures.py`): не більше стількох на колоду,
# не більше стількох растрів на колоду, тайм-аут дочірнього процесу й сторінок на посилання.
FIGURES_ENABLED = True
FIGURES_PER_DECK = 3
FIGURE_BITMAPS_PER_DECK = 8
FIGURE_TIMEOUT_S = 8.0
FIGURE_BACKOFF_S = 600.0       # процес упав, не дійшовши до документа (імпорт, DLL): пауза до повтору
FIGURE_PAGES_PER_REF = 3
# Щільний крок (`TypeScale.body_dense`): не більше цієї частки символів тексту колоди. Понад
# половину тексту лишається на нижньому щаблі й вище, тож медіана тексту — не нижче нього (G2).
DENSE_SHARE = 0.40
# Фільтри рисунка: їх отримує дочірній процес у `limits` завдання, інших порогів у нього немає.
FIGURE_LIMITS: dict[str, float] = {
    "min_area_share": 0.04,          # частка площі сторінки: не дрібниця
    "max_area_share": 0.80,          # і не підкладка на всю сторінку
    "min_short_px": 200,             # коротша сторона, пікселів
    "max_aspect": 3.0,               # не смуга: від 1:3 до 3:1
    "min_stddev": 12.0,              # не однотонна пляма (сірий)
    "max_long_px": 1600,             # довша сторона після зменшення
    "jpeg_quality": 85,
    "max_megapixels": 25.0,          # більше — не розгортаємо
    "scan_share": 0.80,              # зображення вкривають понад 80 % сторінки — це скан
    "logo_pages": 3,                 # той самий малюнок на стількох сторінках — логотип
    "png_colors": 64,                # менше кольорів — PNG, інакше JPEG
}


@dataclass(frozen=True, slots=True)
class Palette:
    """Кольори RRGGBB. Акцент — лише на темних слайдах: бурштин на білому має
    контраст ≈ 2.6:1, а великі числа й значки на світлому тлі — `primary` (≈ 7:1)."""

    night: str = "1B2620"            # тло титулу й підсумку
    primary: str = "3F5A36"          # оливковий: кола значків, великі числа, шапка таблиці
    secondary: str = "A9B98F"        # шавлієвий: лише декоративні заливки на світлому тлі
    accent: str = "D98E2B"           # бурштиновий: лише на темних слайдах
    ink: str = "1F2933"              # основний текст
    muted: str = "5F6B76"            # підписи, маркери [n], колонтитул
    surface: str = "F3F5F0"          # картки, кнопки, смуги таблиці — не «чорнило» (`_content_box`, G0-1)
    paper: str = "FFFFFF"            # тло слайдів змісту
    on_dark: str = "FFFFFF"          # текст і гліфи на темному чи оливковому
    on_dark_muted: str = "C9D1C3"    # другорядний текст на темному

    @staticmethod
    def rgb(hex_color: str) -> tuple[int, int, int]:
        value = int(hex_color, 16)
        return value >> 16 & 0xFF, value >> 8 & 0xFF, value & 0xFF


@dataclass(frozen=True, slots=True)
class Fonts:
    # Лише назва: шрифт не постачається. Ширини його гліфів передбачає таблиця
    # Carlito (метрично сумісний з Calibri), див. assets/fonts/README.txt.
    heading: str = "Calibri"
    body: str = "Calibri"


@dataclass(frozen=True, slots=True)
class TypeScale:
    """Шкали кеглів (pt на полотні 13,333 × 7,5), від більшого до меншого. Останній щабель — підлога.

    Це таблиця SKILL, перерахована на наше полотно (× 4/3): заголовок 48–58,7,
    текст 18,7–21,3. Навіть у найгіршому разі заголовок / текст = 48 / 21 ≥ 2,25.
    """

    cover: tuple[int, ...] = (60, 54, 48)
    title: tuple[int, ...] = (54, 50, 48)            # один кегль на всю колоду
    body: tuple[int, ...] = (21, 20, 19)
    card_head: tuple[int, ...] = (30, 28)            # заголовок розділу SKILL
    card_body: tuple[int, ...] = (20, 19)
    stat: tuple[int, ...] = (96, 88, 80)
    table: tuple[int, ...] = (20, 19)                # один кегль на всю таблицю
    quiz_q: tuple[int, ...] = (21, 20, 19)           # шкала тексту, жирним (G0-2)
    quiz_a: tuple[int, ...] = (20, 19)
    caption: tuple[int, ...] = (16, 14)
    takeaway: tuple[int, ...] = (28, 27)             # «Головне»: заголовок розділу SKILL (G0-2)
    contents: tuple[int, ...] = (21, 20, 19)         # кнопки змісту: підлога = підлога тексту
    # Фіксовані кеглі.
    # Щільний крок тексту: лише частини розділу на кількох слайдах і лише тоді, коли він
    # заощаджує слайд, у межах `DENSE_SHARE` символів колоди (R3-10; відхилення від SKILL на 0,5 pt).
    body_dense: int = 18
    footer: int = 14                                 # джерела внизу й номер «n / усього»
    nav: int = 14                                    # кнопка «☰ Зміст»
    kicker: int = 18                                 # «НАВЧАЛЬНА ПРЕЗЕНТАЦІЯ»
    subtitle: int = 24                               # підзаголовок титулу й підсумку
    hint: int = 16                                   # підказка на слайді змісту
    provenance: int = 16                             # примітка про походження на підсумку

    def scales(self) -> tuple[tuple[int, ...], ...]:
        return tuple(getattr(self, f.name) for f in fields(self) if isinstance(getattr(self, f.name), tuple))

    def fixed(self) -> tuple[int, ...]:
        return tuple(getattr(self, f.name) for f in fields(self) if isinstance(getattr(self, f.name), int))


@dataclass(frozen=True, slots=True)
class Geometry:
    """Розміри в дюймах (якщо не сказано інше). Абзацна модель тут — та сама,
    що й у вимірюванні (`fit.py`), тож прогноз збігається з тим, що малює PowerPoint."""

    slide_w: float = 13.333
    slide_h: float = 7.5
    template_w: float = 10.0                 # макети шаблону python-pptx намальовано під 4:3
    margin: float = 0.67                     # SKILL 0.5 на полотні 10 дюймів
    # Проміжки між блоками — лише два (SKILL 0.3 / 0.5 на полотні 10 дюймів); усередині блоку — inner_gap.
    gap_s: float = 0.4
    gap_l: float = 0.67

    # Заголовок: висота рамки — за його рядками, верх — завжди тут; поле змісту — під ним.
    title_top: float = 0.4
    title_lines: int = 2                     # кегль колоди — найбільший, за якого заголовки в 2 рядки
    content_bottom: float = 6.75
    optical_share: float = 0.35              # частка вільного місця над блоком: оптичний центр поля
    footer_top: float = 6.88
    footer_h: float = 0.4
    number_w: float = 1.0                    # номер «n / усього» праворуч унизу

    nav_w: float = 1.2                       # «☰ Зміст» у рядку колонтитула, перед номером

    # Абзацна модель: інтервал 100 % (рядок = 1.22 кегля), spcBef 0, spcAft, відступи рівнів.
    line_factor: float = 1.22
    width_factor: float = 0.96               # запас на кернінг і округлення PowerPoint
    inset_x: float = 0.1
    inset_y: float = 0.05
    space_after_body: int = 6                # pt
    space_after_card: int = 4                # pt — картки, вікторина, плитки
    mar_l: tuple[float, ...] = (0.32, 0.72)  # рівні 0 і 1; лише для абзаців із маркером
    indent: tuple[float, ...] = (-0.32, -0.3)

    corner: float = 0.12                     # радіус заокруглення карток і кнопок
    circle: float = 1.2                      # коло значка
    circle_ladder: tuple[float, ...] = (1.3, 1.1, 0.9)   # рядки, плитки, картки, кроки: від більшого
    stretch_cap: float = 1.6                 # картку чи плитку розтягуємо не більше ніж у стільки разів
    glyph_ratio: float = 0.55                # гліф займає 55 % кола

    # Титул і підсумок (темні).
    cover_left: float = 0.9
    cover_circle: float = 2.4
    cover_lines: int = 3
    cover_lines_floor: int = 4               # на нижньому кеглі обкладинка має місце на 4 рядки
    kicker_h: float = 0.45
    block_gap: float = 0.2                   # між рядками тексту обкладинки
    provenance_h: float = 0.7

    # Зміст: кнопки через inner_gap, у кнопці 1–2 рядки.
    button_h: float = 0.8
    button_pad: float = 0.2
    contents_icon: float = 0.45
    contents_rows: int = 6                   # більше — друга колонка

    # Тези (bullets): текст і велике коло зі значком праворуч, без панелі.
    panel_circle: float = 2.2

    # Рядки, сітка, картки, кроки, плитки, колонки, цитата, вікторина.
    card_pad: float = 0.25
    inner_gap: float = 0.15
    step_circle_v: float = 0.85
    step_icon: float = 0.6
    chevron_w: float = 0.3
    chevron_h: float = 0.45
    stat_icon: float = 0.7
    quote_icon: float = 1.2
    # Коло вікторини — перший щабель драбини: коло, менше за 15 % вікна змісту, метрика
    # вважає дрібним значком (G4), а слайд вікторини мав би лише такі.
    quiz_icon: float = 0.9
    chart_share: float = 0.45                # діаграма поруч із таблицею
    table_row_min: float = 0.5               # висота рядка таблиці: частка поля, у цих межах
    table_row_max: float = 0.9
    figure_share: float = 0.45               # рисунок поруч із текстом
    callout_share: float = 0.4               # колонка великого числа поруч із тезами
    chart_bar_h: float = 0.55                # висота діаграми на один стовпчик, не менше
    chart_gap_width: int = 60                # проміжок між стовпчиками, % їхньої товщини

    cell_inset_x: float = 0.1                # поля комірки таблиці (типові в PowerPoint)
    cell_inset_y: float = 0.05
    column_cap: int = 80                     # вага найдовшого стовпця, символів
    column_floor: int = 4

    @property
    def content_w(self) -> float:
        return self.slide_w - 2 * self.margin

    @property
    def title_w(self) -> float:
        # «☰ Зміст» — у рядку колонтитула, тож заголовок займає всю ширину (A-17).
        return self.slide_w - 2 * self.margin

    def line_in(self, size: float) -> float:
        return self.line_factor * size / 72

    def title_h(self, lines: int, size: float) -> float:
        """Рамка заголовка: його рядки й поля."""
        return lines * self.line_in(size) + 2 * self.inset_y

    def content_top(self, lines: int, size: float) -> float:
        """Верх поля змісту слайда: під заголовком у `lines` рядків, через `gap_s` (AL-P-10)."""
        return self.title_top + self.title_h(lines, size) + self.gap_s


@dataclass(frozen=True, slots=True)
class Box:
    """Прямокутник у дюймах: поле, рамка, коробка змісту."""

    left: float
    top: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.left + self.width

    @property
    def bottom(self) -> float:
        return self.top + self.height


@dataclass(frozen=True, slots=True)
class Fill:
    """Заповнення слайда (заморожено на воротах G0, 2026-12-11).

    `used` — частка «вікна» змісту, яку займає коробка змісту; вікно — як у піксельній
    метриці: від низу заголовка до `window_bottom` висоти слайда, по ширині без `window_x`
    з кожного боку. Ріст елементів зупиняється біля `target_median`; слайд нижче
    `min_slide` — розріджений, і аудит пробує інший макет тієї самої родини.
    """

    min_slide: float = 0.50
    target_median: float = 0.63
    calib_tol: float = 0.10
    exempt: tuple[str, ...] = ("contents", "sources", "quote")
    window_x: float = 0.045
    window_bottom: float = 0.90
    # Смуга медіани заповнення колоди без еталона (G0-3): не порожніше й не тісніше за колоди Claude.
    # Спроба компактності не віддаляє від неї медіану розділу (R3-11, ARB-7).
    band: tuple[float, float] = (0.533, 0.733)


@dataclass(frozen=True, slots=True)
class Theme:
    palette: Palette = field(default_factory=Palette)
    fonts: Fonts = field(default_factory=Fonts)
    type: TypeScale = field(default_factory=TypeScale)
    geometry: Geometry = field(default_factory=Geometry)
    fill: Fill = field(default_factory=Fill)


THEME = Theme()


def marker_size(size: int) -> int:
    """Маркер [n] — дрібніше за текст, але не дрібніше за 10 pt."""
    return max(10, round(0.7 * size))


def level_size(size: int, level: int | None, theme: Theme = THEME) -> int:
    """Кегль підпункту — на щабель нижче за пункт у шкалі тексту, не менше підлоги тексту."""
    if not level:
        return size
    floor = theme.type.body[-1]
    lower = [s for s in theme.type.body if s < size]
    return max(min(size, floor), lower[0] if lower else size)


def allowed_sizes(theme: Theme = THEME) -> frozenset[int]:
    """Усі кеглі, які може записати рендерер: шкали, фіксовані й кеглі маркерів."""
    sizes = {s for scale in theme.type.scales() for s in scale} | set(theme.type.fixed())
    return frozenset(sizes | {marker_size(s) for s in sizes})
