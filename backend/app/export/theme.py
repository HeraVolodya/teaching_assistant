"""Дизайн-система презентації: палітра, шрифти, шкала кеглів і геометрія — в одному місці.

Колода будується за правилами, які Claude застосовує до своїх презентацій:
домінантна оливкова палітра з одним гострим акцентом, «сендвіч» (темні
титул і підсумок, світлі слайди змісту), наскрізний мотив — значки в
заповнених колах, — і жодних ліній під заголовками чи кольорових смуг.

Кеглі — лише зі шкал нижче. Текст, що не вміщується навіть на нижньому щаблі,
не дрібнішає далі, а переходить на наступний слайд (`fit.py`, `render_pptx.py`).

Модуль не імпортує python-pptx: він потрібен і чистим модулям вимірювання та
вибору макета. Шаблон .potx Інституту, якщо з'явиться, замінить саме цей файл.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

__all__ = [
    "CHARTS_ENABLED",
    "THEME",
    "Fonts",
    "Geometry",
    "Palette",
    "Theme",
    "TypeScale",
    "allowed_sizes",
    "level_size",
    "marker_size",
]

# Нативна діаграма поруч із числовою таблицею (крок 7). Вимикач — на випадок,
# якщо якась версія PowerPoint відкриє її з «відновленням».
CHARTS_ENABLED = True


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
    surface: str = "F3F5F0"          # картки, панелі, кнопки, смуги таблиці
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
    """Шкали кеглів (pt), від більшого до меншого. Останній щабель — підлога."""

    cover: tuple[int, ...] = (44, 40, 36, 32)
    title: tuple[int, ...] = (36, 32, 28)            # один кегль на всю колоду
    body: tuple[int, ...] = (18, 16, 14)
    card_head: tuple[int, ...] = (20, 18, 16)
    card_body: tuple[int, ...] = (16, 14)
    stat: tuple[int, ...] = (60, 54, 48, 40)
    table: tuple[int, ...] = (16, 14, 12)            # один кегль на всю таблицю
    quiz_q: tuple[int, ...] = (20, 18, 16)
    quiz_a: tuple[int, ...] = (16, 14)
    caption: tuple[int, ...] = (12, 11, 10)
    # Фіксовані кеглі.
    footer: int = 10                                 # джерела внизу й номер «n / усього»
    nav: int = 12                                    # кнопка «☰ Зміст»
    kicker: int = 14                                 # «НАВЧАЛЬНА ПРЕЗЕНТАЦІЯ»
    subtitle: int = 18                               # підзаголовок титулу й підсумку
    hint: int = 11                                   # підказка на слайді змісту
    provenance: int = 12                             # примітка про походження на підсумку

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
    margin: float = 0.6
    gap: float = 0.3

    # Заголовок: 2 рядки по 36 pt = 2 × 36 × 1.22 / 72 = 1.22 дюйма + поля 0.05 + 0.05.
    title_top: float = 0.4
    title_h: float = 1.35
    title_lines: int = 2
    content_top: float = 1.95
    content_bottom: float = 6.75
    optical_share: float = 0.35              # частка вільного місця над блоком: оптичний центр поля
    footer_top: float = 6.88
    footer_h: float = 0.4
    number_w: float = 1.0                    # номер «n / усього» праворуч унизу

    nav_w: float = 1.45                      # «☰ Зміст» праворуч угорі
    nav_h: float = 0.42
    nav_top: float = 0.45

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
    circle: float = 0.9                      # коло значка
    circle_small: float = 0.7                # коло в рядках, картках, плитках, кроках
    glyph_ratio: float = 0.55                # гліф займає 55 % кола

    # Титул і підсумок (темні).
    cover_left: float = 0.9
    cover_circle: float = 2.4
    cover_lines: int = 3
    cover_lines_floor: int = 4               # на нижньому кеглі обкладинка має місце на 4 рядки
    kicker_h: float = 0.4
    block_gap: float = 0.2                   # між рядками тексту обкладинки
    provenance_h: float = 0.7

    # Зміст.
    button_gap: float = 0.14
    button_h: float = 0.68
    button_pad: float = 0.2
    contents_icon: float = 0.36
    contents_rows: int = 6                   # більше — друга колонка

    # Тези (bullets): текст ≈ 62 % ширини, поруч — панель зі значком.
    body_share: float = 0.62
    panel_circle: float = 1.6

    # Рядки, сітка, картки, кроки, плитки, колонки, цитата, вікторина.
    row_gap: float = 0.35
    card_pad: float = 0.25
    inner_gap: float = 0.15
    step_circle_v: float = 0.6
    step_icon: float = 0.45
    chevron_w: float = 0.3
    chevron_h: float = 0.45
    stat_icon: float = 0.45
    quote_icon: float = 0.9
    quiz_icon: float = 0.5
    quiz_gap: float = 0.25
    answer_indent: float = 0.7
    chart_share: float = 0.45                # діаграма поруч із таблицею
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
    def content_h(self) -> float:
        return self.content_bottom - self.content_top

    @property
    def title_w(self) -> float:
        # Праворуч лишається місце для кнопки «☰ Зміст».
        return self.slide_w - 2 * self.margin - self.nav_w - self.gap


@dataclass(frozen=True, slots=True)
class Theme:
    palette: Palette = field(default_factory=Palette)
    fonts: Fonts = field(default_factory=Fonts)
    type: TypeScale = field(default_factory=TypeScale)
    geometry: Geometry = field(default_factory=Geometry)


THEME = Theme()


def marker_size(size: int) -> int:
    """Маркер [n] — дрібніше за текст, але не дрібніше за 10 pt."""
    return max(10, round(0.7 * size))


def level_size(size: int, level: int | None, theme: Theme = THEME) -> int:
    """Кегль підпункту — на щабель нижче за пункт у шкалі тексту, не менше 14."""
    if not level:
        return size
    lower = [s for s in theme.type.body if s < size]
    return max(min(size, 14), lower[0] if lower else size)


def allowed_sizes(theme: Theme = THEME) -> frozenset[int]:
    """Усі кеглі, які може записати рендерер: шкали, фіксовані й кеглі маркерів."""
    sizes = {s for scale in theme.type.scales() for s in scale} | set(theme.type.fixed())
    return frozenset(sizes | {marker_size(s) for s in sizes})
