"""Значки слайдів: відкритий набір Tabler (MIT) і вибір значка за змістом.

Значки лежать у пакеті як альфа-маски 256×256 (`assets/icons`, зібрані
`scripts/build_export_assets.py`), а колір їм дає Pillow під час збирання
колоди — одна маска служить і на темному колі, і на білому слайді.

ВИБІР ЗА ЛЕМАМИ, А НЕ ЕМБЕДЕРОМ. Каталог `icons.json` дає кожному значку
нормальні форми українських слів («ціль», «уразити», «ураження»). Текст
слайда лематизується тим самим pymorphy, що й база знань, і значок отримує
бали за збіги:
  * значок пункту (`pick`): 2 × збіги в пункті + 1 × збіги в заголовку —
    заголовок лише розв'язує нічию;
  * значок слайда (`match`): 2 × збіги в заголовку + 1 × збіги в тексті.
Якщо збігів немає ні в кого — другий ярус: збіг перших п'яти літер. Значок,
уже вжитий у колоді, отримує штраф 0.5 за кожне вживання, тож однакові слайди
не мають однакових значків. Нічия — за порядком каталогу (конкретніші вище).
Нічого не знайшлося — нейтральний запасний значок, по колу.

Ембедер для цього не годиться: шлях експорту його не бачить, а в stub-режимі
він дає псевдовипадкові вектори — значок мінявся б від запуску до запуску.
"""

from __future__ import annotations

import io
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from types import MappingProxyType
from typing import TYPE_CHECKING

from app.export.outline import plain, strip_markers

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable

__all__ = ["Icon", "catalog", "fallback", "match", "pick", "png", "role_icon", "self_check"]

_PENALTY = 0.5
_PREFIX = 5
_NO_USE: Mapping[str, int] = MappingProxyType({})
# «Під час» — прийменник «упродовж», а не «час»: інакше кожен «під час робіт» отримував би годинник.
_DURING = re.compile(r"\bпід\s+час\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Icon:
    name: str
    label: str
    keywords: frozenset[str]


@dataclass(frozen=True, slots=True)
class _Catalog:
    icons: tuple[Icon, ...]
    fallback: tuple[Icon, ...]
    roles: Mapping[str, Icon]
    by_name: Mapping[str, Icon]
    prefixes: tuple[tuple[Icon, frozenset[str]], ...]


def _assets() -> Traversable:
    return resources.files("app.export").joinpath("assets", "icons")


@lru_cache(maxsize=1)
def _load() -> _Catalog:
    data = json.loads(_assets().joinpath("icons.json").read_text(encoding="utf-8"))
    icons = tuple(
        Icon(name=item["name"], label=item["label"], keywords=frozenset(item["keywords"]))
        for item in data["icons"]
    )
    by_name = {icon.name: icon for icon in icons}

    def named(name: str, label: str) -> Icon:
        return by_name.get(name) or Icon(name=name, label=label, keywords=frozenset())

    labels = {"sources": "джерела", "quiz": "питання", "contents": "зміст", "quote": "цитата"}
    roles = {role: named(name, labels.get(role, role)) for role, name in data["roles"].items()}
    fallback = tuple(named(name, "тема") for name in data["fallback"])
    for icon in (*roles.values(), *fallback):
        by_name.setdefault(icon.name, icon)
    prefixes = tuple(
        (icon, frozenset(k[:_PREFIX] for k in icon.keywords if len(k) >= _PREFIX)) for icon in icons
    )
    return _Catalog(icons=icons, fallback=fallback, roles=MappingProxyType(roles),
                    by_name=MappingProxyType(by_name), prefixes=prefixes)


def catalog() -> tuple[Icon, ...]:
    """Значки з ключовими словами, у порядку пріоритету."""
    return _load().icons


def role_icon(role: str) -> Icon:
    """Значок службового слайда: sources, quiz, contents, quote."""
    return _load().roles[role]


@lru_cache(maxsize=4096)
def _lemmas(text: str) -> frozenset[str]:
    clean = _DURING.sub(" ", plain(strip_markers(text or "")).lstrip("> ")).strip()
    if not clean:
        return frozenset()
    # Лінивий імпорт: словник pymorphy вантажиться лише коли збирається колода.
    from app.ingestion.lemmatize import analyze_text

    return frozenset(analyze_text(clean).lemmas)


def _scores(weighted: Sequence[tuple[frozenset[str], int]]) -> dict[str, float]:
    """Бали значків: зважені збіги лем; якщо нуль у всіх — збіги перших п'яти літер."""
    found: dict[str, float] = {}
    for icon in _load().icons:
        score = sum(weight * len(icon.keywords & lemmas) for lemmas, weight in weighted)
        if score:
            found[icon.name] = score
    if found:
        return found
    prefixed = [({lemma[:_PREFIX] for lemma in lemmas if len(lemma) >= _PREFIX}, weight)
                for lemmas, weight in weighted]
    for icon, keys in _load().prefixes:
        score = sum(weight * len(keys & set(prefixes)) for prefixes, weight in prefixed)
        if score:
            found[icon.name] = score
    return found


def _best(scores: Mapping[str, float], used: Mapping[str, int], exclude: Iterable[str]) -> Icon | None:
    banned = set(exclude)
    best: Icon | None = None
    best_value = float("-inf")
    for icon in _load().icons:                      # порядок каталогу розв'язує нічию
        raw = scores.get(icon.name, 0)
        if raw < 1 or icon.name in banned:
            continue
        value = raw - _PENALTY * used.get(icon.name, 0)
        if value > best_value:
            best, best_value = icon, value
    return best


def fallback(used: Mapping[str, int] = _NO_USE, exclude: Iterable[str] = ()) -> Icon:
    """Нейтральний запасний значок: найменш ужитий у колоді, далі — за порядком списку."""
    banned = set(exclude)
    options = [icon for icon in _load().fallback if icon.name not in banned] or list(_load().fallback)
    return min(options, key=lambda icon: used.get(icon.name, 0))


def match(text: str, *, title: str = "", used: Mapping[str, int] = _NO_USE) -> Icon | None:
    """Значок слайда чи розділу: заголовок важить удвічі більше за текст."""
    return _best(_scores([(_lemmas(title), 2), (_lemmas(text), 1)]), used, ())


def pick(texts: Sequence[str], *, title: str = "", used: Mapping[str, int] = _NO_USE) -> list[Icon]:
    """Значок на кожен пункт: пункт важить удвічі більше за заголовок; на слайді без повторів."""
    title_lemmas = _lemmas(title)
    chosen: list[Icon] = []
    for text in texts:
        taken = [icon.name for icon in chosen]
        icon = _best(_scores([(_lemmas(text), 2), (title_lemmas, 1)]), used, taken)
        chosen.append(icon or fallback(used, taken))
    return chosen


@lru_cache(maxsize=512)
def png(name: str, rgb: tuple[int, int, int]) -> bytes:
    """Значок у кольорі `rgb` — PNG 256×256 RGBA з прозорим тлом."""
    from PIL import Image

    with _assets().joinpath(f"{name}.png").open("rb") as handle:
        mask = Image.open(handle).convert("L")
    image = Image.new("RGBA", mask.size, (*rgb, 255))
    image.putalpha(mask)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def self_check() -> int:
    """Перевірка постачання: каталог, кожна маска й таблиця ширин на місці. Повертає число значків."""
    from PIL import Image

    from app.export import fit

    names = list(_load().by_name)
    for name in names:
        with _assets().joinpath(f"{name}.png").open("rb") as handle:
            mask = Image.open(handle)
            mask.load()
        if mask.mode != "L" or mask.size != (256, 256):
            raise RuntimeError(f"значок {name}: {mask.mode} {mask.size}, очікувано L 256×256")
    if not png(names[0], (0, 0, 0)):
        raise RuntimeError("не вдалося тонувати значок")
    if not fit.text_width_pt("Ш", 10) > fit.text_width_pt("і", 10) > 0:
        raise RuntimeError("таблиця ширин шрифту пошкоджена")
    return len(names)
