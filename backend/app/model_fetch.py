"""Завантаження ВСІХ моделей пошуку й розбору в пласке дерево `models/…` + manifest.json.

## Хто це запускає

* **Майстер першого запуску** — кнопкою «Завантажити з інтернету», коли
  викладач уперше відкриває застосунок на машині з мережею. API запускає цей
  модуль ОКРЕМИМ процесом (`python -m app.model_fetch --progress-json`) і
  читає його прогрес рядками JSON зі stdout (`app/api/model_files.py`).
* **Машина розробника і CI** — через `scripts/fetch_models.py`, тонку обгортку
  над цим самим модулем.

Після завантаження застосунок працює без мережі: усе, що потрібно для розбору
документів і пошуку, лежить у теці даних.

## Чому окремий процес і чому тут немає `app.net_guard`

API й воркер живуть під мережевим гардом: будь-яке з'єднання за межі
127.0.0.1 у них падає, і так має лишатися — процес, що бачить навчальні
матеріали, фізично не може вийти в мережу. Цей модуль — єдиний код у
пакеті, якому мережа дозволена, і тому він:

* НЕ імпортує нічого з `app` (тест це перевіряє) — тож гард у його процесі не
  ставиться, а сам він не має доступу ні до бази, ні до матеріалів;
* робить лише GET за ФІКСОВАНИМИ адресами каталогу нижче — жодна адреса не
  приходить ззовні, жоден байт користувача не відправляється;
* ніколи не запускається сам: лише явною дією викладача в майстрі.

## Чому пласке дерево, а не кеш HuggingFace

Кеш HF (`~/.cache/huggingface/hub/models--org--repo/snapshots/<sha>/…`) — це
зручність розробника й тягар у постачаному офлайн-продукті:

* він тримає файли як **симлінки** на `blobs/`, а на Windows без Developer Mode
  створення симлінка дає `WinError 1314` для непривілейованого користувача —
  саме такого, як викладач на доменній машині;
* імена каталогів містять commit-sha, тобто шлях змінюється при кожному
  оновленні моделі, і жоден інсталятор не може на нього послатися;
* він не має контрольних сум, які можна перевірити при встановленні з USB.

Пласке дерево + `manifest.json` із SHA-256 кожного файлу вирішує всі три задачі
одразу: шлях стабільний, симлінків немає, цілісність перевіряється
`scripts/verify_models.py`.

## Виняток: каталог `docling/`

`DOCLING_ARTIFACTS_PATH` має вказувати на БАТЬКІВСЬКИЙ каталог, що містить теки
виду `<org>--<repo>` — це жорсткий контракт Docling. Тому моделі Docling
лежать під `models/docling/<org>--<repo>/…` з ВНУТРІШНЬОЮ структурою репозиторію
(TableFormer шукає саме `model_artifacts/tableformer/accurate/…`), а не пласко.
OCR — окремий випадок того ж контракту: Docling шукає ваги RapidOCR у
`<artifacts_path>/RapidOcr/<ім'я файлу>` (`RapidOcrModel._model_repo_folder`).

Приклад:
    python scripts/fetch_models.py --models-dir assets/models
    python scripts/fetch_models.py --profile tiny --models-dir /tmp/m   # для CI
    python scripts/fetch_models.py --print-fingerprint                  # ключ кешу CI
    python -m app.model_fetch --models-dir <тека> --progress-json      # майстер
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = [
    "CATALOG",
    "HF_ENDPOINT",
    "MANIFEST_NAME",
    "MANIFEST_SCHEMA",
    "MODELSCOPE_ENDPOINT",
    "PROFILES",
    "DownloadError",
    "Mirror",
    "ModelAsset",
    "ModelFile",
    "PlannedFile",
    "build_manifest",
    "catalog_for",
    "check_urls",
    "component_of",
    "download",
    "fetch",
    "fingerprint",
    "human",
    "main",
    "missing_files",
    "plan_downloads",
    "remote_size",
    "sha256_file",
]

MANIFEST_SCHEMA = 1
MANIFEST_NAME = "manifest.json"
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
MODELSCOPE_ENDPOINT = "https://www.modelscope.cn/models"
# ЛИШЕ ASCII: значення HTTP-заголовка кодується в latin-1, і кирилиця валить
# запит із UnicodeEncodeError ще до з'єднання. Помилка вилазить аж у
# http.client.putheader, тому виглядає як збій мережі, а не як наш рядок.
_USER_AGENT = "asistent-fetch-models/1.0 (NASV, air-gapped)"
_MIB = 1 << 20

EventFn = Callable[[dict[str, Any]], None]


class DownloadError(RuntimeError):
    """Файл не вдалося отримати з жодного джерела."""


@dataclass(frozen=True, slots=True)
class ModelFile:
    """Один файл моделі."""

    path: str                 # шлях у репозиторії
    as_: str | None = None    # локальний відносний шлях; None → лише ім'я файлу
    # Очікувана SHA-256. Обов'язкова для файлів, що мають дзеркала: інакше
    # дзеркало могло б підсунути інші байти під тим самим ім'ям.
    sha256: str | None = None

    def relpath(self) -> str:
        return self.as_ if self.as_ is not None else self.path.rsplit("/", 1)[-1]


@dataclass(frozen=True, slots=True)
class Mirror:
    """Запасне джерело ТИХ САМИХ байтів. Вміст звіряється з `ModelFile.sha256`."""

    endpoint: str
    repo: str
    revision: str

    def url(self, path: str) -> str:
        return f"{self.endpoint}/{self.repo}/resolve/{self.revision}/{path}"


@dataclass(frozen=True, slots=True)
class ModelAsset:
    """Модель як одиниця постачання."""

    id: str
    repo: str
    revision: str
    dest: str                 # каталог відносно models_dir
    licence: str
    purpose: str
    approx_mb: int
    files: tuple[ModelFile, ...]
    profiles: tuple[str, ...] = ("full",)
    notes: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)
    endpoint: str | None = None          # None → HuggingFace (`HF_ENDPOINT`)
    mirrors: tuple[Mirror, ...] = ()

    def url(self, f: ModelFile) -> str:
        return f"{self.endpoint or HF_ENDPOINT}/{self.repo}/resolve/{self.revision}/{f.path}"

    def urls(self, f: ModelFile) -> list[str]:
        """Основне джерело, далі дзеркала — у порядку спроб."""
        return [self.url(f), *(m.url(f.path) for m in self.mirrors)]

    def local_relpath(self, f: ModelFile) -> str:
        return f"{self.dest}/{f.relpath()}"


def _docling(path: str) -> ModelFile:
    """Моделі Docling зберігають ВНУТРІШНЮ структуру репозиторію — див. модуль-докстрінг."""
    return ModelFile(path, as_=path)


# --------------------------------------------------------------------- каталог
# ВАЖЛИВО: точні шляхи файлів у репозиторіях змінюються між релізами моделей.
# Перед постачанням прогнати `--check-urls` на машині з мережею: він зробить
# HEAD по кожному URL і покаже, що саме зникло. Тихого фолбеку немає навмисно —
# краще гучна помилка на машині розробника, ніж модель, якої не вистачить на
# машині викладача вже без мережі.
CATALOG: tuple[ModelAsset, ...] = (
    # ------------------------------------------------------------- Docling: layout
    ModelAsset(
        id="docling-layout-heron",
        # Організація `docling-project`, НЕ застаріла `ds4sd`: Docling 2.126.0
        # шукає теку `repo_id.replace("/", "--")`, тож старе ім'я = чужий шлях.
        # Джерело істини — `LayoutObjectDetectionOptions().model_spec`, а не
        # сторінка моделі на HuggingFace: обидва імена там живі й віддають файли.
        repo="docling-project/docling-layout-heron",
        revision="main",
        dest="docling/docling-project--docling-layout-heron",
        licence="MIT",
        purpose="Аналіз розмітки сторінки (RT-DETRv2)",
        approx_mb=164,
        files=(
            _docling("config.json"),
            _docling("model.safetensors"),
            _docling("preprocessor_config.json"),
        ),
    ),
    # --------------------------------------------------- Docling: TableFormer V1
    # V1, не V2: у V2 дві відкриті регресії (docling#3158, #3553).
    # Возимо і accurate, і fast: на Apple Silicon TableFormer примусово на CPU
    # (жорсткий guard `if device == MPS: device = CPU` у table_structure_model.py),
    # і різниця accurate/fast там — це різниця між хвилинами й десятками хвилин.
    ModelAsset(
        id="docling-tableformer",
        repo="docling-project/docling-models",
        # Ревізія ПРИБИТА: `TableStructureModel.download_models` у Docling 2.126.0
        # тягне саме v2.3.0. `main` мовчки дав би інші ваги під тим самим шляхом.
        revision="v2.3.0",
        dest="docling/docling-project--docling-models",
        licence="CDLA-Permissive-2.0",
        purpose="Структура таблиць (TableFormer V1)",
        approx_mb=342,
        files=(
            _docling("model_artifacts/tableformer/accurate/tableformer_accurate.safetensors"),
            _docling("model_artifacts/tableformer/accurate/tm_config.json"),
            _docling("model_artifacts/tableformer/fast/tableformer_fast.safetensors"),
            _docling("model_artifacts/tableformer/fast/tm_config.json"),
        ),
    ),
    # -------------------------------------------------------- Docling: формули/код
    ModelAsset(
        id="docling-codeformula-v2",
        repo="docling-project/CodeFormulaV2",
        revision="main",
        dest="docling/docling-project--CodeFormulaV2",
        licence="CDLA-Permissive-2.0",
        purpose="Розпізнавання формул у LaTeX і блоків коду",
        approx_mb=609,
        files=(
            _docling("config.json"),
            _docling("generation_config.json"),
            _docling("model.safetensors"),
            _docling("preprocessor_config.json"),
            _docling("tokenizer.json"),
            _docling("tokenizer_config.json"),
            _docling("special_tokens_map.json"),
        ),
        notes="Без нього FORMULA-елементи лишаються нерозпізнаним растром.",
    ),
    # ------------------------------------------------ Docling: класифікація рисунків
    ModelAsset(
        id="docling-figure-classifier",
        # Це ОКРЕМИЙ репозиторій, а не перейменована `ds4sd/DocumentFigureClassifier`:
        # Docling 2.126.0 бере пресет `document_figure_classifier_v2`, який вказує
        # саме на -v2.5. Старий репозиторій живий і віддає файли, тому помилка
        # проявлялась не при завантаженні, а аж на розборі документа.
        repo="docling-project/DocumentFigureClassifier-v2.5",
        revision="main",
        dest="docling/docling-project--DocumentFigureClassifier-v2.5",
        licence="CDLA-Permissive-2.0",
        purpose="Класифікація рисунків — гейтинг дорогого VLM-опису",
        approx_mb=16,
        files=(
            _docling("config.json"),
            _docling("model.safetensors"),
            _docling("preprocessor_config.json"),
        ),
        notes="Зрізає 60–80% викликів VLM: 500-сторінкова методичка має 300–800 "
              "PictureItem, з яких реальних схем — близько 150.",
    ),
    # ------------------------------------------------------------------- RapidOCR
    # PP-OCRv5, східнослов'янська модель розпізнавання (uk/ru/be). НІКОЛИ не
    # `chinese` — це дефолт RapidOCR на Windows через OcrAutoOptions.
    #
    # ТЕКА І ІМЕНА — ЦЕ КОНТРАКТ DOCLING, а не наш вибір. З `artifacts_path`
    # Docling шукає ваги в `<artifacts_path>/RapidOcr/<basename URL реєстру
    # rapidocr>` і без них падає ще на створенні конвеєра — тобто не
    # розбирається ЖОДЕН PDF, навіть текстовий. Раніше каталог клав файли в
    # `models/rapidocr/` з іменами старого реєстру (`…_mobile_det.onnx`) і з
    # репозиторію `RapidAI/RapidOCR` на HuggingFace, якого там немає (HTTP 401):
    # свіжа машина без ручного копіювання не розібрала б нічого.
    # test_model_layout_contract звіряє імена з резолвером самого Docling.
    #
    # Джерела: дзеркало на HuggingFace (тим самим хостом, що й решта моделей),
    # прибите до коміту, далі офіційний ModelScope, звідки їх бере сам
    # rapidocr. Байти обох звірено: SHA-256 нижче — обов'язкова перевірка.
    ModelAsset(
        id="rapidocr-ppocrv5",
        repo="ml-resources/RapidOCR",
        revision="9e3e86b140e395f7cc8fd546e809def4c7a45ff4",
        dest="docling/RapidOcr",
        licence="Apache-2.0",
        purpose="OCR українською (PP-OCRv5: детекція, напрям рядка, розпізнавання)",
        approx_mb=13,
        files=(
            ModelFile(
                "onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx",
                sha256="4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
            ),
            ModelFile(
                "onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
                sha256="e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
            ),
            ModelFile(
                "onnx/PP-OCRv5/rec/eslav_PP-OCRv5_rec_mobile.onnx",
                sha256="08705d6721849b1347d26187f15a5e362c431963a2a62bfff4feac578c489aab",
            ),
        ),
        mirrors=(Mirror(MODELSCOPE_ENDPOINT, "RapidAI/RapidOCR", "v3.9.2"),),
        notes="RapidOCR бере ЛИШЕ першу мову зі списку lang=[...].",
    ),
    # ------------------------------------------------------------------ ембедер
    ModelAsset(
        id="qwen3-embedding-0.6b",
        repo="onnx-community/Qwen3-Embedding-0.6B-ONNX",
        revision="main",
        dest="embeddings/qwen3-embedding-0.6b",
        licence="Apache-2.0",
        purpose="Ембединги (1024-d, last-token pooling)",
        approx_mb=597,
        files=(
            ModelFile("onnx/model_int8.onnx"),
            ModelFile("config.json"),
            ModelFile("tokenizer.json"),
            ModelFile("tokenizer_config.json"),
            ModelFile("special_tokens_map.json"),
        ),
        notes="Ім'я файлу мусить збігатися з registry.EmbeddingModel.onnx_file.",
    ),
    # ----------------------------------------------------------------- реранкер
    ModelAsset(
        id="qwen3-reranker-0.6b",
        repo="onnx-community/Qwen3-Reranker-0.6B-ONNX",
        revision="main",
        dest="rerank/qwen3-reranker-0.6b",
        licence="Apache-2.0",
        purpose="Крос-енкодер реранкінгу",
        # 1.1 ГБ, а не 640 МБ: `model_quantized.onnx` помітно більший за int8-файл,
        # якого в репозиторії немає. Саме через цю цифру бюджет теки `models/`
        # у docs/DEPLOY.md (1.2-1.8 ГБ) занижений — фактично виходить 2.8 ГБ.
        approx_mb=1100,
        files=(
            # У цьому репозиторії НЕМАЄ `model_int8.onnx` — лише `model_quantized.onnx`
            # (той самий int8) і `model_q4.onnx`. Перевірено через HF API: запит
            # int8-файлу повертав 404, і завантаження всього профілю падало на
            # останньому кроці, вже після 585 МБ ембедера.
            ModelFile("onnx/model_quantized.onnx"),
            ModelFile("config.json"),
            ModelFile("tokenizer.json"),
            ModelFile("tokenizer_config.json"),
            ModelFile("special_tokens_map.json"),
        ),
        notes="ms-marco-моделі непридатні: підтверджений колапс на українській.",
    ),
    # ------------------------------------------------------- профіль CI: крихітні
    # PR-прогони не мають тягнути 1.8 ГБ. Ця модель існує лише щоб довести, що
    # шлях завантаження, маніфест і перевірка SHA-256 працюють end-to-end.
    ModelAsset(
        id="tiny-embedding",
        repo="sentence-transformers/all-MiniLM-L6-v2",
        # РЕВІЗІЯ ПРИБИТА ДО КОМІТУ, А НЕ ДО `main`.
        # Тут був `main`, і саме через це зелений конвеєр почервонів без жодної
        # зміни в цьому репозиторії: апстрім перебудував теку `onnx/`, і крок
        # «Моделі» впав з HTTP 404 на файлі, який учора існував. Гілка — рухома
        # ціль, тож для CI вона означає «збірка залежить від чужих комітів».
        # Оновлювати свідомо: перевірити список файлів через
        # https://huggingface.co/api/models/<repo> і підставити новий sha.
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        dest="embeddings/tiny-embedding",
        licence="Apache-2.0",
        purpose="Заглушка ембедера для CI",
        approx_mb=87,
        files=(
            # fp32, А НЕ КВАНТОВАНА ВЕРСІЯ — І ЦЕ НЕ НЕДОГЛЯД.
            # Апстрім замінив єдиний `model_quantized.onnx` (~23 МБ) на чотири
            # файли під конкретні набори інструкцій: `qint8_arm64`,
            # `qint8_avx512`, `qint8_avx512_vnni`, `quint8_avx2`. Матриця CI —
            # це windows-latest (x86_64) І macos-26 (arm64), тож жоден із них
            # не підходить обом. `model.onnx` архітектурно нейтральний.
            # Ціна — 86 МБ замість 23, але крок «Моделі» кешується через
            # actions/cache, тобто платимо один раз на зміну каталогу, а
            # бюджет профілю `tiny` (<100 МБ, test_packaging_models.py)
            # витримано.
            ModelFile("onnx/model.onnx"),
            ModelFile("config.json"),
            ModelFile("tokenizer.json"),
            ModelFile("tokenizer_config.json"),
            ModelFile("special_tokens_map.json"),
        ),
        profiles=("tiny",),
    ),
)

PROFILES: tuple[str, ...] = ("full", "tiny")


def catalog_for(profile: str, only: tuple[str, ...] = ()) -> list[ModelAsset]:
    """Моделі профілю; `only` додатково звужує за id."""
    if profile not in PROFILES:
        raise SystemExit(f"Невідомий профіль {profile!r}. Доступні: {', '.join(PROFILES)}")
    chosen = [m for m in CATALOG if profile in m.profiles]
    if only:
        wanted = set(only)
        chosen = [m for m in chosen if m.id in wanted]
        missing = wanted - {m.id for m in chosen}
        if missing:
            raise SystemExit(f"Немає таких моделей у профілі {profile!r}: {', '.join(sorted(missing))}")
    return chosen


def component_of(asset: ModelAsset) -> str:
    """Група, яку бачить викладач: `embeddings`, `rerank` або `docling`."""
    return asset.dest.split("/", 1)[0]


def fingerprint(assets: list[ModelAsset]) -> str:
    """Стабільний хеш СПЕЦИФІКАЦІЇ (не вмісту) — ключ кешу CI.

    Змінився каталог → змінився ключ → CI перезавантажує моделі. Не змінився →
    кеш GitHub Actions віддає ~1.8 ГБ за секунди замість годин.
    """
    payload = json.dumps(
        [
            {
                "id": a.id,
                "repo": a.repo,
                "revision": a.revision,
                "dest": a.dest,
                "files": [[f.path, f.relpath()] for f in a.files],
            }
            for a in sorted(assets, key=lambda a: a.id)
        ],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------ стан диска
def sha256_file(path: Path, chunk: int = _MIB) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def human(n: int) -> str:
    value = float(n)
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if value < 1024 or unit == "ГБ":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} ГБ"


def _present(dest: Path, f: ModelFile, *, verify_hash: bool) -> bool:
    """Файл на місці. Порожній файл — не файл: так виглядає обірване копіювання.

    Наші власні завантаження атомарні (`.part` → перейменування), тож уже
    наявний файл повний; хеш звіряється лише там, де він прибитий у каталозі.
    """
    try:
        if dest.stat().st_size <= 0:
            return False
    except OSError:
        return False
    if verify_hash and f.sha256:
        return sha256_file(dest) == f.sha256
    return True


def missing_files(models_dir: Path, assets: Sequence[ModelAsset]) -> list[tuple[ModelAsset, ModelFile]]:
    """Яких файлів бракує. Без мережі й без хешування — для миттєвого статусу."""
    models_dir = Path(models_dir)
    return [
        (asset, f)
        for asset in assets
        for f in asset.files
        if not _present(models_dir / asset.local_relpath(f), f, verify_hash=False)
    ]


# ------------------------------------------------------------------ мережа
def _request(url: str, method: str = "GET") -> urllib.request.Request:
    req = urllib.request.Request(url, method=method)
    req.add_header("User-Agent", _USER_AGENT)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token and url.startswith(HF_ENDPOINT):
        req.add_header("Authorization", f"Bearer {token}")
    return req


# Будь-що з цього — «мережа підвела», а не «файлу не існує».
_TRANSIENT = (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException)


def remote_size(url: str, *, timeout: float = 30.0) -> int | None:
    """Розмір файлу за HEAD або None. Перенаправлення на CDN urllib проходить сам."""
    try:
        with urllib.request.urlopen(_request(url, "HEAD"), timeout=timeout) as resp:
            value = int(resp.headers.get("Content-Length") or 0)
    except (*_TRANSIENT, ValueError):
        return None
    return value if value > 0 else None


def _fetch_into(
    url: str,
    part: Path,
    *,
    expected_size: int | None,
    on_progress: Callable[[int], None] | None,
) -> None:
    """Дописати `.part` з місця обриву.

    Докачування — не розкіш: 1.1 ГБ реранкера на нестабільному з'єднанні без
    нього означали б нескінченне «почати спочатку».
    """
    offset = part.stat().st_size if part.exists() else 0
    if expected_size is not None and offset > expected_size:
        part.unlink()
        offset = 0
    if expected_size is not None and offset == expected_size:
        return  # обірвалось уже ПІСЛЯ останнього байта — лишилось перейменувати

    req = _request(url)
    if offset:
        req.add_header("Range", f"bytes={offset}-")
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and offset:
            # Огризок не відповідає файлу на сервері — починати з нуля.
            part.unlink(missing_ok=True)
        raise
    with resp:
        if offset and getattr(resp, "status", 200) != 206:
            offset = 0  # сервер проігнорував Range і віддає файл цілком
        with part.open("ab" if offset else "wb") as out:
            done = offset
            if on_progress is not None:
                on_progress(done)
            while block := resp.read(_MIB):
                out.write(block)
                done += len(block)
                if on_progress is not None:
                    on_progress(done)
    if expected_size is not None and part.stat().st_size != expected_size:
        # З'єднання закрилось раніше за останній байт. Повтор докачає решту.
        raise OSError(
            f"з'єднання обірвано: {human(part.stat().st_size)} з {human(expected_size)}"
        )


def download(
    urls: str | Sequence[str],
    dest: Path,
    *,
    sha256: str | None = None,
    expected_size: int | None = None,
    retries: int = 3,
    quiet: bool = True,
    on_progress: Callable[[int], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Завантажити один файл. Повертає кількість байтів.

    Пишемо в `.part` і перейменовуємо: перервана мережа не має лишати
    правдоподібний огризок, який пройде за розміром і провалиться на SHA-256
    через півгодини встановлення. Джерела пробуються по черзі; «файлу немає»
    (401/403/404) одразу веде до наступного, решта помилок — до повтору з
    докачуванням.
    """
    candidates = [urls] if isinstance(urls, str) else list(urls)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    problems: list[str] = []

    for url in candidates:
        for attempt in range(1, retries + 1):
            try:
                _fetch_into(url, part, expected_size=expected_size, on_progress=on_progress)
            except urllib.error.HTTPError as exc:
                problems.append(f"{url}: HTTP {exc.code}")
                if exc.code in (401, 403, 404, 410):
                    break  # цього файлу тут немає — повтор не допоможе
            except _TRANSIENT as exc:
                problems.append(f"{url}: {exc}")
            else:
                if sha256 and sha256_file(part) != sha256:
                    part.unlink(missing_ok=True)
                    problems.append(f"{url}: вміст не збігається з очікуваною SHA-256")
                    break  # інше джерело, а не повтор того самого
                part.replace(dest)
                if not quiet:
                    print(f"  завантажено {human(dest.stat().st_size):>10}  {dest.name}",
                          file=sys.stderr)
                return dest.stat().st_size
            if attempt < retries:
                sleep(2 ** attempt)

    detail = problems[-1] if problems else "невідома причина"
    raise DownloadError(f"Не вдалося завантажити {dest.name}: {detail}")


def check_urls(assets: list[ModelAsset]) -> int:
    """HEAD по кожному URL. Повертає кількість недоступних."""
    bad = 0
    for asset in assets:
        for f in asset.files:
            for url in asset.urls(f):
                try:
                    with urllib.request.urlopen(_request(url, "HEAD"), timeout=30) as resp:
                        size = int(resp.headers.get("Content-Length") or 0)
                        print(f"  OK   {human(size):>10}  {url}")
                except Exception as exc:  # тут цікавить будь-яка причина
                    bad += 1
                    print(f"  ЗБІЙ            {url}\n         {exc}", file=sys.stderr)
    return bad


# ------------------------------------------------------------- план і процес
@dataclass(frozen=True, slots=True)
class PlannedFile:
    asset: ModelAsset
    file: ModelFile
    dest: Path
    size: int | None = None   # за HEAD; None — сервер не сказав

    @property
    def relpath(self) -> str:
        return self.asset.local_relpath(self.file)

    @property
    def estimate(self) -> int:
        """Розмір для прогресу: точний, а як невідомий — частка оцінки моделі."""
        if self.size is not None:
            return self.size
        return max(1, self.asset.approx_mb * _MIB // max(1, len(self.asset.files)))


def plan_downloads(
    models_dir: Path,
    assets: Sequence[ModelAsset],
    *,
    force: bool = False,
    probe_sizes: bool = True,
) -> list[PlannedFile]:
    """Що треба завантажити, з розмірами за HEAD (паралельно — 27 запитів по
    черзі давали б півхвилини тиші перед першим байтом)."""
    models_dir = Path(models_dir)
    todo = [
        PlannedFile(asset, f, models_dir / asset.local_relpath(f))
        for asset in assets
        for f in asset.files
        if force or not _present(models_dir / asset.local_relpath(f), f, verify_hash=True)
    ]
    if probe_sizes and todo:
        with ThreadPoolExecutor(max_workers=8) as pool:
            sizes = list(pool.map(lambda p: remote_size(p.asset.url(p.file)), todo))
        todo = [replace(p, size=s) for p, s in zip(todo, sizes, strict=True)]
    return todo


def fetch(
    models_dir: Path,
    assets: Sequence[ModelAsset],
    *,
    force: bool = False,
    quiet: bool = False,
    on_event: EventFn | None = None,
    probe_sizes: bool = True,
    progress_interval_s: float = 0.5,
) -> int:
    """Завантажити все, чого бракує. Повертає кількість завантажених байтів.

    `on_event` отримує словники `plan` → `progress`… → `file` …; на них
    будує індикатор майстер першого запуску.
    """
    models_dir = Path(models_dir)
    emit = on_event or (lambda _event: None)
    todo = plan_downloads(models_dir, assets, force=force, probe_sizes=probe_sizes)
    progress = _Progress(total=sum(p.estimate for p in todo))
    emit({"event": "plan", "files": len(todo), "totalBytes": progress.total})
    if not quiet and not todo:
        print("  усе вже на місці", file=sys.stderr)

    for planned in todo:
        if not quiet:
            print(f"[{planned.asset.id}] {planned.relpath}", file=sys.stderr)
        progress.file = planned.relpath

        def report(done_in_file: int) -> None:
            now = time.monotonic()
            if now - progress.reported_at < progress_interval_s:
                return
            progress.reported_at = now
            emit({"event": "progress", "doneBytes": progress.done + done_in_file,
                  "totalBytes": progress.total, "file": progress.file})

        size = download(
            planned.asset.urls(planned.file),
            planned.dest,
            sha256=planned.file.sha256,
            expected_size=planned.size,
            quiet=quiet,
            on_progress=report,
        )
        # Оцінку замінюємо фактом: індикатор не має застрягати на 97 %.
        progress.total += size - planned.estimate
        progress.done += size
        emit({"event": "file", "file": planned.relpath, "bytes": size,
              "doneBytes": progress.done, "totalBytes": progress.total})
    return progress.done


@dataclass(slots=True)
class _Progress:
    total: int
    done: int = 0
    file: str = ""
    reported_at: float = 0.0


def build_manifest(models_dir: Path, assets: list[ModelAsset], profile: str) -> dict:
    """Зібрати маніфест із ФАКТИЧНО наявних на диску файлів."""
    models: list[dict] = []
    total = 0
    for asset in assets:
        files: list[dict] = []
        for f in asset.files:
            rel = asset.local_relpath(f)
            path = models_dir / rel
            if not path.exists():
                raise DownloadError(f"Файл відсутній після завантаження: {path}")
            size = path.stat().st_size
            total += size
            files.append({"relpath": rel, "sha256": sha256_file(path), "bytes": size})
        models.append(
            {
                "id": asset.id,
                "version": asset.revision,
                "repo": asset.repo,
                "licence": asset.licence,
                "purpose": asset.purpose,
                "files": files,
            }
        )
    return {
        "schema": MANIFEST_SCHEMA,
        "profile": profile,
        "fingerprint": fingerprint(assets),
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
        "total_bytes": total,
        "models": models,
    }


# ------------------------------------------------------------------------ CLI
def _utf8_console() -> None:
    """UTF-8 НЕЗАЛЕЖНО ВІД КОНСОЛІ.

    На Windows `sys.stdout` має кодування cp1252 з обробником `strict`, тож будь-яка
    кирилиця у виводі валить скрипт з UnicodeEncodeError — саме так падав крок
    перевірки бюджету в CI. Лише в CLI: модуль імпортує й API-процес, і
    переналаштовувати ЙОГО потоки не наша справа.
    """
    for stream in (sys.stdout, sys.stderr):
        # Перенаправлений потік може не вміти reconfigure — тоді як є.
        with contextlib.suppress(AttributeError, ValueError, OSError):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")  # type: ignore[union-attr]


def _json_events(event: dict[str, Any]) -> None:
    # ensure_ascii: межа процесів не має залежати від кодової сторінки консолі.
    print(json.dumps(event, ensure_ascii=True), flush=True)


def _human_events(event: dict[str, Any]) -> None:
    """Прогрес для людини в терміналі: кожні кілька секунд, у stderr."""
    if event.get("event") == "plan":
        print(f"Завантажити файлів: {event['files']}, ~{human(event['totalBytes'])}",
              file=sys.stderr)
    elif event.get("event") == "progress" and event.get("totalBytes"):
        done, total = event["doneBytes"], event["totalBytes"]
        print(f"    …{human(done)} з {human(total)} ({done * 100 // total}%)", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    parser = argparse.ArgumentParser(description="Завантажити моделі Асистента у пласке дерево.")
    parser.add_argument("--models-dir", type=Path, default=Path("assets/models"))
    parser.add_argument("--profile", default="full", choices=PROFILES)
    parser.add_argument("--only", nargs="*", default=[], help="Обмежити конкретними id моделей.")
    parser.add_argument("--force", action="store_true", help="Перезавантажити наявні файли.")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--progress-json", action="store_true",
                        help="Події прогресу рядками JSON у stdout (для майстра першого запуску).")
    parser.add_argument("--check-urls", action="store_true", help="Лише HEAD по всіх URL.")
    parser.add_argument("--print-fingerprint", action="store_true", help="Лише ключ кешу CI.")
    parser.add_argument("--list", action="store_true", help="Показати склад профілю й вийти.")
    args = parser.parse_args(argv)

    assets = catalog_for(args.profile, tuple(args.only))

    if args.print_fingerprint:
        print(fingerprint(assets))
        return 0

    if args.list:
        total = sum(a.approx_mb for a in assets)
        for a in assets:
            print(f"{a.id:28} {a.approx_mb:>5} МБ  {a.licence:22} {a.repo}")
        print(f"{'РАЗОМ':28} {total:>5} МБ")
        return 0

    if args.check_urls:
        bad = check_urls(assets)
        print(f"Недоступних файлів: {bad}", file=sys.stderr)
        return 1 if bad else 0

    quiet = args.quiet or args.progress_json
    emit: EventFn | None = _json_events if args.progress_json else None
    human_progress = None if (quiet or emit is not None) else _human_events
    models_dir = args.models_dir.expanduser().resolve()
    try:
        models_dir.mkdir(parents=True, exist_ok=True)
        fetch(models_dir, assets, force=args.force, quiet=quiet,
              on_event=emit or human_progress,
              progress_interval_s=0.5 if emit is not None else 5.0)
        if emit is not None:
            emit({"event": "verify"})
        manifest = build_manifest(models_dir, assets, args.profile)
        (models_dir / MANIFEST_NAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except (DownloadError, OSError) as exc:
        if emit is not None:
            emit({"event": "error", "message": str(exc)})
        else:
            print(f"ПОМИЛКА: {exc}", file=sys.stderr)
        return 1

    if emit is not None:
        emit({"event": "done", "totalBytes": manifest["total_bytes"],
              "fingerprint": manifest["fingerprint"]})
    else:
        print(
            f"\nМаніфест: {models_dir / MANIFEST_NAME}\n"
            f"Моделей: {len(manifest['models'])}, разом {human(manifest['total_bytes'])}, "
            f"відбиток {manifest['fingerprint']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
