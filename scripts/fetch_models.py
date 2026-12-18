#!/usr/bin/env python3
"""Завантаження ВСІХ моделей у пласке дерево `models/<model-id>/…` + manifest.json.

CLI машини розробника і CI. Каталог моделей і сам код завантаження живуть у
`backend/app/model_fetch.py`: той самий модуль запускає майстер першого
запуску на машині викладача (кнопка «Завантажити з інтернету»), тож
розійтися зі скриптом він не може за побудовою.

Модуль імпортується без `app.net_guard` і без жодних залежностей поза
стандартною бібліотекою — скрипт працює і в CI до встановлення бекенду.

Приклад:
    python scripts/fetch_models.py --models-dir assets/models
    python scripts/fetch_models.py --profile tiny --models-dir /tmp/m   # для CI
    python scripts/fetch_models.py --print-fingerprint                  # ключ кешу CI
    python scripts/fetch_models.py --check-urls                         # HEAD по каталогу
"""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.model_fetch import *  # скрипт і є цим модулем
from app.model_fetch import main

if __name__ == "__main__":
    raise SystemExit(main())
