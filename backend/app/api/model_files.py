"""Файли моделей: що на диску і завантаження з інтернету в майстрі першого запуску.

СЦЕНАРІЙ. Викладач ставить застосунок на машині з інтернетом, у майстрі
натискає «Завантажити з інтернету», дає один документ на пробу — і далі
працює без мережі. Звідси дві частини цього модуля:

* `component_status` — миттєва відповідь «чого бракує» без мережі й без
  хешування (майстер опитує її щосекунди);
* `ModelFilesDownload` — один фоновий процес завантаження на застосунок.

ЧОМУ ОКРЕМИЙ ПРОЦЕС, А НЕ ПОТІК API. API-процес живе під мережевим гардом
(`app.net_guard`): будь-яке з'єднання за межі 127.0.0.1 у ньому падає. Так і
має лишитися — процес, який бачить навчальні матеріали, фізично не може
вийти в мережу. Завантажує `python -m app.model_fetch`: він не імпортує
нічого з `app`, не відкриває бази, не читає матеріалів і робить лише GET за
фіксованими адресами каталогу. Запускається ЛИШЕ кнопкою викладача.

ЧОМУ `subprocess.Popen` І ПОТІК-ЧИТАЧ, А НЕ `asyncio.create_subprocess_exec`.
На Windows асинхронні підпроцеси існують лише в Proactor-циклі; uvicorn
у частині режимів ставить Selector, і тоді виклик падає з
NotImplementedError — саме на цільовій платформі. Наглядач воркерів з тієї ж
причини теж працює через Popen.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = [
    "CANCELLED",
    "DONE",
    "FAILED",
    "IDLE",
    "RUNNING",
    "ModelFilesDownload",
    "component_status",
    "default_command",
]

log = logging.getLogger("asistent.api.model_files")

IDLE = "idle"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# Корінь пакета `app` — так само, як у наглядача воркерів: `python -m` шукає
# пакет від робочого каталогу НОВОГО процесу, а не від нашого.
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------- що на диску
def component_status(models_dir: Path) -> dict[str, dict[str, Any]]:
    """Наявність файлів за групами, які бачить викладач.

    Джерело істини — той самий каталог, з якого їх завантажують: інакше
    «файли на місці» і «що завантажить кнопка» могли б розійтися.
    `missingBytes` — оцінка, щоб кнопка могла чесно сказати «~2.9 ГБ».
    """
    from app.model_fetch import catalog_for, component_of, missing_files

    assets = catalog_for("full")
    groups: dict[str, dict[str, Any]] = {}
    for asset in assets:
        group = groups.setdefault(component_of(asset), {"missingFiles": 0, "missingBytes": 0})
        group.setdefault("files", 0)
        group["files"] += len(asset.files)
    for asset, _file in missing_files(models_dir, assets):
        group = groups[component_of(asset)]
        group["missingFiles"] += 1
        group["missingBytes"] += asset.approx_mb * (1 << 20) // max(1, len(asset.files))
    for group in groups.values():
        group["present"] = group["missingFiles"] == 0
    return groups


# ----------------------------------------------------------- завантаження
def default_command(models_dir: Path) -> list[str]:
    # -X utf8 обов'язковий на Windows: інакше кирилиця в шляху теки даних
    # (ім'я користувача!) падає на cp1251 ще до першого байта.
    return [sys.executable, "-X", "utf8", "-m", "app.model_fetch",
            "--models-dir", str(models_dir), "--progress-json"]


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_PACKAGE_ROOT), *(p for p in (env.get("PYTHONPATH"),) if p)]
    )
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


class ModelFilesDownload:
    """Один процес завантаження на застосунок: повторне «Завантажити» під час
    роботи повертає поточний стан, а не запускає другий процес у ту саму теку."""

    def __init__(
        self,
        models_dir: Path,
        *,
        on_success: Callable[[], None] | None = None,
        command: Callable[[Path], list[str]] = default_command,
    ) -> None:
        self.models_dir = Path(models_dir)
        self._on_success = on_success
        self._command = command
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._cancelled = False
        self._error: str | None = None
        self._stderr: deque[str] = deque(maxlen=30)
        self._state: dict[str, Any] = self._fresh(IDLE)

    @staticmethod
    def _fresh(state: str) -> dict[str, Any]:
        return {
            "state": state,
            "phase": None,          # plan | download | verify | done
            "doneBytes": 0,
            "totalBytes": None,
            "file": None,
            "message": "",
            "startedAt": None,
            "finishedAt": None,
        }

    # ------------------------------------------------------------ публічне
    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._state["state"] == RUNNING:
                return dict(self._state)
            self._state = self._fresh(RUNNING)
            self._state.update(phase="plan", startedAt=time.time())
            self._cancelled = False
            self._error = None
            self._stderr.clear()
            cmd = self._command(self.models_dir)
            log.info("Завантаження файлів моделей: %s", " ".join(cmd))
            try:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    stdin=subprocess.DEVNULL, env=_child_env(), cwd=str(_PACKAGE_ROOT),
                    creationflags=_CREATE_NO_WINDOW,
                )
            except OSError as exc:
                self._state.update(state=FAILED, finishedAt=time.time(),
                                   message=f"Не вдалося запустити завантаження: {exc}")
                return dict(self._state)
            self._proc = proc
            snapshot = dict(self._state)
        threading.Thread(target=self._drain_stderr, args=(proc,),
                         name="model-files-stderr", daemon=True).start()
        threading.Thread(target=self._pump, args=(proc,),
                         name="model-files-download", daemon=True).start()
        return snapshot

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            if proc is None or self._state["state"] != RUNNING:
                return dict(self._state)
            self._cancelled = True
        # Процес міг уже завершитися сам між перевіркою і terminate().
        with contextlib.suppress(OSError):
            proc.terminate()
        return self.status()

    def wait(self, timeout: float | None = None) -> dict[str, Any]:
        """Дочекатися кінця (тести і зупинка застосунку)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.status()["state"] == RUNNING:
            if deadline is not None and time.monotonic() > deadline:
                break
            time.sleep(0.02)
        return self.status()

    # ----------------------------------------------------------- службове
    def _apply(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        with self._lock:
            state = self._state
            if kind == "plan":
                state.update(phase="download", totalBytes=event.get("totalBytes"), doneBytes=0)
            elif kind in ("progress", "file"):
                state.update(doneBytes=event.get("doneBytes", state["doneBytes"]),
                             totalBytes=event.get("totalBytes", state["totalBytes"]),
                             file=event.get("file", state["file"]))
            elif kind == "verify":
                state.update(phase="verify", file=None)
            elif kind == "done":
                state.update(phase="done", file=None)
                if state["totalBytes"] is not None:
                    state["doneBytes"] = state["totalBytes"]
            elif kind == "error":
                self._error = str(event.get("message") or "")

    def _drain_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        # Без читача заповнений канал stderr зупинив би дочірній процес назавжди.
        if proc.stderr is None:
            return
        for raw in proc.stderr:
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                self._stderr.append(line)

    def _pump(self, proc: subprocess.Popen[bytes]) -> None:
        if proc.stdout is not None:
            for raw in proc.stdout:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    self._stderr.append(line)
                    continue
                if isinstance(event, dict):
                    self._apply(event)
        code = proc.wait()

        with self._lock:
            # Процес дійшов до `done` — файли цілі й перевірені, навіть якщо
            # «Зупинити» натиснули в останню мить: правда тут «готово».
            finished_ok = code == 0 and self._state["phase"] == "done"
        # Підхопити файли ДО того, як стан стане «готово»: майстер, побачивши
        # `done`, одразу перечитує статус — і не мусить застати стару проблему
        # «модель ембедингів недоступна».
        if finished_ok and self._on_success is not None:
            try:
                self._on_success()
            except Exception:
                log.exception("Після завантаження моделей не вдалося їх підхопити")

        with self._lock:
            if finished_ok:
                self._state.update(state=DONE, message="")
            elif self._cancelled:
                self._state.update(
                    state=CANCELLED,
                    message="Уже завантажене збережено — наступна спроба "
                            "продовжить з того самого місця.",
                )
            else:
                detail = self._error or (self._stderr[-1] if self._stderr else f"код виходу {code}")
                self._state.update(state=FAILED, message=detail)
                log.warning("Завантаження файлів моделей не вдалося (код %s): %s\n%s",
                            code, detail, "\n".join(self._stderr))
            self._state["finishedAt"] = time.time()
            self._proc = None

