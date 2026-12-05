"""Thread-safe, runtime-reloadable configuration.

Values come from config/settings.yaml, overridden by environment variables named
SUPPORT__<SECTION>__<KEY> (double underscore separates levels). Components never
cache config values: they call ``get_config()`` at decision time, so a runtime
change (e.g. new SLA hours) takes effect on the next decision.
"""
from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _coerce(value: str) -> Any:
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return value


class Config:
    def __init__(self, path: Path | str | None = None, overrides: dict | None = None):
        self._lock = threading.RLock()
        self._path = Path(path) if path else DEFAULT_CONFIG_PATH
        self._overrides = overrides or {}
        self._data: dict = {}
        self.reload()

    def reload(self) -> dict:
        with self._lock:
            with open(self._path, encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            data = _deep_merge(data, self._env_overrides())
            data = _deep_merge(data, self._overrides)
            self._validate(data)
            self._data = data
            return copy.deepcopy(self._data)

    @staticmethod
    def _env_overrides() -> dict:
        out: dict = {}
        for key, value in os.environ.items():
            if not key.startswith("SUPPORT__"):
                continue
            parts = [p.lower() for p in key.split("__")[1:]]
            node = out
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = _coerce(value)
        return out

    @staticmethod
    def _validate(data: dict) -> None:
        sess = data.get("sessions", {})
        if int(sess.get("context_messages", 10)) < 10:
            raise ValueError("sessions.context_messages must be >= 10")
        delays = data.get("knowledge_base", {}).get("retry_delays_minutes", [])
        if any(float(d) <= 0 for d in delays):
            raise ValueError("retry delays must be positive")
        ratio = data.get("tickets", {}).get("sla_warning_ratio", 0.75)
        if not 0 < float(ratio) < 1:
            raise ValueError("tickets.sla_warning_ratio must be in (0,1)")

    def get(self, dotted: str, default: Any = None) -> Any:
        with self._lock:
            node: Any = self._data
            for part in dotted.split("."):
                if not isinstance(node, dict) or part not in node:
                    return default
                node = node[part]
            return copy.deepcopy(node)

    def update(self, dotted: str, value: Any) -> None:
        """Runtime change (not persisted to disk). Validated before applying."""
        with self._lock:
            new = copy.deepcopy(self._data)
            node = new
            parts = dotted.split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value
            self._validate(new)
            self._data = new
            # keep it across reload() too
            ov = self._overrides
            for part in parts[:-1]:
                ov = ov.setdefault(part, {})
            ov[parts[-1]] = copy.deepcopy(value)

    def as_dict(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._data)

    def path(self, dotted: str) -> Path:
        p = Path(self.get(dotted))
        return p if p.is_absolute() else PROJECT_ROOT / p


_config: Config | None = None
_config_lock = threading.Lock()


def get_config() -> Config:
    global _config
    with _config_lock:
        if _config is None:
            _config = Config(os.environ.get("SUPPORT_CONFIG_PATH") or None)
        return _config


def set_config(cfg: Config) -> None:
    global _config
    with _config_lock:
        _config = cfg
