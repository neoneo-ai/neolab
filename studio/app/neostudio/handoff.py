"""桌面握手：服务侧写 run/desktop_handoff.json，壳侧读它拿 {port, token}。

schema 照 Unsloth 的 run/desktop_backend.json（本机取证），generation 每轮启动递增 ——
壳认新 generation，不认旧文件。
"""
import hashlib
import os
import secrets
import time

from neostudio import paths

SCHEMA_VERSION = 1
KIND = "tauri"


def new_token() -> str:
    return secrets.token_hex(32)


def _now_ms() -> int:
    return int(time.time() * 1000)


def next_generation() -> int:
    current = read_handoff()
    return int(current.get("generation", 0)) + 1


def write_handoff(port: int, requested_port: int, token: str,
                  backend_pid: int | None = None, app_pid: int | None = None) -> dict:
    import json

    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "token": token,
        "token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
        "app_pid": app_pid if app_pid is not None else 0,
        "backend_pid": backend_pid if backend_pid is not None else os.getpid(),
        "generation": next_generation(),
        "requested_port": requested_port,
        "port": port,
        "started_at_ms": _now_ms(),
        "updated_at_ms": _now_ms(),
    }
    p = paths.handoff_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def read_handoff() -> dict:
    import json

    p = paths.handoff_path()
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def clear_handoff() -> None:
    p = paths.handoff_path()
    if p.is_file():
        p.unlink()
