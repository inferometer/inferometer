"""The 24 frozen oracle raw prompts (generated from suite/oracle/oracle.go)."""
from __future__ import annotations

import hashlib
import json
import os

_PATH = os.path.join(os.path.dirname(__file__), "oracle_raw.json")


def oracle_raw() -> list[dict[str, str]]:
    with open(_PATH, encoding="utf-8") as f:
        ps = json.load(f)["prompts"]
    return [{"id": p["id"], "raw": p["raw"], "sha256": hashlib.sha256(p["raw"].encode()).hexdigest(),
             "chat_user": p["chat_user"], "chat_sha256": hashlib.sha256(p["chat_user"].encode()).hexdigest()} for p in ps]
