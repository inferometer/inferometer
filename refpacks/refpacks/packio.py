"""Pack (de)serialization, content hash and file hash. Mirrors client/internal/kld/pack.go."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import zstandard

from . import FORMAT_VERSION


def content_hash(pack: dict[str, Any], chat: bool = False) -> str:
    """sha256 over, per prompt: id NUL, then per position decimal(id) NUL piece NUL; newline per prompt.
    chat=True hashes the chat reference block instead (the Go client only reads/verifies the raw one)."""
    h = hashlib.sha256()
    for p in (pack["chat"]["prompts"] if chat else pack["prompts"]):
        h.update(p["id"].encode() + b"\0")
        for pos in p["positions"]:
            h.update(str(pos["id"]).encode() + b"\0" + pos["t"].encode() + b"\0")
        h.update(b"\n")
    return h.hexdigest()


def dumps(pack: dict[str, Any]) -> bytes:
    pack = dict(pack)
    pack["content_sha256"] = content_hash(pack)
    if pack.get("chat"):
        pack["chat"] = dict(pack["chat"], content_sha256=content_hash(pack, chat=True))
    return json.dumps(pack, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def write(pack: dict[str, Any], path: str, level: int = 19) -> str:
    """Write zstd-compressed JSON; returns the sha256 of the file bytes (the manifest hash)."""
    raw = dumps(pack)
    blob = zstandard.ZstdCompressor(level=level).compress(raw)
    with open(path, "wb") as f:
        f.write(blob)
    return hashlib.sha256(blob).hexdigest()


def read(path: str) -> dict[str, Any]:
    with open(path, "rb") as f:
        blob = f.read()
    if blob[:4] == b"\x28\xb5\x2f\xfd":
        blob = zstandard.ZstdDecompressor().decompressobj().decompress(blob)
    pack = json.loads(blob)
    if pack.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported format_version {pack.get('format_version')}")
    want = pack.get("content_sha256")
    if want and want != content_hash(pack):
        raise ValueError("content_sha256 mismatch (corrupt pack)")
    if pack.get("chat") and pack["chat"].get("content_sha256") not in (None, content_hash(pack, chat=True)):
        raise ValueError("chat.content_sha256 mismatch (corrupt pack)")
    return pack


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
