#!/usr/bin/env python3
"""Sync the model catalog with Hugging Face Hub popularity.

The catalog in ``data/models.yaml`` is hand-maintained. This script makes the Hub
the source of truth for *relevance*: it reads the most-downloaded GGUF and
safetensors repos, collapses quantizer/derivative repos onto their base model,
drops non-text models, and reports

  a) catalog entries matched to a Hub repo, with downloads,
  b) popular Hub models that are missing from the catalog,
  c) catalog entries with no runs and negligible Hub presence (prune candidates).

Nothing is deleted. ``--write`` only annotates entries with ``hf_downloads`` (and
fills an empty ``hf_repo`` when a canonical repo is known), preserving comments and
formatting.

Usage
-----
    python3 scripts/sync-models.py                     # human-readable report
    python3 scripts/sync-models.py --json report.json  # machine-readable report
    python3 scripts/sync-models.py --write             # annotate data/models.yaml
    python3 scripts/sync-models.py --runs runs.json    # run counts for prune candidates
    python3 scripts/sync-models.py --offline fixture.json  # recorded responses, no network

``--runs`` accepts either ``{"qwen3-8b": 123}`` or a list under ``"models"`` with
``slug``/``runs`` (or ``base_model``/``runs``) keys. That is the only input this
script cannot derive from the Hub; export it from the public aggregate view.

Only the Python standard library is used. The Hub API is public and needs no token.
``downloads`` is the Hub's 30-day download count.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator

HF_API = "https://huggingface.co/api/models"
USER_AGENT = "inferometer-catalog-sync/1.0 (+https://github.com/inferometer/inferometer)"

# --------------------------------------------------------------------------- #
# Normalisation: one key per base model, however many repos quantize/finetune it.
# --------------------------------------------------------------------------- #

# Repos from these orgs are quantizations or derivative re-releases, never the
# canonical model repo. The list is only used to decide whether a repo is a
# derivative; grouping itself is name/tag based so new quantizers still collapse.
DERIVATIVE_ORGS = {
    "unsloth",
    "huihui-ai",
    "bartowski",
    "mradermacher",
    "lmstudio-community",
    "thebloke",
    "maziyarpanahi",
    "quantfactory",
    "noctrex",
    "readyforquantum",
    "nightmedia",
    "gaunernst",
    "delta-llm",
    "cgus",
    "tensorblock",
    "mmnga",
    "second-state",
    "modelcloud",
    "redhatai",
    "featherless-ai",
    "prunaai",
    "duyntnet",
    "legraphista",
    "anthracite-org",
    "turboderp",
    "ggml-org",
    "byteshape",
    "ista-daslab",
}

# Name markers of a derivative release. Stripped before grouping and used to
# decide whether a repo's ``base_model`` tag should replace its own name.
DERIVATIVE_MARKERS = (
    "-abliterated",
    "-obliterated",
    "-uncensored",
    "-heretic",
    "-imatrix",
    "-mtp",
    "-gsq-rco",
    "-gyro",
    "-dpo",
    "-orpo",
)

# Format/quant suffixes that are never part of a model name.
FORMAT_SUFFIXES = (
    "-gguf",
    "-ggml",
    "-awq",
    "-gptq",
    "-exl2",
    "-exl3",
    "-nvfp4",
    "-fp8",
    "-fp16",
    "-bf16",
    "-int4",
    "-int8",
    "-4bit",
    "-8bit",
    "-w4a16",
    "-w8a8",
    "-mlx",
    "-mlx-4bit",
    "-mlx-8bit",
    "-mlx-6bit",
    "-bnb-4bit",
    "-1.58bit",
    "-i1",
)

# A quant token can be glued to the format suffix, e.g. ``-Q4_K_M-GGUF``.
_QUANT_SUFFIX_RE = re.compile(
    r"-(?:i?q\d+(?:[_-][a-z0-9]+)*|iq\d+_[a-z0-9]+|f16|f32|bf16|fp16|fp32)-(?:gguf|ggml)$"
)

# Non-text repos that are popular on the Hub but are not LLMs. The catalog is
# always allowed to override this list (a listed model is kept regardless).
NON_LLM_MARKERS = (
    "whisper",
    "parakeet",
    "wav2vec",
    "hubert",
    "audio",
    "yue",
    "asr",
    "tts",
    "speech",
    "voice",
    "embed",
    "reranker",
    "cross-encoder",
    "sentence-transformers",
    "clip",
    "vit-",
    "siglip",
    "dino",
    "florence",
    "blip",
    "owl",
    "detr",
    "yolo",
    "bert",
    "roberta",
    "xlm-r",
    "t5",
    "bart",
    "chronos",
    "timesfm",
    "moirai",
    "stable-diffusion",
    "sdxl",
    "flux",
    "diffusion",
    "musicgen",
    "bark",
    "tortoise",
    "vits",
    "bge-",
    "e5-",
    "gte-",
    "jina-",
    "nomic-",
    "minilm",
    "mpnet",
    "colbert",
    "splade",
)

# Legacy / test-only repos that are technically text-generation but not useful
# benchmark candidates. They are excluded from the "missing" list only.
LEGACY_MARKERS = (
    "gpt2",
    "gpt-2",
    "tiny-",
    "-tiny",
    "test-",
    "-test",
    "dummy",
    "random",
    "distilgpt2",
)

LLM_PIPELINE_TAGS = {
    "text-generation",
    "image-text-to-text",
    "any-to-any",
    "audio-text-to-text",
    "video-text-to-text",
}
NON_LLM_TAGS = {
    "automatic-speech-recognition",
    "text-to-speech",
    "text-to-audio",
    "text-to-image",
    "text-to-video",
    "image-to-video",
    "feature-extraction",
    "sentence-similarity",
    "image-classification",
    "audio-classification",
    "fill-mask",
    "token-classification",
    "zero-shot-classification",
}


def normalize_repo(repo_id: str) -> str:
    """Return the base-model key for a Hub repo id.

    ``unsloth/Qwen3.8-27B-GGUF``, ``Qwen/Qwen3.8-27B`` and
    ``huihui-ai/Huihui-Qwen3.8-27B-abliterated`` all become ``qwen3.8-27b``.
    """
    name = (repo_id or "").split("/")[-1].strip().lower()
    name = re.sub(r"\.(?:gguf|safetensors|bin|pt)$", "", name)
    name = _QUANT_SUFFIX_RE.sub("", name)
    changed = True
    while changed:
        changed = False
        for suffix in FORMAT_SUFFIXES:
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                changed = True
        for marker in DERIVATIVE_MARKERS:
            if name.endswith(marker):
                name = name[: -len(marker)]
                changed = True
    # ``meta-llama/Llama-3.1-8B-Instruct`` and
    # ``unsloth/Meta-Llama-3.1-8B-Instruct-GGUF`` share the same base key.
    if name.startswith("meta-"):
        name = name[5:]
    # Some quantizers repeat their brand in the repo name (``huihui-ai/Huihui-Qwen...``).
    for prefix in ("huihui-", "unsloth-", "bartowski-", "mradermacher-", "thebloke-", "maziyarpanahi-"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    return name


def name_key(name: str) -> str:
    """Catalog display name -> key (``Inkling 2 Mini`` -> ``inkling-2-mini``)."""
    return re.sub(r"\s+", "-", (name or "").strip().lower())


def base_model_tags(repo: dict[str, Any]) -> list[str]:
    """Repos referenced by ``base_model:*`` tags, with the relation qualifier removed.

    A quantized repo carries ``base_model:quantized:Qwen/Qwen3.8-27B``; an abliterated
    finetune carries ``base_model:Qwen/Qwen3.8-27B``. Both point at the model a reader
    would look up, which is exactly the base key we want.
    """
    out: list[str] = []
    for tag in repo.get("tags") or []:
        if not isinstance(tag, str) or not tag.startswith("base_model:"):
            continue
        value = tag.split(":", 1)[1]
        for qualifier in ("quantized:", "finetune:", "adapter:", "merge:", "quantized-"):
            if value.startswith(qualifier):
                value = value[len(qualifier) :]
                break
        value = value.strip()
        if value:
            out.append(value)
    return out


def is_derivative(repo: dict[str, Any]) -> bool:
    """True when the repo is a quantization/derivative of another model."""
    repo_id = str(repo.get("id") or "")
    org = repo_id.split("/")[0].lower()
    name = repo_id.split("/")[-1].lower()
    if org in DERIVATIVE_ORGS:
        return True
    if any(marker in name for marker in DERIVATIVE_MARKERS):
        return True
    return any(name.endswith(suffix) for suffix in FORMAT_SUFFIXES)


def is_non_llm_name(repo_id: str) -> bool:
    name = repo_id.split("/")[-1].lower()
    return any(marker in name for marker in NON_LLM_MARKERS)


def is_legacy_or_test(repo_id: str) -> bool:
    name = repo_id.split("/")[-1].lower()
    return any(marker in name for marker in LEGACY_MARKERS)


def is_text_llm(repo: dict[str, Any], catalog_keys: set[str] | None = None) -> bool:
    """True for text/multimodal LLM repos; False for ASR, TTS, embedding and vision-only repos.

    A repo whose own key or ``base_model`` tag is in the catalog is always kept, so the
    catalog can list a model this heuristic would otherwise reject.
    """
    repo_id = str(repo.get("id") or "")
    tags = {str(t).lower() for t in (repo.get("tags") or [])}
    catalog_keys = catalog_keys or set()

    # Only the repo's own name may override the filter. A derivative's base_model tag
    # must not: a TTS finetune of Qwen3-0.6B is still not a text LLM to benchmark.
    if normalize_repo(repo_id) in catalog_keys:
        return True

    if is_non_llm_name(repo_id):
        return False
    if tags & NON_LLM_TAGS:
        return False
    pipeline = str(repo.get("pipeline_tag") or "").lower()
    if pipeline in LLM_PIPELINE_TAGS:
        return True
    # Quantized repos sometimes have no pipeline_tag; the Hub still tags them
    # conversational / text-generation.
    if "text-generation" in tags or "conversational" in tags:
        return True
    return False


# --------------------------------------------------------------------------- #
# Catalog parsing (models.yaml is a flow-style YAML list; no PyYAML dependency).
# --------------------------------------------------------------------------- #


@dataclass
class CatalogModel:
    line: int
    fields: list[tuple[str, str]]  # ordered (key, raw value) pairs
    comment: str  # text after the closing brace, including leading whitespace
    prefix: str  # indentation + "- {"
    suffix: str  # "}" + comment

    def get(self, key: str) -> str | None:
        for k, v in self.fields:
            if k == key:
                return _unquote(v)
        return None

    @property
    def id(self) -> str:
        return self.get("id") or ""

    @property
    def slug(self) -> str:
        return self.get("slug") or self.id

    @property
    def name(self) -> str:
        return self.get("name") or ""

    @property
    def hf_repo(self) -> str:
        return self.get("hf_repo") or ""


_LINE_RE = re.compile(r"^(?P<prefix>\s*-\s*\{)(?P<body>.*?)(?P<suffix>\}\s*(?:#.*)?)$")


def _split_flow(body: str) -> list[str]:
    """Split a YAML flow mapping body on top-level commas (quotes respected)."""
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    escape = False
    depth = 0
    for ch in body:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if ch == "\\" and quote:
            buf.append(ch)
            escape = True
            continue
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
            buf.append(ch)
            continue
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    if "".join(buf).strip():
        parts.append("".join(buf))
    return parts


def _parse_fields(body: str) -> list[tuple[str, str]]:
    fields: list[tuple[str, str]] = []
    for part in _split_flow(body):
        key, sep, value = part.partition(":")
        if not sep:
            continue
        key = key.strip()
        value = value.strip()
        if key:
            fields.append((key, value))
    return fields


def _unquote(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def parse_catalog(text: str) -> list[CatalogModel]:
    models: list[CatalogModel] = []
    for i, line in enumerate(text.splitlines()):
        m = _LINE_RE.match(line)
        if not m:
            continue
        models.append(
            CatalogModel(
                line=i,
                fields=_parse_fields(m.group("body")),
                comment="",
                prefix=m.group("prefix"),
                suffix=m.group("suffix"),
            )
        )
    return models


def catalog_keys(models: Iterable[CatalogModel]) -> set[str]:
    keys: set[str] = set()
    for m in models:
        if m.hf_repo:
            keys.add(normalize_repo(m.hf_repo))
        if m.slug:
            keys.add(normalize_repo(m.slug))
        if m.name:
            keys.add(name_key(m.name))
    keys.discard("")
    return keys


def render_catalog_line(model: CatalogModel) -> str:
    body = ", ".join(f"{k}: {v}" for k, v in model.fields)
    return f"{model.prefix}{body}{model.suffix}"


def annotate_catalog(
    text: str,
    downloads_by_slug: dict[str, int],
    canonical_repo_by_slug: dict[str, str] | None = None,
) -> str:
    """Add/replace ``hf_downloads`` and fill an empty ``hf_repo``.

    Formatting, field order and trailing comments are preserved. Calling it twice with
    the same data is a no-op.
    """
    canonical_repo_by_slug = canonical_repo_by_slug or {}
    models = parse_catalog(text)
    by_line = {m.line: m for m in models}
    out: list[str] = []
    for i, line in enumerate(text.splitlines()):
        model = by_line.get(i)
        if model is None:
            out.append(line)
            continue
        slug = model.slug
        downloads = downloads_by_slug.get(slug)
        if downloads is not None:
            model.fields = _set_field(model.fields, "hf_downloads", str(int(downloads)))
        repo = canonical_repo_by_slug.get(slug)
        if repo and not model.hf_repo:
            model.fields = _set_field(model.fields, "hf_repo", json.dumps(repo))
        out.append(render_catalog_line(model))
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def _set_field(fields: list[tuple[str, str]], key: str, value: str) -> list[tuple[str, str]]:
    for i, (k, _) in enumerate(fields):
        if k == key:
            fields[i] = (k, value)
            return fields
    fields.append((key, value))
    return fields


# --------------------------------------------------------------------------- #
# Fetching and aggregation.
# --------------------------------------------------------------------------- #


def fetch_json(url: str, timeout: float = 30.0, retries: int = 3) -> Any:
    last: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 401, 403):
                raise
            last = exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = exc
        time.sleep(1.5 * (attempt + 1))
    assert last is not None
    raise last


def _next_link(header: str | None) -> str | None:
    if not header:
        return None
    for part in header.split(","):
        m = re.search(r'<([^>]+)>\s*;\s*rel="?next"?', part)
        if m:
            return m.group(1)
    return None


def fetch_popular(kind: str, pages: int, per_page: int, timeout: float = 30.0) -> list[dict[str, Any]]:
    """Fetch ``kind`` (gguf or safetensors) repos, most downloaded first, following cursor links."""
    if per_page < 1 or per_page > 1000:
        raise ValueError("per_page must be between 1 and 1000")
    query = urllib.parse.urlencode(
        {"filter": kind, "sort": "downloads", "direction": -1, "limit": per_page}
    )
    url: str | None = f"{HF_API}?{query}"
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for _ in range(max(pages, 0)):
        if not url:
            break
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            batch = json.load(resp)
            url = _next_link(resp.headers.get("Link"))
        if not isinstance(batch, list):
            break
        for repo in batch:
            rid = repo.get("id")
            if rid and rid not in seen:
                seen.add(rid)
                out.append(repo)
    return out


def lookup_repo(repo_id: str, timeout: float = 30.0) -> dict[str, Any] | None:
    """Fetch one repo's metadata, or None when it is missing/gated."""
    try:
        data = fetch_json(f"{HF_API}/{urllib.parse.quote(repo_id, safe='/')}", timeout=timeout)
    except urllib.error.HTTPError:
        return None
    return data if isinstance(data, dict) and data.get("id") else None


def search_repo(name: str, timeout: float = 30.0, limit: int = 20) -> list[dict[str, Any]]:
    """Search the Hub by model name (used to resolve a catalog entry with no hf_repo)."""
    query = urllib.parse.urlencode({"search": name, "sort": "downloads", "direction": -1, "limit": limit})
    try:
        data = fetch_json(f"{HF_API}?{query}", timeout=timeout)
    except urllib.error.HTTPError:
        return []
    return data if isinstance(data, list) else []


@dataclass
class BaseAggregate:
    key: str
    downloads: int = 0
    likes: int = 0
    repos: list[dict[str, Any]] = field(default_factory=list)
    seen: set[str] = field(default_factory=set, repr=False)

    def add(self, repo: dict[str, Any]) -> None:
        """Add a repo once; a repo reached by both the popularity pass and a lookup must not count twice."""
        repo_id = str(repo.get("id") or "")
        if repo_id and repo_id in self.seen:
            return
        if repo_id:
            self.seen.add(repo_id)
        self.downloads += int(repo.get("downloads") or 0)
        self.likes += int(repo.get("likes") or 0)
        self.repos.append(repo)

    @property
    def top_repo(self) -> str:
        return max(self.repos, key=lambda r: int(r.get("downloads") or 0))["id"] if self.repos else ""

    @property
    def canonical_repo(self) -> str | None:
        """The most-downloaded repo that is not a quantization/derivative, if any."""
        canonical = [r for r in self.repos if not is_derivative(r) and not is_non_llm_name(str(r.get("id") or ""))]
        if not canonical:
            return None
        return max(canonical, key=lambda r: int(r.get("downloads") or 0))["id"]


def aggregate_repos(
    repos: Iterable[dict[str, Any]],
    catalog_keys: set[str] | None = None,
    include_non_llm: bool = False,
) -> dict[str, BaseAggregate]:
    """Group repos by base model and sum downloads/likes.

    Quantizer and derivative repos are folded onto the base named by their
    ``base_model`` tag (or, without a tag, by their normalised name). A repo listed
    in the catalog is never filtered out by the text-LLM heuristic.
    """
    groups: dict[str, BaseAggregate] = {}
    seen: set[str] = set()
    for repo in repos:
        repo_id = str(repo.get("id") or "")
        if not repo_id or repo_id in seen:
            continue
        seen.add(repo_id)
        if not include_non_llm and not is_text_llm(repo, catalog_keys):
            continue
        tags = base_model_tags(repo)
        if is_derivative(repo) and tags:
            key = normalize_repo(tags[0])
        else:
            key = normalize_repo(repo_id)
        if not key:
            continue
        groups.setdefault(key, BaseAggregate(key=key)).add(repo)
    return groups


def match_catalog(
    models: Iterable[CatalogModel], groups: dict[str, BaseAggregate]
) -> dict[str, BaseAggregate | None]:
    """Match each catalog entry to the union of aggregates under its aliases.

    The hf_repo, slug and display name can normalise to different keys (``llama-3.1-8b``
    vs ``llama-3.1-8b-instruct``). They describe the same catalog entry, so their
    downloads are summed; a repo belongs to exactly one key, so this cannot double count.
    """
    out: dict[str, BaseAggregate | None] = {}
    for model in models:
        candidates: list[str] = []
        if model.hf_repo:
            candidates.append(normalize_repo(model.hf_repo))
        candidates.append(normalize_repo(model.slug))
        candidates.append(name_key(model.name))
        matches = [groups[c] for c in dict.fromkeys(candidates) if c in groups]
        if not matches:
            out[model.slug] = None
            continue
        combined = BaseAggregate(key=model.slug)
        for group in matches:
            for repo in group.repos:
                combined.add(repo)
        out[model.slug] = combined
    return out


def resolve_catalog_repos(
    models: Iterable[CatalogModel],
    groups: dict[str, BaseAggregate],
    timeout: float = 30.0,
) -> dict[str, str]:
    """Find the canonical Hub repo for catalog entries with no match or no hf_repo.

    Direct lookups cover a known ``hf_repo`` outside the popularity window; a name
    search resolves an entry whose ``hf_repo`` is empty. Returns slug -> repo id for
    repos that look canonical (no quant/derivative markers).
    """
    resolved: dict[str, str] = {}
    for model in models:
        if model.slug in resolved:
            continue
        candidates: list[dict[str, Any]] = []
        if model.hf_repo:
            repo = lookup_repo(model.hf_repo, timeout=timeout)
            if repo:
                candidates.append(repo)
        else:
            candidates.extend(search_repo(model.name or model.slug, timeout=timeout))
        keys = {normalize_repo(model.slug), name_key(model.name)}
        if model.hf_repo:
            keys.add(normalize_repo(model.hf_repo))
        for repo in candidates:
            repo_id = str(repo.get("id") or "")
            if not repo_id or normalize_repo(repo_id) not in keys:
                continue
            if is_derivative(repo) or is_non_llm_name(repo_id):
                continue
            if not is_text_llm(repo, keys):
                continue
            resolved[model.slug] = repo_id
            # Attach the canonical repo to the group the catalog entry already matches,
            # not to a new alias key, so its downloads are part of the entry's total.
            already = any(
                any(str(r.get("id") or "") == repo_id for r in groups[k].repos)
                for k in keys
                if k in groups
            )
            if not already:
                existing = [groups[k] for k in keys if k in groups]
                target = max(existing, key=lambda g: g.downloads).key if existing else normalize_repo(repo_id)
                groups.setdefault(target, BaseAggregate(key=target)).add(repo)
            break
    return resolved


# --------------------------------------------------------------------------- #
# Report.
# --------------------------------------------------------------------------- #


def load_runs(path: str | None) -> dict[str, int] | None:
    """Load slug -> run count from a small JSON export, or None when not supplied."""
    if not path:
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    runs: dict[str, int] = {}
    if isinstance(data, dict) and isinstance(data.get("models"), list):
        data = data["models"]
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, (int, float)):
                runs[str(key)] = int(value)
            elif isinstance(value, dict):
                n = value.get("runs")
                if isinstance(n, (int, float)):
                    runs[str(key)] = int(n)
        return runs
    if isinstance(data, list):
        for row in data:
            if not isinstance(row, dict):
                continue
            key = row.get("slug") or row.get("base_model") or row.get("model")
            n = row.get("runs")
            if key and isinstance(n, (int, float)):
                runs[str(key)] = int(n)
        return runs
    raise ValueError(f"{path}: expected a JSON object or list")


def build_report(
    models: list[CatalogModel],
    groups: dict[str, BaseAggregate],
    runs: dict[str, int] | None = None,
    min_downloads: int = 100_000,
    missing_limit: int = 25,
    resolved_repos: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Assemble the three lists a maintainer decides on."""
    resolved_repos = resolved_repos or {}
    matched = match_catalog(models, groups)
    covered = catalog_keys(models)

    catalog_rows: list[dict[str, Any]] = []
    for model in models:
        agg = matched.get(model.slug)
        # An export may list only models with runs; absence then means zero, not unknown.
        runs_n = runs.get(model.slug, 0) if runs is not None else None
        catalog_rows.append(
            {
                "slug": model.slug,
                "name": model.name,
                "hf_repo": resolved_repos.get(model.slug) or model.hf_repo or None,
                "hf_downloads": agg.downloads if agg else None,
                "hf_likes": agg.likes if agg else None,
                "hf_repos": [r["id"] for r in agg.repos] if agg else [],
                "runs": runs_n,
            }
        )

    missing = [
        {
            "key": key,
            "downloads": agg.downloads,
            "likes": agg.likes,
            "repos": [r["id"] for r in agg.repos],
        }
        for key, agg in groups.items()
        if key not in covered and not is_legacy_or_test(agg.top_repo)
    ]
    missing.sort(key=lambda row: (-row["downloads"], row["key"]))

    prune: list[dict[str, Any]] = []
    for row in catalog_rows:
        if row["runs"] not in (None, 0):
            continue
        downloads = row["hf_downloads"]
        if downloads is not None and downloads >= min_downloads:
            continue
        prune.append(row)
    prune.sort(key=lambda row: (row["hf_downloads"] is not None, row["hf_downloads"] or 0, row["slug"]))

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "base_models": len(groups),
            "catalog_entries": len(models),
            "runs_provided": runs is not None,
        },
        "catalog": catalog_rows,
        "missing": missing[:missing_limit],
        "missing_total": len(missing),
        "prune": prune,
        "prune_threshold_downloads": min_downloads,
    }


def _fmt_downloads(n: int | None) -> str:
    if n is None:
        return "—"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}k"
    return str(n)


def render_markdown(report: dict[str, Any], top_repos: int = 3) -> str:
    src = report["source"]
    lines: list[str] = []
    lines.append("# Hugging Face popularity report")
    lines.append("")
    lines.append(f"Generated {report['generated_at']} from the Hub's 30-day download counts.")
    lines.append(
        f"{src['base_models']} base models after dedupe · {src['catalog_entries']} catalog entries · "
        + ("run counts supplied" if src["runs_provided"] else "run counts not supplied (prune list is Hub-only)")
    )
    lines.append("")

    lines.append("## (a) Catalog entries matched to the Hub")
    lines.append("")
    lines.append("| Model | HF downloads | Likes | Repos |")
    lines.append("| --- | ---: | ---: | --- |")
    for row in sorted(report["catalog"], key=lambda r: -(r["hf_downloads"] or 0)):
        repos = row["hf_repos"]
        shown = ", ".join(f"`{r}`" for r in repos[:top_repos])
        more = f" +{len(repos) - top_repos}" if len(repos) > top_repos else ""
        lines.append(
            f"| {row['name']} (`{row['slug']}`) | {_fmt_downloads(row['hf_downloads'])} | "
            f"{_fmt_downloads(row['hf_likes'])} | {shown or '—'}{more} |"
        )
    lines.append("")

    lines.append(f"## (b) Popular on the Hub, missing from the catalog (top {len(report['missing'])} of {report['missing_total']})")
    lines.append("")
    lines.append("| Base model | HF downloads | Example repos |")
    lines.append("| --- | ---: | --- |")
    for row in report["missing"]:
        shown = ", ".join(f"`{r}`" for r in row["repos"][:top_repos])
        more = f" +{len(row['repos']) - top_repos}" if len(row["repos"]) > top_repos else ""
        lines.append(f"| `{row['key']}` | {_fmt_downloads(row['downloads'])} | {shown}{more} |")
    lines.append("")

    lines.append(
        f"## (c) Prune candidates: no runs and fewer than {_fmt_downloads(report['prune_threshold_downloads'])} HF downloads"
    )
    lines.append("")
    if not report["prune"]:
        lines.append("None. Every catalog entry either has runs or real Hub interest.")
    else:
        if not src["runs_provided"]:
            lines.append("Run counts were not supplied; this list is the Hub-presence half of the test only.")
            lines.append("")
        lines.append("| Model | Runs | HF downloads | hf_repo |")
        lines.append("| --- | ---: | ---: | --- |")
        for row in report["prune"]:
            runs = "unknown" if row["runs"] is None else str(row["runs"])
            lines.append(
                f"| {row['name']} (`{row['slug']}`) | {runs} | {_fmt_downloads(row['hf_downloads'])} | "
                f"{row['hf_repo'] or '—'} |"
            )
    lines.append("")
    lines.append("Nothing is deleted by this script. Delete entries only after a maintainer approves the list above.")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# CLI.
# --------------------------------------------------------------------------- #


def default_catalog_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "data", "models.yaml")


def load_offline(path: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Load a recorded fixture: ``{"gguf": [...], "safetensors": [...], "lookups": {...}, "search": {...}}``."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    repos: list[dict[str, Any]] = []
    for key in ("gguf", "safetensors"):
        value = data.get(key) or []
        if not isinstance(value, list):
            raise ValueError(f"{path}: {key} must be a list")
        repos.extend(value)
    lookups = data.get("lookups") or {}
    search = data.get("search") or {}
    if not isinstance(lookups, dict) or not isinstance(search, dict):
        raise ValueError(f"{path}: lookups/search must be objects")
    return repos, lookups, search


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync data/models.yaml with Hugging Face Hub popularity.")
    parser.add_argument("--catalog", default=default_catalog_path(), help="path to models.yaml")
    parser.add_argument("--pages", type=int, default=3, help="pages per format (default 3)")
    parser.add_argument("--per-page", type=int, default=1000, help="repos per page, max 1000 (default 1000)")
    parser.add_argument("--min-downloads", type=int, default=100_000, help="prune threshold (default 100000; raise it to focus on the legacy tail)")
    parser.add_argument("--missing-limit", type=int, default=25, help="missing models to print (default 25)")
    parser.add_argument("--runs", help="JSON slug -> run count (export of the public aggregate view)")
    parser.add_argument("--json", dest="json_path", help="write the machine-readable report here")
    parser.add_argument("--write", action="store_true", help="annotate the catalog in place")
    parser.add_argument("--offline", help="recorded responses instead of the network")
    parser.add_argument("--no-resolve", action="store_true", help="skip per-repo lookups/search")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds (default 30)")
    args = parser.parse_args(argv)

    with open(args.catalog, encoding="utf-8") as fh:
        catalog_text = fh.read()
    models = parse_catalog(catalog_text)
    if not models:
        print(f"{args.catalog}: no model entries found", file=sys.stderr)
        return 1
    keys = catalog_keys(models)

    resolved: dict[str, str] = {}
    if args.offline:
        repos, lookups, searches = load_offline(args.offline)
        groups = aggregate_repos(repos, keys)
        if not args.no_resolve:
            for model in models:
                repo = lookups.get(model.slug)
                if repo:
                    resolved[model.slug] = str(repo.get("id") or "")
                    groups.setdefault(normalize_repo(repo["id"]), BaseAggregate(key=normalize_repo(repo["id"]))).add(repo)
                elif not model.hf_repo:
                    for candidate in searches.get(model.slug) or []:
                        if normalize_repo(str(candidate.get("id") or "")) in {normalize_repo(model.slug), name_key(model.name)}:
                            resolved[model.slug] = str(candidate.get("id") or "")
                            groups.setdefault(normalize_repo(candidate["id"]), BaseAggregate(key=normalize_repo(candidate["id"]))).add(candidate)
                            break
    else:
        repos = []
        for kind in ("gguf", "safetensors"):
            repos.extend(fetch_popular(kind, args.pages, args.per_page, timeout=args.timeout))
        groups = aggregate_repos(repos, keys)
        if not args.no_resolve:
            resolved = resolve_catalog_repos(models, groups, timeout=args.timeout)

    runs = load_runs(args.runs)
    report = build_report(
        models,
        groups,
        runs=runs,
        min_downloads=args.min_downloads,
        missing_limit=args.missing_limit,
        resolved_repos=resolved,
    )
    report["source"]["fetched_repos"] = len(repos)

    print(render_markdown(report))

    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
            fh.write("\n")

    if args.write:
        downloads = {row["slug"]: row["hf_downloads"] for row in report["catalog"] if row["hf_downloads"] is not None}
        canonical = {
            row["slug"]: row["hf_repo"]
            for row in report["catalog"]
            if row["hf_repo"] and row["hf_repo"] != next((m.hf_repo for m in models if m.slug == row["slug"]), "")
        }
        updated = annotate_catalog(catalog_text, downloads, canonical)
        if updated != catalog_text:
            with open(args.catalog, "w", encoding="utf-8") as fh:
                fh.write(updated)
            print(f"updated {args.catalog}", file=sys.stderr)
        else:
            print(f"{args.catalog} already up to date", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
