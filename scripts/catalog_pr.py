#!/usr/bin/env python3
"""Turn a ``sync-models.py --json`` report into a reviewable catalog-sync pull request.

The discovery script (``scripts/sync-models.py``) decides what is popular on the
Hugging Face Hub. This script owns the *process* around it:

  * which missing models become proposed ``data/models.yaml`` entries,
  * whether the catalog would change at all (the review gate),
  * the pull-request body: additions with HF downloads, the full missing list,
    and prune candidates with their run counts and download numbers.

Nothing is deleted here. Prune candidates are listed in the PR body for a human
to decide on; the workflow never removes a catalog entry and never merges.

Usage
-----
    python3 scripts/catalog_pr.py --report report.json --body-out body.md
    python3 scripts/catalog_pr.py --report report.json --apply
    python3 scripts/catalog_pr.py --report report.json --plan-out plan.json

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from typing import Any, Iterable

SLUG_RE = re.compile(r"^[a-z0-9]+(?:[.-][a-z0-9]+)*$")
MODEL_LINE_RE = re.compile(r"^\s*-\s*\{")
ID_RE = re.compile(r"""(?:^|[,{]\s*)(?:id|slug)\s*:\s*["']([^"']+)["']""")

# Orgs that publish quantizations / derivative re-releases rather than the model.
QUANT_ORGS = {
    "unsloth", "bartowski", "mradermacher", "lmstudio-community", "thebloke",
    "maziyarpanahi", "quantfactory", "noctrex", "readyforquantum", "nightmedia",
    "gaunernst", "delta-llm", "cgus", "tensorblock", "mmnga", "second-state",
    "modelcloud", "redhatai", "featherless-ai", "prunaai", "duyntnet",
    "legraphista", "anthracite-org", "turboderp", "ggml-org", "byteshape",
}
QUANT_SUFFIXES = (
    "-gguf", "-ggml", "-awq", "-gptq", "-exl2", "-exl3", "-nvfp4", "-fp8",
    "-fp16", "-bf16", "-int4", "-int8", "-4bit", "-8bit", "-w4a16", "-w8a8",
    "-mlx", "-mlx-4bit", "-mlx-8bit", "-mlx-6bit", "-bnb-4bit", "-1.58bit",
    "-imatrix", "-abliterated", "-uncensored", "-heretic",
)
FAMILY_NAMES = {
    "qwen": "Qwen",
    "llama": "Llama",
    "gemma": "Gemma",
    "mistral": "Mistral",
    "mixtral": "Mistral",
    "devstral": "Mistral",
    "ministral": "Mistral",
    "deepseek": "DeepSeek",
    "phi": "Phi",
    "glm": "GLM",
    "smollm": "SmolLM",
    "gpt": "gpt-oss",
    "gptoss": "gpt-oss",
    "ornith": "Ornith",
    "inkling": "Inkling",
    "bonsai": "Bonsai",
    "granite": "Granite",
    "command": "Cohere",
}


@dataclass(frozen=True)
class Addition:
    """One proposed ``data/models.yaml`` entry."""

    slug: str
    name: str
    family: str
    hf_repo: str
    hf_downloads: int | None
    repos: tuple[str, ...]
    key: str

    def yaml_line(self) -> str:
        return (
            '  - {id: %(slug)s, slug: %(slug)s, name: %(name)s, family: %(family)s, arch: "", '
            "params_total: null, params_active: null, is_moe: false, experts_total: null, "
            "experts_active: null, hf_repo: %(repo)s, hf_downloads: %(downloads)s, refpack_version: null}  "
            "# catalog-sync: %(dl_text)s HF downloads/30d; verify family/arch/params"
        ) % {
            "slug": _q(self.slug),
            "name": _q(self.name),
            "family": _q(self.family),
            "repo": _q(self.hf_repo),
            "downloads": "null" if self.hf_downloads is None else str(int(self.hf_downloads)),
            "dl_text": _fmt_downloads(self.hf_downloads),
        }


def _q(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _fmt_downloads(n: int | None) -> str:
    if n is None:
        return "—"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}k"
    return str(n)


def _slugify(key: str) -> str:
    slug = re.sub(r"[^a-z0-9.]+", "-", (key or "").strip().lower())
    slug = re.sub(r"-{2,}", "-", slug).strip("-.")
    return slug


def _repo_name(repo: str) -> str:
    return (repo or "").split("/")[-1]


def _clean_display_name(repo: str, key: str) -> str:
    """A readable name from the most canonical repo, falling back to the base key."""
    name = _repo_name(repo)
    if not name:
        return key
    low = name.lower()
    for suffix in QUANT_SUFFIXES:
        if low.endswith(suffix):
            name = name[: -len(suffix)]
            low = name.lower()
    # Drop a quant token glued to the name (``Qwen3-8B-Q4_K_M``).
    name = re.sub(r"-(?:i?q\d+(?:[_-][a-z0-9]+)*|f16|f32|bf16|fp16|fp32)$", "", name, flags=re.I)
    name = name.replace("_", "-").strip("-")
    return name or key


def _canonical_repo(repos: Iterable[str]) -> str:
    """The first repo that is not a quantizer/derivative, or "" when every repo is one."""
    for repo in (r for r in repos if r):
        org, _, name = repo.partition("/")
        if org.lower() in QUANT_ORGS:
            continue
        if any(name.lower().endswith(s) for s in QUANT_SUFFIXES):
            continue
        return repo
    return ""


def _family_for(name: str, repo: str, key: str) -> str:
    """Best-effort family. The PR is reviewed, so an unknown family is a hint, not a fact."""
    head = re.split(r"[\d._-]", name or key, maxsplit=1)[0].strip().lower()
    if head in FAMILY_NAMES:
        return FAMILY_NAMES[head]
    if head:
        return head[:1].upper() + head[1:]
    org = (repo or "").split("/")[0]
    return org[:1].upper() + org[1:] if org else "Unknown"


def existing_slugs(catalog_text: str) -> set[str]:
    """Every id/slug already in ``models.yaml`` (the file is a flow-style list)."""
    out: set[str] = set()
    for line in catalog_text.splitlines():
        if MODEL_LINE_RE.match(line):
            out.update(ID_RE.findall(line))
    return out


def propose_additions(report: dict[str, Any], catalog_text: str, limit: int = 25) -> list[Addition]:
    """Missing Hub models that are not in the catalog yet, highest downloads first."""
    known = existing_slugs(catalog_text)
    out: list[Addition] = []
    for row in report.get("missing") or []:
        if len(out) >= max(limit, 0):
            break
        key = str(row.get("key") or "").strip()
        slug = _slugify(key)
        if not slug or not SLUG_RE.match(slug) or slug in known:
            continue
        repos = tuple(str(r) for r in (row.get("repos") or []) if r)
        repo = _canonical_repo(repos)
        name = _clean_display_name(repo or (repos[0] if repos else ""), key)
        downloads = row.get("downloads")
        out.append(
            Addition(
                slug=slug,
                name=name,
                family=_family_for(name, repo or (repos[0] if repos else ""), key),
                hf_repo=repo,
                hf_downloads=int(downloads) if isinstance(downloads, (int, float)) else None,
                repos=repos,
                key=key,
            )
        )
        known.add(slug)
    return out


def insert_additions(catalog_text: str, additions: Iterable[Addition]) -> str:
    """Append entries after the last model line, skipping ones already present."""
    known = existing_slugs(catalog_text)
    lines = catalog_text.splitlines()
    last = -1
    for i, line in enumerate(lines):
        if MODEL_LINE_RE.match(line):
            last = i
    if last < 0:
        raise ValueError("catalog has no model entries (expected a 'models:' list of '- {...}' lines)")
    new_lines = [a.yaml_line() for a in additions if a.slug not in known]
    if not new_lines:
        return catalog_text
    lines[last + 1 : last + 1] = new_lines
    return "\n".join(lines) + ("\n" if catalog_text.endswith("\n") else "")


def _cell(value: Any) -> str:
    return str(value if value not in (None, "") else "—").replace("|", "\\|")


def _repo_cell(repos: Iterable[str], shown: int = 3) -> str:
    repos = [r for r in repos if r]
    if not repos:
        return "—"
    text = ", ".join(f"`{r}`" for r in repos[:shown])
    if len(repos) > shown:
        text += f" +{len(repos) - shown}"
    return text


def render_pr_body(
    report: dict[str, Any],
    additions: list[Addition],
    *,
    applied: bool = False,
    limit: int = 25,
    run_url: str = "",
) -> str:
    """The reviewable PR body: additions, everything missing, prune candidates."""
    src = report.get("source") or {}
    runs_supplied = bool(src.get("runs_provided"))
    generated = report.get("generated_at") or "unknown time"
    lines: list[str] = []
    lines.append("## Catalog sync")
    lines.append("")
    lines.append(
        f"Generated from the Hugging Face Hub's 30-day download counts at **{generated}**. "
        f"{src.get('base_models', '?')} base models after dedupe · {src.get('catalog_entries', '?')} catalog entries · "
        + ("run counts supplied" if runs_supplied else "run counts **not** supplied (prune list is Hub-only)")
        + "."
    )
    if run_url:
        lines.append("")
        lines.append(f"Workflow run: {run_url}")
    lines.append("")
    lines.append("This PR is opened by the weekly `catalog-sync` workflow. It is **never auto-merged** and it **never deletes** a catalog entry.")
    lines.append("")

    lines.append(f"### Proposed additions ({len(additions)} of the missing list, limit {limit})")
    lines.append("")
    if not additions:
        lines.append("None. Every popular model the Hub reports is already in `data/models.yaml`.")
    else:
        lines.append("| Model | Slug | HF downloads | HF repo | Other repos |")
        lines.append("| --- | --- | ---: | --- | --- |")
        for a in additions:
            lines.append(
                f"| {_cell(a.name)} | `{a.slug}` | {_fmt_downloads(a.hf_downloads)} | "
                f"{_cell(a.hf_repo)} | {_repo_cell(a.repos)} |"
            )
        lines.append("")
        lines.append(
            ("These entries were appended to `data/models.yaml` by this PR. " if applied else "These entries are proposed for `data/models.yaml`. ")
            + "Family, architecture and parameter counts are deliberately left for a reviewer: the Hub download count is the only fact here. "
            + "`hf_downloads` is the 30-day total summed over every repo that collapses onto the base model."
        )
    lines.append("")

    missing = report.get("missing") or []
    lines.append(f"### Popular on the Hub, missing from the catalog (top {len(missing)} of {report.get('missing_total', len(missing))})")
    lines.append("")
    if not missing:
        lines.append("None.")
    else:
        lines.append("| Base model | HF downloads | Example repos |")
        lines.append("| --- | ---: | --- |")
        for row in missing:
            lines.append(
                f"| `{_cell(row.get('key'))}` | {_fmt_downloads(row.get('downloads'))} | "
                f"{_repo_cell(row.get('repos') or [])} |"
            )
    lines.append("")

    prune = report.get("prune") or []
    threshold = report.get("prune_threshold_downloads")
    lines.append(f"### Prune candidates (listed only; nothing is deleted)")
    lines.append("")
    lines.append(
        "Entries with no measured runs and fewer than "
        f"{_fmt_downloads(threshold) if isinstance(threshold, (int, float)) else 'the threshold'} "
        "HF downloads. A maintainer decides whether to remove them in a separate, hand-made change."
    )
    lines.append("")
    if not prune:
        lines.append("None. Every catalog entry either has runs or real Hub interest.")
    else:
        if not runs_supplied:
            lines.append("> Run counts were not supplied for this run, so the list is the Hub-presence half of the test only.")
            lines.append("")
        lines.append("| Model | Slug | Runs | HF downloads | hf_repo |")
        lines.append("| --- | --- | ---: | ---: | --- |")
        for row in prune:
            runs = "unknown" if row.get("runs") is None else str(row.get("runs"))
            lines.append(
                f"| {_cell(row.get('name'))} | `{_cell(row.get('slug'))}` | {runs} | "
                f"{_fmt_downloads(row.get('hf_downloads'))} | {_cell(row.get('hf_repo'))} |"
            )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("Review checklist: confirm each proposed entry's family/architecture/parameter count before merging; leave prune candidates for a separate change.")
    return "\n".join(lines) + "\n"


def build_plan(report: dict[str, Any], catalog_text: str, limit: int = 25, applied: bool = False, run_url: str = "") -> dict[str, Any]:
    additions = propose_additions(report, catalog_text, limit=limit)
    body = render_pr_body(report, additions, applied=applied, limit=limit, run_url=run_url)
    return {
        "changed": bool(additions),
        "additions": [a.__dict__ for a in additions],
        "additions_count": len(additions),
        "prune_count": len(report.get("prune") or []),
        "missing_count": len(report.get("missing") or []),
        "body": body,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Turn a sync-models.py report into a catalog-sync PR body and catalog additions.")
    p.add_argument("--report", required=True, help="JSON written by scripts/sync-models.py --json")
    p.add_argument("--catalog", default="data/models.yaml", help="path to models.yaml (default data/models.yaml)")
    p.add_argument("--limit", type=int, default=25, help="maximum proposed additions (default 25)")
    p.add_argument("--apply", action="store_true", help="append the proposed entries to the catalog")
    p.add_argument("--body-out", help="write the PR body here")
    p.add_argument("--plan-out", help="write a JSON plan here (changed, counts)")
    p.add_argument("--run-url", default="", help="workflow run URL to mention in the body")
    args = p.parse_args(argv)

    with open(args.report, encoding="utf-8") as fh:
        report = json.load(fh)
    with open(args.catalog, encoding="utf-8") as fh:
        catalog_text = fh.read()

    plan = build_plan(report, catalog_text, limit=args.limit, applied=args.apply, run_url=args.run_url)

    if args.apply:
        updated = insert_additions(catalog_text, propose_additions(report, catalog_text, limit=args.limit))
        if updated != catalog_text:
            with open(args.catalog, "w", encoding="utf-8") as fh:
                fh.write(updated)
            print(f"appended {plan['additions_count']} model(s) to {args.catalog}", file=sys.stderr)
        else:
            print(f"{args.catalog} already up to date", file=sys.stderr)

    if args.body_out:
        with open(args.body_out, "w", encoding="utf-8") as fh:
            fh.write(plan["body"])
    if args.plan_out:
        with open(args.plan_out, "w", encoding="utf-8") as fh:
            json.dump({k: v for k, v in plan.items() if k != "body"}, fh, indent=2, sort_keys=True)
            fh.write("\n")

    print(plan["body"], end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
