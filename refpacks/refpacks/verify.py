"""Compare two packs (BENCHMARK_SPEC 7.4 contributor check) and inspect one."""
from __future__ import annotations

import math
from typing import Any


def _probs(top):
    return {t: math.exp(lp) for t, lp in top}


def trunc_kl(ref_top, test_top) -> float:
    """Same truncated KL as client/internal/kld/kl.go (union of top-k + remainder bucket)."""
    p, q = _probs(ref_top), _probs(test_top)
    for d in (p, q):
        s = sum(d.values())
        if s > 1:
            for k in d:
                d[k] /= s
    rp, rq = max(0.0, 1 - sum(p.values())), max(0.0, 1 - sum(q.values()))
    union = set(p) | set(q)
    mp, mq = sum(1 for k in union if k not in p), sum(1 for k in union if k not in q)
    fp = min(min(p.values()), rp / mp) if mp else 0.0
    fq = min(min(q.values()), rq / mq) if mq else 0.0
    restp, restq = max(0.0, rp - mp * fp), max(0.0, rq - mq * fq)
    kl = 0.0
    for k in union:
        a, b = p.get(k, fp), q.get(k, fq)
        if a > 0:
            kl += a * math.log(a / max(b, 1e-12))
    if restp > 0:
        kl += restp * math.log(restp / max(restq, 1e-12))
    return max(0.0, kl)


def compare(a: dict[str, Any], b: dict[str, Any], only_prompts: list[str] | None = None) -> dict[str, Any]:
    """Position-wise comparison over the shared token prefix of each prompt.

    The first position with different tokens is still compared: both packs predicted it from the same
    context. The positions after it are not. Prompts that differ are listed in `diverged_prompts`.
    """
    bm = {p["id"]: p for p in b["prompts"]}
    klds: list[float] = []
    same_top1 = n = total = 0
    diverged = []
    ident = 0
    for pa in a["prompts"]:
        if only_prompts and pa["id"] not in only_prompts:
            continue
        pb = bm.get(pa["id"])
        if pb is None:
            continue
        ok = len(pa["positions"]) == len(pb["positions"])
        diverged_here = False
        for x, y in zip(pa["positions"], pb["positions"]):
            total += 1
            if x["id"] == y["id"]:
                same_top1 += 1
            else:
                ok = False
            if not diverged_here:  # KLD only while both were conditioned on the same context
                n += 1
                klds.append(trunc_kl(x["top"], y["top"]))
            if x["id"] != y["id"]:
                diverged_here = True
        if not ok:
            diverged.append(pa["id"])
        else:
            ident += 1
    mean = sum(klds) / len(klds) if klds else float("nan")
    return {
        "positions": n,
        "top1_identical_rate": same_top1 / total if total else 0.0,  # index-aligned greedy tokens
        "prompts_identical": ident,
        "diverged_prompts": diverged,
        "kld_mean": mean,
        "kld_max": max(klds) if klds else float("nan"),
    }


def passes(res: dict[str, Any], kld_tol: float = 1e-3) -> bool:
    """SPEC 7.4: every continuation identical (top-1 identical) and mean KLD < 1e-3."""
    return not res["diverged_prompts"] and res["positions"] > 0 and res["kld_mean"] < kld_tol


def inspect(pack: dict[str, Any]) -> str:
    lines = [f"pack            {pack['pack']}", f"base model      {pack['base_model']}",
             f"engine          {pack['reference_engine']} (transformers {pack['transformers_version']}, torch {pack['torch_version']})",
             f"tokenizer       {pack['tokenizer_id']}", f"created         {pack['created_at']}",
             f"top_k / max_new {pack['top_k']} / {pack['max_new_tokens']}", f"content sha256  {pack['content_sha256']}",
             f"build           {pack.get('build')}", "prompts:"]
    for p in pack["prompts"]:
        lines.append(f"  {p['id']}  {len(p['positions']):4d} tokens  {p['text'][:50]!r}")
    return "\n".join(lines)


def compare_packs(file_pack: dict[str, Any], base_pack: dict[str, Any]) -> dict[str, Any]:
    """Intrinsic quant error: KL(base || file) per prompt (base = reference, file = test), no engine involved.

    Both are CPU references, but each conditioned its own greedy continuation, so only the positions predicted
    from a shared context are compared: the shared token prefix and the first position that differs, which is often
    the largest error. `compared` counts them; `shared_prefix` counts the identical tokens.
    """
    if file_pack.get("kind") != "file":
        raise ValueError("first pack must be kind=file")
    bm = {p["id"]: p for p in base_pack["prompts"]}
    per, allk = {}, []
    for pf in file_pack["prompts"]:
        pb = bm.get(pf["id"])
        if pb is None:
            continue
        ks, shared = [], 0
        for x, y in zip(pb["positions"], pf["positions"]):
            ks.append(trunc_kl(x["top"], y["top"]))
            if x["id"] != y["id"]:
                break
            shared += 1
        per[pf["id"]] = {"shared_prefix": shared, "kld_mean": sum(ks) / len(ks) if ks else None}
        allk += ks
    return {"file_pack": file_pack["pack"], "base_pack": base_pack["pack"], "compared": len(allk),
            "kld_mean": sum(allk) / len(allk) if allk else None, "per_prompt": per}
