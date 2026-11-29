"""Offline free-run scoring of engine chat outputs against the reference model (BENCHMARK_SPEC 7.2c).

No engine cooperation is needed: the engine's own chat-mode oracle output text is teacher-forced under the
reference model, using the same chat-templated prompt the pack's chat reference used.
"""
from __future__ import annotations

import json
from typing import Any, Iterable


def load_outputs(path: str) -> dict[str, str]:
    """prompt_id -> chat-mode output text, from a client run JSON (fidelity.oracle) or a bare list."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    items = doc["fidelity"]["oracle"] if isinstance(doc, dict) else doc
    return {o["prompt_id"]: o["text"] for o in items if o.get("mode") == "chat" and o.get("text")}


def score_outputs(model, tokenizer, pack: dict[str, Any], outputs: dict[str, str]) -> dict[str, Any]:
    import torch

    chat = pack.get("chat")
    if not chat:
        raise ValueError("pack has no chat reference (rebuild with chat enabled, or the tokenizer has no chat template)")
    per_prompt = {}
    tot_nll = tot_agree = tot_n = 0.0
    for cp in chat["prompts"]:
        text = outputs.get(cp["id"])
        if not text:
            continue
        p_ids = tokenizer(cp["templated"], add_special_tokens=False)["input_ids"]
        o_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not o_ids:
            continue
        ids = torch.tensor([p_ids + o_ids])
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0].double()
        # logits[t] predicts token t+1: the outputs are predicted by positions len(p)-1 .. len(p)+len(o)-2
        pred = logits[len(p_ids) - 1: len(p_ids) - 1 + len(o_ids)]
        lp = torch.log_softmax(pred, -1)
        tgt = torch.tensor(o_ids)
        nll = -lp[torch.arange(len(o_ids)), tgt]
        agree = (pred.argmax(-1) == tgt)
        ref_ids = [p["id"] for p in cp["positions"]]
        first_ref_div = next((i for i, (a, b) in enumerate(zip(o_ids, ref_ids)) if a != b), min(len(o_ids), len(ref_ids)))
        first_tf_div = int((~agree).nonzero()[0]) if bool((~agree).any()) else len(o_ids)
        per_prompt[cp["id"]] = {
            "tokens": len(o_ids),
            "mean_nll": float(nll.mean()),
            "greedy_agreement": float(agree.double().mean()),
            "first_divergence_vs_ref_continuation": first_ref_div,
            "first_teacher_forced_divergence": first_tf_div,
            "identical_to_ref_continuation": o_ids == ref_ids,
        }
        tot_nll += float(nll.sum())
        tot_agree += float(agree.sum())
        tot_n += len(o_ids)
    return {
        "pack": pack["pack"],
        "chat_thinking": chat.get("thinking"),
        "prompts_scored": len(per_prompt),
        "tokens": int(tot_n),
        "mean_nll_per_token": tot_nll / tot_n if tot_n else None,
        "greedy_agreement": tot_agree / tot_n if tot_n else None,
        "mean_first_divergence": (sum(v["first_divergence_vs_ref_continuation"] for v in per_prompt.values()) / len(per_prompt)) if per_prompt else None,
        "per_prompt": per_prompt,
    }


def score_runs(model, tokenizer, pack, run_paths: Iterable[str]) -> dict[str, Any]:
    return {p: score_outputs(model, tokenizer, pack, load_outputs(p)) for p in run_paths}
