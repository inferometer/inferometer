"""Build a reference pack: one batched greedy pass over the 24 oracle raw prompts."""
from __future__ import annotations

import datetime as dt
import hashlib
import math
import os
from typing import Any, Callable, Sequence

from . import FORMAT_VERSION, MAX_NEW_TOKENS, TOP_K
from .prompts import oracle_raw

FFFD = "�"


def pieces_from_ids(decode: Callable[[Sequence[int]], str], ids: Sequence[int]) -> list[str]:
    """Incremental decode pieces whose concatenation is the decoded continuation.

    A token that ends mid-character (decoded text ends in U+FFFD) yields "" and the token that
    completes the character carries the whole character.
    """
    def clean(n: int) -> str:
        s = decode(list(ids[:n]))
        return s.rstrip(FFFD) if s.endswith(FFFD) else s

    out: list[str] = []
    prev = clean(0)
    for j in range(len(ids)):
        cur = clean(j + 1)
        if cur.startswith(prev):
            out.append(cur[len(prev):])
            prev = cur
        else:  # tokenizer cleanup rewrote earlier text; fall back to the standalone decode
            out.append(decode([ids[j]]))
            prev = prev + out[-1]
    return out


def topk_logprobs(logits, k: int = TOP_K):
    """(ids, logprobs) of the top-k of log_softmax(logits) over the last axis, in float32/64.

    `logits` are the raw, unprocessed logits (temperature 1, no processors).
    """
    import torch

    lp = torch.log_softmax(logits.to(torch.float64), dim=-1)
    vals, idx = torch.topk(lp, k, dim=-1)
    return idx, vals


def chat_text(tokenizer, user: str) -> tuple[str, str]:
    """Chat-template the oracle user message. Returns (text, thinking) where thinking is "disabled" when the
    template has an enable_thinking switch (set false) and "template-default" otherwise."""
    tmpl = getattr(tokenizer, "chat_template", None) or ""
    kw = {"enable_thinking": False} if "enable_thinking" in tmpl else {}
    text = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                         add_generation_prompt=True, **kw)
    return text, ("disabled" if kw else "template-default")


def generate_batch(model, tokenizer, texts: list[str], *, max_new_tokens: int, top_k: int,
                   add_special_tokens: bool, log: Callable[[str], None] = lambda s: None):
    """Batched greedy generation (left padding). Returns one list of positions {id,t,top} per text.

    REFPACKS_BATCH splits the requests into chunks. Sequences are independent (left padding plus the
    attention mask), so this only changes peak memory; greedy outputs match within the pack tolerance.
    It is opt-in because the default one-batch pass is what existing packs were built with.
    """
    import torch

    batch_size = batch_size_for(len(texts), os.environ.get("REFPACKS_BATCH"))
    if batch_size < len(texts):
        out: list = []
        for i in range(0, len(texts), batch_size):
            out.extend(generate_batch(model, tokenizer, texts[i:i + batch_size], max_new_tokens=max_new_tokens,
                                      top_k=top_k, add_special_tokens=add_special_tokens, log=log))
        return out

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=add_special_tokens)
    eos = model.generation_config.eos_token_id
    eos_ids = set([eos] if isinstance(eos, int) else (eos or []))
    log(f"batch {tuple(enc['input_ids'].shape)}; generating {max_new_tokens} tokens")
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None, top_k=None, top_p=None,
            repetition_penalty=1.0, no_repeat_ngram_size=0, length_penalty=1.0,
            return_dict_in_generate=True,
            output_logits=True,  # raw logits, before any processor
            pad_token_id=tokenizer.pad_token_id,
        )
    seqs = out.sequences[:, enc["input_ids"].shape[1]:]
    steps = len(out.logits)
    result = []
    for b in range(len(texts)):
        ids: list[int] = []
        positions: list[dict[str, Any]] = []
        for s in range(steps):
            tok = int(seqs[b, s])
            if tok in eos_ids:
                break
            logits = out.logits[s][b].float()
            top_ids, top_lps = topk_logprobs(logits, top_k)
            if int(top_ids[0]) != tok:
                # greedy token must be the raw argmax (ties aside); anything else means a processor
                # altered generation and the pack would be wrong.
                if not math.isclose(float(top_lps[0]), float(torch.log_softmax(logits.double(), -1)[tok]), abs_tol=1e-9):
                    raise RuntimeError(f"text {b} step {s}: generated token is not the raw argmax")
            ids.append(tok)
            positions.append({"id": tok, "top": [[tokenizer.decode([int(i)]), float(v)] for i, v in zip(top_ids, top_lps)]})
        pieces = pieces_from_ids(lambda x: tokenizer.decode(x, clean_up_tokenization_spaces=False), ids)
        result.append([{"id": x["id"], "t": pc, "top": x["top"]} for x, pc in zip(positions, pieces)])
    return result


def build_pack(
    model,
    tokenizer,
    *,
    slug: str,
    pack_n: int = 1,
    hf_repo: str,
    hf_revision: str,
    dtype: str,
    reference_engine: str = "transformers",
    suite_major: int = 1,
    max_new_tokens: int = MAX_NEW_TOKENS,
    top_k: int = TOP_K,
    prompts: list[dict[str, str]] | None = None,
    chat: bool = True,
    kind: str = "base",
    file_sha256: str | None = None,
    extra_build: dict[str, Any] | None = None,
    log: Callable[[str], None] = lambda s: None,
) -> dict[str, Any]:
    import torch
    import transformers

    prompts = prompts or oracle_raw()
    gen = generate_batch(model, tokenizer, [p["raw"] for p in prompts], max_new_tokens=max_new_tokens,
                         top_k=top_k, add_special_tokens=True, log=log)
    pack_prompts = [{"id": p["id"], "prompt_sha256": p["sha256"], "text": "".join(x["t"] for x in pos),
                     "positions": pos} for p, pos in zip(prompts, gen)]

    chat_block = None
    if chat and getattr(tokenizer, "chat_template", None) and all("chat_user" in p for p in prompts):
        texts, thinking = zip(*[chat_text(tokenizer, p["chat_user"]) for p in prompts])
        cgen = generate_batch(model, tokenizer, list(texts), max_new_tokens=max_new_tokens, top_k=top_k,
                              add_special_tokens=False, log=log)
        chat_block = {
            "thinking": thinking[0],  # "disabled" | "template-default"
            "template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
            "prompts": [{"id": p["id"], "chat_sha256": p["chat_sha256"], "templated": t,
                         "text": "".join(x["t"] for x in pos), "positions": pos}
                        for p, t, pos in zip(prompts, texts, cgen)],
        }

    build = {"threads": torch.get_num_threads(), "device": str(next(model.parameters()).device),
             "attn_implementation": getattr(model.config, "_attn_implementation", "eager"),
             "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled())}
    build.update(extra_build or {})
    pack = {
        "format_version": FORMAT_VERSION,
        "pack": f"file:{file_sha256}@{pack_n}" if kind == "file" else f"{slug}@{pack_n}",
        "kind": kind,
        "base_model": {"slug": slug, "hf_repo": hf_repo, "hf_revision": hf_revision, "dtype": dtype},
        "reference_engine": reference_engine,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "suite_major": suite_major,
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tokenizer_id": getattr(tokenizer, "name_or_path", "") or hf_repo,
        "top_k": top_k,
        "max_new_tokens": max_new_tokens,
        "build": build,
        "content_sha256": "",
        "prompts": pack_prompts,
    }
    if kind == "file":
        pack["file_sha256"] = file_sha256
    if chat_block:
        pack["chat"] = chat_block
    return pack


def auto_model_class(config):
    """The transformers auto class that matches the checkpoint's parameter names.

    Multimodal checkpoints (e.g. Qwen3.5: config.text_config + config.vision_config, weights under
    model.language_model.*) also have an AutoModelForCausalLM mapping, but it is a text-only class whose
    parameters are named model.embed_tokens.*. Loading such a checkpoint through it silently leaves every
    weight unmatched, so prefer the conditional-generation class whenever the config is multimodal.
    """
    import transformers

    if getattr(config, "text_config", None) is not None:
        auto = getattr(transformers, "AutoModelForImageTextToText", None)
        if auto is not None:
            try:
                auto._model_mapping[type(config)]
                return auto
            except KeyError:
                pass
    return transformers.AutoModelForCausalLM


def batch_size_for(total: int, raw: str | None) -> int:
    """Prompts per generation chunk: all of them by default, REFPACKS_BATCH to trade time for memory."""
    if total <= 0:
        return 1
    try:
        size = max(1, int(raw or total))
    except ValueError:
        size = total
    return min(size, total)


def cpu_offload_budget_gib(available_gib: float, cap: str | None = None, exact: str | None = None) -> int:
    """RAM accelerate may use for a CPU offload pack.

    Half of what is free, not all of it: the 24-prompt generation pass needs its own working set, and
    filling every free gigabyte makes the last layers sit in RAM until the kernel kills the process
    (observed on a 31 GB box). `REFPACKS_CPU_MAX_GIB` lowers the ceiling further for small machines;
    `REFPACKS_CPU_GIB` is an explicit budget for a machine whose disk, not RAM, is the constraint.
    """
    budget = max(1, int(available_gib) // 2)
    for raw, exact_setting in ((cap, False), (exact, True)):
        if not raw:
            continue
        try:
            n = max(1, int(raw))
        except ValueError:
            continue
        budget = n if exact_setting else min(budget, n)
    return budget


def load_model(model_id: str, *, device: str, dtype: str, offload_dir: str | None, revision: str | None):
    import torch
    import transformers

    td = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    kw: dict[str, Any] = dict(torch_dtype=td, low_cpu_mem_usage=True, attn_implementation="eager")
    if revision:
        kw["revision"] = revision
    if offload_dir:
        os.makedirs(offload_dir, exist_ok=True)
        kw.update(device_map="auto", offload_folder=offload_dir, offload_state_dict=True)
        if device == "cpu":
            # A CPU offload pack must not spill onto a visible GPU: the pack records device=cpu, and a partial
            # GPU split would mix devices. Give accelerate half of the free host RAM and mark every GPU as
            # 0 GiB, so the layers that do not fit in RAM go to offload_dir instead and the generation pass
            # still has a working set left.
            import psutil
            host_gib = cpu_offload_budget_gib(psutil.virtual_memory().available / (1 << 30),
                                              os.environ.get("REFPACKS_CPU_MAX_GIB"), os.environ.get("REFPACKS_CPU_GIB"))
            kw["max_memory"] = {"cpu": f"{host_gib}GiB", **{i: "0GiB" for i in range(torch.cuda.device_count())}}
    elif device.startswith("cuda") and ":" not in device:
        # GPU path: shard-by-shard load, layers spread over all visible GPUs (low_cpu_mem_usage keeps host RAM small)
        kw["device_map"] = "auto"
    cfg = transformers.AutoConfig.from_pretrained(model_id, **({"revision": revision} if revision else {}))
    model = auto_model_class(cfg).from_pretrained(model_id, **kw)
    if not offload_dir and "device_map" not in kw:
        model.to(device)
    model.eval()
    tok = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision) if revision else \
        transformers.AutoTokenizer.from_pretrained(model_id)
    commit = getattr(model.config, "_commit_hash", None) or revision or "unknown"
    if commit == "unknown" and not os.path.isdir(model_id):
        try:
            from huggingface_hub import HfApi

            commit = HfApi().model_info(model_id, revision=revision).sha or "unknown"
        except Exception:
            pass
    return model, tok, commit
