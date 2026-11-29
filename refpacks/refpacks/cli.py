from __future__ import annotations

import argparse
import sys


def _build(a) -> int:
    import torch

    from . import build, packio

    torch.set_num_threads(a.threads)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as e:  # pragma: no cover
        print(f"warning: deterministic algorithms unavailable: {e}", file=sys.stderr)
    torch.manual_seed(1234)
    model, tok, commit = build.load_model(a.model, device=a.device, dtype=a.dtype,
                                          offload_dir=a.offload_dir, revision=a.revision)
    pack = build.build_pack(model, tok, slug=a.slug, pack_n=a.pack_n, hf_repo=a.model,
                            hf_revision=a.revision or commit, dtype=a.dtype,
                            suite_major=a.suite_major, chat=not a.no_chat, log=lambda s: print(s, file=sys.stderr))
    sha = packio.write(pack, a.out)
    print(f"wrote {a.out}\npack {pack['pack']}\nfile sha256 {sha}")
    return 0


def _score(a) -> int:
    import json

    import torch

    from . import build, packio, score

    torch.set_num_threads(a.threads)
    pack = packio.read(a.pack)
    model, tok, _ = build.load_model(a.model or pack["base_model"]["hf_repo"], device=a.device, dtype=a.dtype,
                                     offload_dir=a.offload_dir, revision=a.revision or pack["base_model"]["hf_revision"])
    rep = score.score_runs(model, tok, pack, a.runs)
    txt = json.dumps(rep, indent=1)
    if a.out:
        open(a.out, "w").write(txt)
    for p, r in rep.items():
        print(f"{p}: nll/token={r['mean_nll_per_token']:.4f} greedy_agreement={r['greedy_agreement']:.4f} "
              f"mean_first_divergence={r['mean_first_divergence']:.1f} prompts={r['prompts_scored']}")
    return 0


def _verify(a) -> int:
    from . import packio, verify

    res = verify.compare(packio.read(a.a), packio.read(a.b), a.prompts)
    for k, v in res.items():
        print(f"{k}: {v}")
    ok = verify.passes(res, a.kld_tol)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def _compare_packs(a) -> int:
    import json

    from . import packio, verify

    res = verify.compare_packs(packio.read(a.file_pack), packio.read(a.base_pack))
    print(json.dumps(res, indent=1))
    return 0


def _inspect(a) -> int:
    from . import packio, verify

    print(verify.inspect(packio.read(a.pack)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m refpacks")
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build", help="build a reference pack with HF transformers")
    b.add_argument("--model", required=True, help="HF repo id or local directory")
    b.add_argument("--slug", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--pack-n", type=int, default=1)
    b.add_argument("--revision", default=None, help="HF revision (commit sha) to pin")
    b.add_argument("--device", default="cpu")
    b.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    b.add_argument("--offload-dir", default=None, help="accelerate disk offload folder (huge models)")
    b.add_argument("--threads", type=int, default=8, help="fixed torch thread count (recorded in the pack)")
    b.add_argument("--no-chat", action="store_true", help="skip the chat-mode reference continuations")
    b.add_argument("--suite-major", type=int, default=1)
    b.set_defaults(fn=_build)
    c = sp.add_parser("score", help="teacher-force submissions' chat outputs under the reference model (SPEC 7.2c)")
    c.add_argument("--pack", required=True)
    c.add_argument("--runs", nargs="+", required=True, help="client run JSON files")
    c.add_argument("--model", default=None, help="defaults to the pack's hf_repo")
    c.add_argument("--revision", default=None)
    c.add_argument("--device", default="cpu")
    c.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    c.add_argument("--offload-dir", default=None)
    c.add_argument("--threads", type=int, default=8)
    c.add_argument("--out", default=None)
    c.set_defaults(fn=_score)
    v = sp.add_parser("verify", help="compare two packs (SPEC 7.4 contributor check)")
    v.add_argument("a")
    v.add_argument("b")
    v.add_argument("--prompts", nargs="*", help="only these prompt ids (maintainer 2-prompt spot check)")
    v.add_argument("--kld-tol", type=float, default=1e-3)
    v.set_defaults(fn=_verify)
    cp = sp.add_parser("compare-packs", help="KLD(base || file): intrinsic quant error, offline")
    cp.add_argument("file_pack")
    cp.add_argument("base_pack")
    cp.set_defaults(fn=_compare_packs)
    i = sp.add_parser("inspect")
    i.add_argument("pack")
    i.set_defaults(fn=_inspect)
    a = ap.parse_args(argv)
    return a.fn(a)
