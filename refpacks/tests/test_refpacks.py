import hashlib
import json
import math
import os
import re

import pytest

from refpacks import packio, verify
from refpacks.build import pieces_from_ids
from refpacks.prompts import oracle_raw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))


def test_prompts_match_go_suite():
    ps = oracle_raw()
    assert len(ps) == 24 and [p["id"] for p in ps] == [f"o{i:02d}" for i in range(1, 25)]
    go = os.path.join(ROOT, "suite", "oracle", "oracle.go")
    if os.path.exists(go):
        lit = r'"((?:[^"\\]|\\.)*)"'
        rows = re.findall(r"\tp\(" + lit + ", " + lit + ", " + lit + ", " + lit + r"\),", open(go, encoding="utf8").read())
        assert [(r[0], json.loads('"' + r[2] + '"')) for r in rows] == [(p["id"], p["raw"]) for p in ps]


def mk_pack(perturb=0.0, flip=None):
    prompts = []
    for pid in ("o01", "o02"):
        pos = []
        for i in range(6):
            top = [["a%d" % i, math.log(0.6)], ["b", math.log(0.25)], ["c", math.log(0.1)]]
            if perturb:
                top[0][1], top[1][1] = math.log(0.6 - perturb), math.log(0.25 + perturb)
            tid = i if not (flip and pid == "o01" and i == flip) else 99
            pos.append({"id": tid, "t": "a%d" % i, "top": top})
        prompts.append({"id": pid, "prompt_sha256": "x", "text": "".join(p["t"] for p in pos), "positions": pos})
    return {"format_version": 1, "pack": "t@1", "base_model": {}, "reference_engine": "transformers",
            "transformers_version": "0", "torch_version": "0", "tokenizer_id": "t", "created_at": "now",
            "top_k": 20, "max_new_tokens": 128, "content_sha256": "", "prompts": prompts}


def test_roundtrip_and_hash(tmp_path):
    p = mk_pack()
    path = str(tmp_path / "p.json.zst")
    sha = packio.write(p, path)
    assert sha == packio.file_sha256(path)
    got = packio.read(path)
    assert got["content_sha256"] == packio.content_hash(got)
    # tampering is detected
    got["prompts"][0]["positions"][0]["t"] = "zzz"
    raw = json.dumps(got).encode()
    (tmp_path / "bad.json").write_bytes(raw)
    with pytest.raises(ValueError):
        packio.read(str(tmp_path / "bad.json"))


def test_verify_identical_and_perturbed():
    a, b = mk_pack(), mk_pack()
    r = verify.compare(a, b)
    assert verify.passes(r) and r["kld_mean"] == pytest.approx(0, abs=1e-12) and r["top1_identical_rate"] == 1
    r = verify.compare(a, mk_pack(perturb=0.2))
    assert r["kld_mean"] > 1e-3 and not verify.passes(r)
    r = verify.compare(a, mk_pack(flip=3))
    assert r["diverged_prompts"] == ["o01"] and r["top1_identical_rate"] < 1 and not verify.passes(r)
    # maintainer spot check on one prompt only
    assert verify.compare(a, mk_pack(flip=3), ["o02"])["diverged_prompts"] == []


def test_trunc_kl_hand_computed():
    ref = [["a", math.log(.5)], ["b", math.log(.25)]]
    tst = [["a", math.log(.25)], ["b", math.log(.5)]]
    assert verify.trunc_kl(ref, tst) == pytest.approx(0.25 * math.log(2))
    ref = [["a", math.log(.6)], ["b", math.log(.2)]]
    tst = [["a", math.log(.5)], ["c", math.log(.3)]]
    assert verify.trunc_kl(ref, tst) == pytest.approx(.6 * math.log(1.2) + .2 * math.log(2 / 3))


def test_pieces_partial_utf8():
    # fake byte-level decode: id 1,2 are the two halves of "é"; 3 is "x"
    table = {1: b"\xc3", 2: b"\xa9", 3: b"x"}
    dec = lambda ids: b"".join(table[i] for i in ids).decode("utf-8", errors="replace")
    assert pieces_from_ids(dec, [3, 1, 2, 3]) == ["x", "", "é", "x"]


torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


class FakeTok:
    """Char-level tokenizer over a small alphabet; left padding supported."""
    name_or_path = "fake"
    pad_token = None
    eos_token = "\x00"
    pad_token_id = 0
    padding_side = "left"

    chat_template = "{{ enable_thinking }} fake"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return "U:" + msgs[0]["content"] + "\nA:" + ("" if kw.get("enable_thinking") is not False else " ")

    def __call__(self, texts, return_tensors=None, padding=True, add_special_tokens=True):
        if isinstance(texts, str):
            return {"input_ids": [1 + (ord(c) % 30) for c in texts]}
        ids = [[1 + (ord(c) % 30) for c in t] for t in texts]
        n = max(map(len, ids))
        inp = [[0] * (n - len(x)) + x for x in ids]
        mask = [[0] * (n - len(x)) + [1] * len(x) for x in ids]
        return {"input_ids": torch.tensor(inp), "attention_mask": torch.tensor(mask)}

    def decode(self, ids, clean_up_tokenization_spaces=False):
        return "".join(chr(97 + (int(i) % 26)) for i in ids)


def test_build_with_tiny_random_model():
    from refpacks.build import build_pack

    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=64, n_embd=16, n_layer=2, n_head=2, n_positions=512,
                                  eos_token_id=63, bos_token_id=62)
    model = transformers.GPT2LMHeadModel(cfg).eval()
    prompts = oracle_raw()[:3]
    pack = build_pack(model, FakeTok(), slug="rnd", hf_repo="rnd", hf_revision="r", dtype="float32",
                      max_new_tokens=6, prompts=prompts)
    assert pack["pack"] == "rnd@1" and len(pack["prompts"]) == 3
    for p in pack["prompts"]:
        assert 0 < len(p["positions"]) <= 6
        for pos in p["positions"]:
            assert len(pos["top"]) == 20
            lps = [lp for _, lp in pos["top"]]
            assert lps == sorted(lps, reverse=True) and all(lp <= 0 for lp in lps)
    # unbatched single-prompt run agrees on tokens (left-padding handled correctly)
    solo = build_pack(model, FakeTok(), slug="rnd", hf_repo="rnd", hf_revision="r", dtype="float32",
                      max_new_tokens=6, prompts=prompts[:1])
    assert [x["id"] for x in solo["prompts"][0]["positions"]] == [x["id"] for x in pack["prompts"][0]["positions"]]
    r = verify.compare(pack, pack)
    assert verify.passes(r)


def test_chat_reference_and_score(tmp_path):
    from refpacks.build import build_pack
    from refpacks.score import score_outputs

    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=64, n_embd=16, n_layer=2, n_head=2, n_positions=512,
                                  eos_token_id=63, bos_token_id=62)
    model = transformers.GPT2LMHeadModel(cfg).eval()
    tok = FakeTok()
    pack = build_pack(model, tok, slug="rnd", hf_repo="rnd", hf_revision="r", dtype="float32",
                      max_new_tokens=8, prompts=oracle_raw()[:3])
    assert pack["chat"]["thinking"] == "disabled" and len(pack["chat"]["prompts"]) == 3
    path = str(tmp_path / "p.json.zst")
    packio.write(pack, path)
    pack = packio.read(path)  # chat hash verified on read
    cp = pack["chat"]["prompts"][0]
    # an engine that reproduces the reference continuation exactly: ids are the reference ids, so agreement is 1
    ref_text = "".join(chr(97 + (p["id"] % 26)) for p in cp["positions"])
    class T2(FakeTok):
        def __call__(self, texts, **kw):
            if isinstance(texts, str) and texts == ref_text:
                return {"input_ids": [p["id"] for p in cp["positions"]]}
            return super().__call__(texts, **kw)
    rep = score_outputs(model, T2(), pack, {cp["id"]: ref_text})
    r = rep["per_prompt"][cp["id"]]
    assert r["greedy_agreement"] == 1.0 and r["identical_to_ref_continuation"]
    assert r["first_divergence_vs_ref_continuation"] == len(cp["positions"])
    assert math.isfinite(r["mean_nll"]) and r["mean_nll"] >= 0
    # a different output diverges early and has lower agreement
    other = "".join(chr(97 + ((p["id"] + 5) % 26)) for p in cp["positions"])
    rep = score_outputs(model, FakeTok(), pack, {cp["id"]: other})
    assert rep["per_prompt"][cp["id"]]["first_divergence_vs_ref_continuation"] <= 1


def test_compare_packs():
    base, filep = mk_pack(), mk_pack(perturb=0.1)
    filep.update(kind="file", pack="file:ab@1", file_sha256="ab")
    r = verify.compare_packs(filep, base)
    assert r["kld_mean"] > 0 and r["compared"] == 12
    with pytest.raises(ValueError):
        verify.compare_packs(base, base)
    # the first position that differs was predicted from the same context, so it counts; the later ones do not
    filep = mk_pack(perturb=0.1, flip=3)
    filep.update(kind="file", pack="file:ab@1", file_sha256="ab")
    r = verify.compare_packs(filep, base)
    assert r["compared"] == 4 + 6 and r["per_prompt"]["o01"]["shared_prefix"] == 3
    assert verify.compare(base, filep)["positions"] == 4 + 6
