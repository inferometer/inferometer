"""Tests for the opt-in vLLM+GGUF manifest entry (data/engines/gen-manifest.py).

No network, GPU or Docker daemon: the generator is a pure JSON writer once the image reference is
supplied. The point of the gating is that an unpublished image must never appear in a signed manifest.
"""

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
GEN = ROOT / "data" / "engines" / "gen-manifest.py"
IMAGE = "ghcr.io/okada-shogo/inferometer-vllm-gguf:vllm-v0.34.0-plugin-v0.0.5"
DIGEST = "sha256:" + "a" * 64


def run_generator(extra_env):
    out = pathlib.Path(tempfile.mkdtemp()) / "manifest.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_GGUF_")}
    env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, str(GEN), str(out)], env=env, capture_output=True, text=True
    )
    return proc, json.loads(out.read_text()) if out.exists() else None


class TestVllmGGUFEntry(unittest.TestCase):
    def test_no_entry_without_published_image(self):
        proc, manifest = run_generator({})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        ids = [e["id"] for e in manifest["engines"]]
        self.assertIn("vllm-cuda-docker", ids)
        self.assertNotIn("vllm-gguf-cuda-docker", ids)

    def test_half_configured_image_is_rejected(self):
        for extra in ({"VLLM_GGUF_IMAGE": IMAGE}, {"VLLM_GGUF_DIGEST": DIGEST}):
            with self.subTest(extra=extra):
                proc, manifest = run_generator(extra)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("must be set together", proc.stderr)
                self.assertIsNone(manifest)

    def test_unpinned_digest_is_rejected(self):
        proc, manifest = run_generator(
            {"VLLM_GGUF_IMAGE": IMAGE, "VLLM_GGUF_DIGEST": "latest"}
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("sha256:<64 hex>", proc.stderr)
        self.assertIsNone(manifest)

    def test_entry_shape(self):
        proc, manifest = run_generator(
            {"VLLM_GGUF_IMAGE": IMAGE, "VLLM_GGUF_DIGEST": DIGEST}
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        entry = next(e for e in manifest["engines"] if e["id"] == "vllm-gguf-cuda-docker")
        self.assertEqual(entry["engine"], "vllm")
        self.assertEqual(entry["backend"], "cuda")
        self.assertEqual(entry["formats"], ["gguf"])
        self.assertEqual(entry["requires"], {"gpu_vendor": "nvidia", "min_driver": "575"})
        self.assertEqual(entry["install"]["kind"], "docker")
        self.assertEqual(entry["install"]["image"], IMAGE)
        self.assertEqual(entry["install"]["image_digest"], DIGEST)
        self.assertEqual(entry["install"]["channel"], "pinned")
        self.assertIn("--model {model}", entry["launch"])
        self.assertIn("--max-model-len {ctx}", entry["launch"])
        self.assertEqual(entry["ready"]["http_get"], "/health")
        vllm = next(e for e in manifest["engines"] if e["id"] == "vllm-cuda-docker")
        self.assertEqual(vllm["formats"], ["safetensors"])


# The runner image ships the CUDA 12.4 runtime (llamacpp-cuda-linux b12833). A Prism CUDA asset built
# for another CUDA minor dies at load ("libcudart.so.12: cannot open shared object file"), so the
# default pinned asset must stay on the image's runtime.
RUNNER_CUDA = "12.4"
PRISM_CUDA_124_SHA256 = "b5750a2e4eb7369093d5ec7a1e82bf3e3772fefd5e398a46e8f245d4fb3490ed"


class TestPrismCudaAsset(unittest.TestCase):
    def test_prism_cuda_matches_runner_runtime(self):
        proc, manifest = run_generator({})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        entry = next(e for e in manifest["engines"] if e["id"] == "llamacpp-prism-cuda-linux")
        assets = [a for a in entry["install"]["assets"] if a["platform"] == "linux-amd64"]
        self.assertEqual(len(assets), 1, "the Prism CUDA entry should pin exactly one Linux asset")
        asset = assets[0]
        self.assertIn(f"cuda-{RUNNER_CUDA}-", asset["name"])
        self.assertIn(f"-cuda-{RUNNER_CUDA}-", asset["url"])
        self.assertTrue(asset["url"].endswith(asset["name"]))
        if RUNNER_CUDA == "12.4":
            self.assertEqual(asset["sha256"], PRISM_CUDA_124_SHA256)


if __name__ == "__main__":
    unittest.main()
