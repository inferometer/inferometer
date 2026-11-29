"""Unit tests for scripts/sync-models.py against a recorded Hub fixture (no network)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "sync-models.py"
FIXTURE = HERE / "testdata" / "hf.json"


def load_module():
    spec = importlib.util.spec_from_file_location("sync_models", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sync = load_module()


CATALOG = """\
# test catalog
models:
  - {id: "qwen3.8-27b", slug: "qwen3.8-27b", name: "Qwen3.8-27B", family: "Qwen", hf_repo: "Qwen/Qwen3.8-27B", refpack_version: null}  # ref model
  - {id: "qwen3.6-35b-a3b", slug: "qwen3.6-35b-a3b", name: "Qwen3.6-35B-A3B", family: "Qwen", hf_repo: "Qwen/Qwen3.6-35B-A3B", refpack_version: null}
  - {id: "gemma-4-26b-a4b", slug: "gemma-4-26b-a4b", name: "Gemma 4 26B-A4B", family: "Gemma", hf_repo: "google/gemma-4-26B-A4B-it", refpack_version: null}
  - {id: "ornith-1.5-9b", slug: "ornith-1.5-9b", name: "Ornith-1.5-9B", family: "Ornith", hf_repo: "", refpack_version: null}
  - {id: "inkling-2-mini", slug: "inkling-2-mini", name: "Inkling 2 Mini", family: "Inkling", hf_repo: "", refpack_version: null}
  - {id: "llama-3.1-8b", slug: "llama-3.1-8b", name: "Llama 3.1 8B", family: "Llama", hf_repo: "meta-llama/Llama-3.1-8B-Instruct", refpack_version: null}
  - {id: "qwen3-8b", slug: "qwen3-8b", name: "Qwen3-8B", family: "Qwen", hf_repo: "Qwen/Qwen3-8B", refpack_version: null}
  - {id: "phi-4", slug: "phi-4", name: "Phi-4 14B", family: "Phi", hf_repo: "microsoft/phi-4", refpack_version: null}
  - {id: "mixtral-8x7b", slug: "mixtral-8x7b", name: "Mixtral 8x7B", family: "Mistral", hf_repo: "mistralai/Mixtral-8x7B-Instruct-v0.1", refpack_version: null}
  - {id: "bonsai-ternary", slug: "bonsai-ternary", name: "Bonsai (ternary 1.58-bit)", family: "Bonsai", hf_repo: "", refpack_version: null}
"""


def fixture_repos():
    with open(FIXTURE, encoding="utf-8") as fh:
        data = json.load(fh)
    return data["gguf"] + data["safetensors"]


class NormalizeTest(unittest.TestCase):
    def test_collapses_quantizers_and_derivatives(self):
        for repo in (
            "unsloth/Qwen3.8-27B-GGUF",
            "Qwen/Qwen3.8-27B",
            "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
            "mradermacher/Qwen3.8-27B-iMatrix-GGUF",
            "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF",
            "agentionai/Qwen3.8-27B-Gyro-GGUF",
        ):
            self.assertEqual(sync.normalize_repo(repo), "qwen3.8-27b", repo)

    def test_strips_quant_and_format_suffixes(self):
        self.assertEqual(sync.normalize_repo("Qwen/Qwen3-8B-Q4_K_M-GGUF"), "qwen3-8b")
        self.assertEqual(sync.normalize_repo("Qwen/Qwen3-8B-IQ4_XS-GGUF"), "qwen3-8b")
        self.assertEqual(sync.normalize_repo("unsloth/Qwen3.6-35B-A3B-MTP-GGUF"), "qwen3.6-35b-a3b")

    def test_meta_prefix_does_not_split_llama(self):
        self.assertEqual(
            sync.normalize_repo("unsloth/Meta-Llama-3.1-8B-Instruct-GGUF"),
            sync.normalize_repo("meta-llama/Llama-3.1-8B-Instruct"),
        )

    def test_name_key(self):
        self.assertEqual(sync.name_key("Inkling 2 Mini"), "inkling-2-mini")


class FilterTest(unittest.TestCase):
    def test_keeps_text_and_multimodal_llms(self):
        repos = {r["id"]: r for r in fixture_repos()}
        self.assertTrue(sync.is_text_llm(repos["Qwen/Qwen3.8-27B"]))  # image-text-to-text
        self.assertTrue(sync.is_text_llm(repos["unsloth/gemma-4-26B-A4B-it-GGUF"]))

    def test_drops_asr_tts_embedding_and_vision_only(self):
        repos = {r["id"]: r for r in fixture_repos()}
        for repo_id in (
            "audio-cpp/audio.cpp-gguf",
            "istupakov/parakeet-tdt-0.6b-v2-gguf",
            "some/whisper-large-v3-gguf",
            "CompendiumLabs/bge-small-en-v1.5-gguf",
            "leejet/Florence-2-base-gguf",
            "google-bert/bert-base-uncased",
        ):
            self.assertFalse(sync.is_text_llm(repos[repo_id]), repo_id)

    def test_catalog_can_override_the_filter(self):
        repo = {
            "id": "acme/qwen3.8-27b",
            "pipeline_tag": "text-to-speech",
            "tags": ["text-to-speech"],
        }
        self.assertFalse(sync.is_text_llm(repo))
        self.assertTrue(sync.is_text_llm(repo, {"qwen3.8-27b"}))

    def test_a_derivative_base_tag_does_not_bypass_the_filter(self):
        # OmniVoice is a TTS finetune of Qwen3-0.6B; the catalog lists Qwen3-0.6B,
        # but that must not make the TTS repo a benchmark candidate.
        repo = {
            "id": "k2-fsa/OmniVoice",
            "pipeline_tag": "text-to-speech",
            "tags": ["text-to-speech", "base_model:Qwen/Qwen3-0.6B", "base_model:finetune:Qwen/Qwen3-0.6B"],
        }
        self.assertFalse(sync.is_text_llm(repo, {"qwen3-0.6b"}))


class AggregateTest(unittest.TestCase):
    def setUp(self):
        self.models = sync.parse_catalog(CATALOG)
        self.keys = sync.catalog_keys(self.models)
        self.groups = sync.aggregate_repos(fixture_repos(), self.keys)

    def test_sums_downloads_across_derivatives_into_one_base(self):
        group = self.groups["qwen3.8-27b"]
        self.assertEqual(group.downloads, 8_400_000 + 500_000 + 100_000 + 50_000 + 1_000_000)
        self.assertEqual(len(group.repos), 5)
        self.assertEqual([k for k in self.groups if k.startswith("qwen3.8-27b")], ["qwen3.8-27b"])

    def test_collapses_mtp_and_gemma_quant_repos(self):
        self.assertEqual(self.groups["qwen3.6-35b-a3b"].downloads, 3_200_000 + 1_000_000 + 400_000)
        self.assertEqual(self.groups["gemma-4-26b-a4b-it"].downloads, 4_900_000 + 800_000)

    def test_does_not_collapse_an_official_instruct_model_onto_its_pretrained_base(self):
        self.assertIn("llama-3.1-8b-instruct", self.groups)
        self.assertNotIn("llama-3.1-8b", self.groups)

    def test_non_llm_repos_are_absent(self):
        for key in ("audio.cpp", "whisper-large-v3", "bge-small-en-v1.5", "florence-2-base", "bert-base-uncased"):
            self.assertNotIn(key, self.groups)


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.models = sync.parse_catalog(CATALOG)
        self.keys = sync.catalog_keys(self.models)
        self.groups = sync.aggregate_repos(fixture_repos(), self.keys)
        self.report = sync.build_report(
            self.models,
            self.groups,
            runs={"qwen3.8-27b": 12, "phi-4": 0, "mixtral-8x7b": 0, "bonsai-ternary": 0},
            min_downloads=100_000,
        )
        self.rows = {row["slug"]: row for row in self.report["catalog"]}

    def test_matches_catalog_entries_and_carries_downloads(self):
        self.assertEqual(self.rows["qwen3.8-27b"]["hf_downloads"], 10_050_000)
        self.assertEqual(self.rows["ornith-1.5-9b"]["hf_downloads"], 5_100_000 + 630_845)
        self.assertEqual(self.rows["inkling-2-mini"]["hf_downloads"], 3_900_000 + 211_843)
        self.assertIsNone(self.rows["phi-4"]["hf_downloads"])

    def test_missing_models_are_deduped_and_skip_legacy_noise(self):
        keys = [row["key"] for row in self.report["missing"]]
        self.assertEqual(keys, ["deepseek-v3.2", "qwen3.8-flash-next", "minimax-h3"])
        self.assertNotIn("gpt2", keys)
        self.assertNotIn("qwen3.8-27b", keys)

    def test_prune_needs_no_runs_and_low_hub_presence(self):
        pruned = {row["slug"] for row in self.report["prune"]}
        self.assertEqual(pruned, {"phi-4", "mixtral-8x7b", "bonsai-ternary"})
        self.assertNotIn("qwen3.8-27b", pruned)  # has runs
        self.assertNotIn("gemma-4-26b-a4b", pruned)  # no runs, but 5.7M downloads

    def test_a_run_keeps_a_low_presence_model(self):
        report = sync.build_report(
            self.models, self.groups, runs={"phi-4": 3}, min_downloads=100_000
        )
        self.assertNotIn("phi-4", {row["slug"] for row in report["prune"]})

    def test_markdown_names_all_three_sections(self):
        text = sync.render_markdown(self.report)
        self.assertIn("(a) Catalog entries matched", text)
        self.assertIn("(b) Popular on the Hub, missing", text)
        self.assertIn("(c) Prune candidates", text)
        self.assertIn("deepseek-v3.2", text)


class AnnotateTest(unittest.TestCase):
    def test_adds_downloads_fills_repo_and_preserves_comments(self):
        updated = sync.annotate_catalog(
            CATALOG,
            downloads_by_slug={"qwen3.8-27b": 10_050_000, "ornith-1.5-9b": 5_730_845},
            canonical_repo_by_slug={"ornith-1.5-9b": "ornith-ai/Ornith-1.5-9B"},
        )
        qwen_line = next(line for line in updated.splitlines() if '"qwen3.8-27b"' in line)
        ornith_line = next(line for line in updated.splitlines() if '"ornith-1.5-9b"' in line)
        self.assertIn("hf_downloads: 10050000", qwen_line)
        self.assertTrue(qwen_line.endswith("# ref model"))
        self.assertIn('hf_repo: "ornith-ai/Ornith-1.5-9B"', ornith_line)
        self.assertIn("hf_downloads: 5730845", ornith_line)
        # Idempotent.
        self.assertEqual(
            updated,
            sync.annotate_catalog(
                updated,
                downloads_by_slug={"qwen3.8-27b": 10_050_000, "ornith-1.5-9b": 5_730_845},
                canonical_repo_by_slug={"ornith-1.5-9b": "ornith-ai/Ornith-1.5-9B"},
            ),
        )

    def test_replaces_an_existing_downloads_field_once(self):
        text = 'models:\n  - {id: "x", slug: "x", name: "X", family: "F", hf_repo: "a/x", hf_downloads: 1}\n'
        updated = sync.annotate_catalog(text, {"x": 42})
        self.assertEqual(updated.count("hf_downloads"), 1)
        self.assertIn("hf_downloads: 42", updated)


class FetchHelpersTest(unittest.TestCase):
    def test_next_link(self):
        header = '<https://huggingface.co/api/models?x=1&cursor=abc>; rel="next"'
        self.assertEqual(sync._next_link(header), "https://huggingface.co/api/models?x=1&cursor=abc")
        self.assertIsNone(sync._next_link(None))
        self.assertIsNone(sync._next_link('<https://x>; rel="prev"'))

    def test_load_runs_accepts_object_and_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "runs.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"qwen3-8b": 10, "phi-4": {"runs": 0}}, fh)
            self.assertEqual(sync.load_runs(path), {"qwen3-8b": 10, "phi-4": 0})
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"models": [{"slug": "a", "runs": 2}, {"base_model": "b", "runs": 3}]}, fh)
            self.assertEqual(sync.load_runs(path), {"a": 2, "b": 3})


if __name__ == "__main__":
    unittest.main()
