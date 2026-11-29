"""Tests for the catalog-sync process layer (scripts/catalog_pr.py, scripts/model_runs.py)."""

from __future__ import annotations

import json
import pathlib
import sys
import unittest

SCRIPTS = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import catalog_pr  # noqa: E402
import model_runs  # noqa: E402

CATALOG = """\
# Base models.
models:
  - {id: "qwen3-8b", slug: "qwen3-8b", name: "Qwen3-8B", family: "Qwen", arch: "qwen3", params_total: 8.2, params_active: null, is_moe: false, experts_total: null, experts_active: null, hf_repo: "Qwen/Qwen3-8B", refpack_version: null}
"""


def report(missing=None, prune=None, runs=True):
    return {
        "generated_at": "2026-11-29T00:00:00Z",
        "source": {"base_models": 120, "catalog_entries": 47, "runs_provided": runs, "fetched_repos": 2000},
        "catalog": [],
        "missing": missing or [],
        "missing_total": len(missing or []),
        "prune": prune or [],
        "prune_threshold_downloads": 100_000,
    }


class ProposeAdditionsTest(unittest.TestCase):
    def test_prefers_a_canonical_repo_and_builds_a_valid_entry(self):
        rep = report(
            missing=[
                {
                    "key": "qwen3.8-27b",
                    "downloads": 1_234_567,
                    "repos": ["unsloth/Qwen3.8-27B-GGUF", "Qwen/Qwen3.8-27B"],
                }
            ]
        )
        adds = catalog_pr.propose_additions(rep, CATALOG)
        self.assertEqual(len(adds), 1)
        a = adds[0]
        self.assertEqual(a.slug, "qwen3.8-27b")
        self.assertEqual(a.name, "Qwen3.8-27B")
        self.assertEqual(a.family, "Qwen")
        self.assertEqual(a.hf_repo, "Qwen/Qwen3.8-27B")
        line = a.yaml_line()
        self.assertIn('id: "qwen3.8-27b"', line)
        self.assertIn('hf_repo: "Qwen/Qwen3.8-27B"', line)
        self.assertIn("hf_downloads: 1234567", line)
        self.assertIn("verify family/arch/params", line)

    def test_skips_models_already_in_the_catalog(self):
        rep = report(missing=[{"key": "qwen3-8b", "downloads": 9_000_000, "repos": ["Qwen/Qwen3-8B"]}])
        self.assertEqual(catalog_pr.propose_additions(rep, CATALOG), [])

    def test_sanitizes_slugs_and_honours_the_limit(self):
        rep = report(
            missing=[
                {"key": "Some_New Model!", "downloads": 300, "repos": ["acme/Some_New-Model"]},
                {"key": "second-model", "downloads": 200, "repos": ["acme/Second-Model"]},
            ]
        )
        adds = catalog_pr.propose_additions(rep, CATALOG, limit=1)
        self.assertEqual([a.slug for a in adds], ["some-new-model"])

    def test_family_falls_back_to_the_name_prefix(self):
        rep = report(missing=[{"key": "gemma-4-31b", "downloads": 10, "repos": ["google/gemma-4-31b"]}])
        self.assertEqual(catalog_pr.propose_additions(rep, CATALOG)[0].family, "Gemma")

    def test_a_quantizer_only_model_keeps_hf_repo_empty_for_the_reviewer(self):
        rep = report(missing=[{"key": "minimax-h3", "downloads": 5_000_000, "repos": ["unsloth/MiniMax-H3-GGUF"]}])
        a = catalog_pr.propose_additions(rep, CATALOG)[0]
        self.assertEqual(a.hf_repo, "")
        self.assertEqual(a.name, "MiniMax-H3")
        self.assertIn('hf_repo: ""', a.yaml_line())


class InsertAdditionsTest(unittest.TestCase):
    def test_appends_after_the_last_model_and_is_idempotent(self):
        rep = report(missing=[{"key": "new-model-7b", "downloads": 5_000, "repos": ["acme/New-Model-7B"]}])
        adds = catalog_pr.propose_additions(rep, CATALOG)
        once = catalog_pr.insert_additions(CATALOG, adds)
        self.assertTrue(once.startswith(CATALOG.rstrip("\n")))
        self.assertIn('id: "new-model-7b"', once)
        twice = catalog_pr.insert_additions(once, adds)
        self.assertEqual(once, twice)
        # The appended line stays inside the models list and the file still ends with one newline.
        self.assertEqual(once.count('id: "new-model-7b"'), 1)
        self.assertTrue(once.endswith("\n"))

    def test_no_additions_returns_the_catalog_unchanged(self):
        self.assertEqual(catalog_pr.insert_additions(CATALOG, []), CATALOG)

    def test_rejects_a_catalog_without_models(self):
        with self.assertRaises(ValueError):
            catalog_pr.insert_additions("models: []\n", [])


class PrBodyTest(unittest.TestCase):
    def test_body_lists_additions_missing_and_prune_with_runs_and_downloads(self):
        rep = report(
            missing=[
                {"key": "new-model-7b", "downloads": 5_000_000, "repos": ["acme/New-Model-7B"]},
                {"key": "other-3b", "downloads": 400_000, "repos": ["acme/Other-3B"]},
            ],
            prune=[
                {
                    "slug": "inkling-2-mini",
                    "name": "Inkling 2 Mini",
                    "hf_repo": "",
                    "hf_downloads": 12,
                    "hf_likes": 0,
                    "hf_repos": [],
                    "runs": 0,
                }
            ],
        )
        body = catalog_pr.render_pr_body(rep, catalog_pr.propose_additions(rep, CATALOG), applied=True)
        self.assertIn("Proposed additions", body)
        self.assertIn("new-model-7b", body)
        self.assertIn("5.0M", body)
        self.assertIn("Popular on the Hub, missing from the catalog", body)
        self.assertIn("other-3b", body)
        self.assertIn("Prune candidates", body)
        self.assertIn("Inkling 2 Mini", body)
        self.assertIn("| 0 |", body)
        self.assertIn("never deletes", body)
        self.assertIn("never auto-merged", body)
        self.assertIn("appended to `data/models.yaml`", body)

    def test_body_says_so_when_nothing_changes_and_when_runs_are_missing(self):
        body = catalog_pr.render_pr_body(
            report(runs=False, prune=[{"slug": "old", "name": "Old", "hf_downloads": 1, "runs": None}]),
            [],
        )
        self.assertIn("None. Every popular model", body)
        self.assertIn("run counts **not** supplied", body)
        self.assertIn("Hub-presence half", body)

    def test_plan_reports_whether_the_catalog_would_change(self):
        rep = report(missing=[{"key": "brand-new", "downloads": 1, "repos": ["acme/Brand-New"]}])
        plan = catalog_pr.build_plan(rep, CATALOG)
        self.assertTrue(plan["changed"])
        self.assertEqual(plan["additions_count"], 1)
        self.assertIn("brand-new", plan["body"])
        self.assertFalse(catalog_pr.build_plan(report(), CATALOG)["changed"])

    def test_table_cells_escape_pipes(self):
        rep = report(missing=[{"key": "weird|name", "downloads": 1, "repos": ["acme/Weird|Name"]}])
        body = catalog_pr.render_pr_body(rep, catalog_pr.propose_additions(rep, CATALOG))
        self.assertNotIn("weird|name", body)
        self.assertIn("weird\\|name", body)


class ModelRunsTest(unittest.TestCase):
    def test_summarize_sorts_and_drops_empty_models(self):
        got = model_runs.summarize([("qwen3-8b", 12), (None, 4), ("", 2), ("llama-3.1-8b", None)])
        self.assertEqual(
            got,
            {"models": [{"slug": "llama-3.1-8b", "runs": 0}, {"slug": "qwen3-8b", "runs": 12}]},
        )


class ReportShapeTest(unittest.TestCase):
    def test_a_real_sync_report_round_trips_through_the_plan(self):
        rep = report(
            missing=[{"key": "qwen3.8-27b", "downloads": 1_000_000, "repos": ["Qwen/Qwen3.8-27B"]}],
            prune=[{"slug": "qwen3-8b", "name": "Qwen3-8B", "hf_repo": "Qwen/Qwen3-8B", "hf_downloads": 1, "runs": 0}],
        )
        plan = catalog_pr.build_plan(rep, CATALOG)
        self.assertEqual(json.loads(json.dumps(plan))["additions_count"], 1)
        self.assertEqual(plan["prune_count"], 1)


if __name__ == "__main__":
    unittest.main()
