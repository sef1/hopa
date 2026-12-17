"""Offline unit tests for run_batch, compare_batch_results, and launch_batch."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import app_skills
import compare_batch_results as cbr
import launch_batch as lb
import run_batch


class RunBatchToolsTests(unittest.TestCase):
    def test_detect_quantization_env_and_gguf(self):
        self.assertEqual(run_batch.detect_quantization({"HOPA_MAI_UI_QUANTIZATION": "Q8_0"}), "Q8_0")
        self.assertEqual(
            run_batch.detect_quantization({"HOPA_MAI_UI_LLM_GGUF": r"C:\m\MAI-UI-2B.Q8_0.gguf"}),
            "Q8_0",
        )
        self.assertEqual(
            run_batch.detect_quantization({"HOPA_MAI_UI_LLM_GGUF": r"C:\m\MAI-UI-2B.Q4_K_M.gguf"}),
            "Q4_K_M",
        )

    def test_summarize_telemetry_deduplicates_vlm_records(self):
        recs = [
            {"step_index": 0, "model_role": "primary_scorer", "model_response": "s0"},
            {
                "step_index": 1,
                "model_role": "fallback_vlm",
                "model_response": '{"action":"click"}',
                "tokens_per_sec": 12.0,
                "prefill_ms": 8000.0,
                "decode_ms": 6000.0,
                "prompt_tokens": 1100,
                "total_runtime_ms": 14500.0,
                "fallback_reason": "unresolved_action",
            },
            {
                "step_index": 1,
                "model_role": "fallback_vlm",
                "model_response": '{"action":"click"}',
                "tokens_per_sec": 12.0,
                "prefill_ms": 8000.0,
                "decode_ms": 6000.0,
                "prompt_tokens": 1100,
                "total_runtime_ms": 14500.0,
                "fallback_reason": "unresolved_action",
            },
            {
                "step_index": 2,
                "model_role": "param_extractor",
                "model_response": '{"name":"A"}',
            },
        ]
        s = run_batch.summarize_telemetry_records(recs)
        self.assertEqual(s["vlm_calls"], 1)
        self.assertEqual(s["raw_vlm_records"], 2)
        self.assertEqual(s["param_extractor_calls"], 1)
        self.assertEqual(s["scorer_steps"], 1)
        self.assertEqual(s["mean_tokens_per_sec"], 12.0)
        self.assertEqual(s["fallback_reasons"], {"unresolved_action": 1})

    def test_build_task_result_record_and_parser(self):
        args = run_batch.build_arg_parser().parse_args(
            [
                "--tasks",
                "SystemWifiTurnOff",
                "--binary",
                "awbridge.bat",
                "--adb",
                "adb.exe",
                "--vlm-only",
                "--results-out",
                "out/res.jsonl",
            ]
        )
        self.assertTrue(args.vlm_only)
        self.assertEqual(args.results_out, "out/res.jsonl")

        rec = run_batch.build_task_result_record(
            task="SystemWifiTurnOff",
            result="PASS",
            is_successful=1.0,
            run_time_s=21.5,
            wall_time_s=22.1,
            steps=4,
            quant="Q4_K_M",
            vlm_only=False,
            seed=30,
            max_steps=15,
        )
        self.assertEqual(rec["result"], "PASS")
        self.assertEqual(rec["quant"], "Q4_K_M")
        self.assertEqual(rec["steps"], 4)
        self.assertEqual(rec["is_successful"], 1.0)


class CompareBatchResultsTests(unittest.TestCase):
    def test_compare_and_format_reports_deltas_and_transitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            b_path = os.path.join(tmp, "q8.results.jsonl")
            c_path = os.path.join(tmp, "q4.results.jsonl")
            out_md = os.path.join(tmp, "diff.md")
            with open(b_path, "w", encoding="utf-8") as fh:
                for row in (
                    {"task": "SystemWifiTurnOff", "result": "PASS", "run_time_s": 50.0, "steps": 5, "vlm_calls": 0, "param_extractor_calls": 0, "quant": "Q8_0"},
                    {"task": "MarkorDeleteNote", "result": "PASS", "run_time_s": 80.0, "steps": 4, "vlm_calls": 3, "param_extractor_calls": 0, "mean_tokens_per_sec": 10.5, "quant": "Q8_0"},
                    {"task": "FilesDeleteFile", "result": "FAIL", "run_time_s": 200.0, "steps": 11, "vlm_calls": 10, "param_extractor_calls": 0, "mean_tokens_per_sec": 10.5, "quant": "Q8_0"},
                ):
                    fh.write(json.dumps(row) + "\n")
            with open(c_path, "w", encoding="utf-8") as fh:
                for row in (
                    {"task": "SystemWifiTurnOff", "result": "PASS", "run_time_s": 40.0, "steps": 5, "vlm_calls": 0, "param_extractor_calls": 0, "quant": "Q4_K_M"},
                    {"task": "MarkorDeleteNote", "result": "FAIL", "run_time_s": 90.0, "steps": 6, "vlm_calls": 5, "param_extractor_calls": 0, "mean_tokens_per_sec": 16.0, "quant": "Q4_K_M"},
                    {"task": "FilesDeleteFile", "result": "PASS", "run_time_s": 140.0, "steps": 9, "vlm_calls": 8, "param_extractor_calls": 0, "mean_tokens_per_sec": 16.0, "quant": "Q4_K_M"},
                ):
                    fh.write(json.dumps(row) + "\n")

            rc = cbr.main(
                [
                    "--baseline",
                    b_path,
                    "--candidate",
                    c_path,
                    "--baseline-label",
                    "Q8_0",
                    "--candidate-label",
                    "Q4_K_M",
                    "--out",
                    out_md,
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out_md))
            with open(out_md, encoding="utf-8") as fh:
                md = fh.read()
            self.assertIn("Comparison: Q4_K_M vs Q8_0", md)
            self.assertIn("Newly passing (1):** FilesDeleteFile", md)
            self.assertIn("Newly failing (1):** MarkorDeleteNote", md)

            rc_reg = cbr.main(
                ["--baseline", b_path, "--candidate", c_path, "--exit-on-regression", "--format", "text"]
            )
            self.assertEqual(rc_reg, 1)


class LaunchBatchTests(unittest.TestCase):
    def test_resolve_tasks_and_slices(self):
        self.assertEqual(len(lb.DEFAULT_30_TASKS), 30)
        b1 = lb.resolve_tasks(slice_spec="0:15")
        b2 = lb.resolve_tasks(slice_spec="15:30")
        self.assertEqual(len(b1), 15)
        self.assertEqual(len(b2), 15)
        self.assertEqual(b1 + b2, list(lb.DEFAULT_30_TASKS))

    def test_build_batch_env_switches_quant_gguf(self):
        env_q4, ov_q4 = lb.build_batch_env(quant="Q4_K_M", telemetry_path="build/q4.tel.jsonl")
        self.assertEqual(ov_q4["HOPA_MAI_UI_QUANTIZATION"], "Q4_K_M")
        self.assertTrue(ov_q4["HOPA_MAI_UI_LLM_GGUF"].endswith("MAI-UI-2B.Q4_K_M.gguf"))
        self.assertEqual(env_q4["HOPA_TELEMETRY_LOG"], "build/q4.tel.jsonl")
        self.assertEqual(env_q4["NO_PROXY"], "127.0.0.1,localhost")

        _, ov_q8 = lb.build_batch_env(quant="Q8_0", telemetry_path="build/q8.tel.jsonl")
        self.assertEqual(ov_q8["HOPA_MAI_UI_QUANTIZATION"], "Q8_0")
        self.assertTrue(ov_q8["HOPA_MAI_UI_LLM_GGUF"].endswith("MAI-UI-2B.Q8_0.gguf"))

    def test_build_batch_env_defaults_off_and_mai_ui(self):
        _, ov = lb.build_batch_env(quant="Q4_K_M", telemetry_path="build/q4.tel.jsonl")
        self.assertEqual(ov["HOPA_APP_SKILLS"], "0")
        self.assertEqual(ov["HOPA_NON_GENERIC"], "0")
        self.assertEqual(ov["HOPA_VLM_BACKEND"], "mai_ui")
        self.assertNotIn("HOPA_HOLO_OPENAI_URL", ov)

    def test_build_batch_env_explicit_flags(self):
        _, ov = lb.build_batch_env(
            quant="Q4_K_M",
            telemetry_path="build/q4.tel.jsonl",
            app_skills=True,
            non_generic=True,
            vlm_backend="holo",
            holo_openai_url="http://127.0.0.1:8080/v1",
        )
        self.assertEqual(ov["HOPA_APP_SKILLS"], "1")
        self.assertEqual(ov["HOPA_NON_GENERIC"], "1")
        self.assertEqual(ov["HOPA_VLM_BACKEND"], "holo")
        self.assertEqual(ov["HOPA_HOLO_OPENAI_URL"], "http://127.0.0.1:8080/v1")

    def test_app_skills_is_enabled_from_build_batch_env(self):
        env_default, _ = lb.build_batch_env(quant="Q4_K_M", telemetry_path="build/q4.tel.jsonl")
        env_non_generic, _ = lb.build_batch_env(
            quant="Q4_K_M", telemetry_path="build/q4.tel.jsonl", non_generic=True
        )
        env_app_skills, _ = lb.build_batch_env(
            quant="Q4_K_M", telemetry_path="build/q4.tel.jsonl", app_skills=True
        )

        with mock.patch.dict(os.environ, env_default, clear=True):
            self.assertFalse(app_skills.is_enabled())
        with mock.patch.dict(os.environ, env_non_generic, clear=True):
            self.assertTrue(app_skills.is_enabled())
        with mock.patch.dict(os.environ, env_app_skills, clear=True):
            self.assertTrue(app_skills.is_enabled())

    def test_build_batch_env_holo_url_omitted_without_holo(self):
        _, ov = lb.build_batch_env(
            quant="Q4_K_M",
            telemetry_path="build/q4.tel.jsonl",
            vlm_backend="mai_ui",
            holo_openai_url="http://127.0.0.1:8080/v1",
        )
        self.assertNotIn("HOPA_HOLO_OPENAI_URL", ov)

    def test_build_batch_env_holo_url_omitted_when_none(self):
        _, ov = lb.build_batch_env(
            quant="Q4_K_M",
            telemetry_path="build/q4.tel.jsonl",
            vlm_backend="holo",
        )
        self.assertNotIn("HOPA_HOLO_OPENAI_URL", ov)

    def test_arg_parser_flags_default_off(self):
        args = lb.build_arg_parser().parse_args(["--quant", "Q4_K_M"])
        self.assertFalse(args.app_skills)
        self.assertFalse(args.non_generic)
        self.assertEqual(args.vlm_backend, "mai_ui")
        self.assertIsNone(args.holo_openai_url)

    def test_arg_parser_app_skills_non_generic_holo(self):
        args = lb.build_arg_parser().parse_args(
            ["--quant", "Q4_K_M", "--app-skills", "--non-generic", "--vlm-backend", "holo",
             "--holo-openai-url", "http://127.0.0.1:8080/v1"]
        )
        self.assertTrue(args.app_skills)
        self.assertTrue(args.non_generic)
        self.assertEqual(args.vlm_backend, "holo")
        self.assertEqual(args.holo_openai_url, "http://127.0.0.1:8080/v1")

    def test_launch_batch_env_defaults_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = lb.build_arg_parser().parse_args(
                ["--quant", "Q4_K_M", "--run-name", "q4_defaults", "--out-dir", tmp, "--dry-run"]
            )
            meta = lb.launch_batch(args)
            ov = meta["env_overrides"]
            self.assertEqual(ov["HOPA_APP_SKILLS"], "0")
            self.assertEqual(ov["HOPA_NON_GENERIC"], "0")
            self.assertEqual(ov["HOPA_VLM_BACKEND"], "mai_ui")
            self.assertNotIn("HOPA_HOLO_OPENAI_URL", ov)

    def test_launch_batch_env_explicit_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = lb.build_arg_parser().parse_args(
                [
                    "--quant",
                    "Q4_K_M",
                    "--run-name",
                    "q4_holo",
                    "--out-dir",
                    tmp,
                    "--dry-run",
                    "--app-skills",
                    "--non-generic",
                    "--vlm-backend",
                    "holo",
                    "--holo-openai-url",
                    "http://127.0.0.1:8080/v1",
                ]
            )
            meta = lb.launch_batch(args)
            ov = meta["env_overrides"]
            self.assertEqual(ov["HOPA_APP_SKILLS"], "1")
            self.assertEqual(ov["HOPA_NON_GENERIC"], "1")
            self.assertEqual(ov["HOPA_VLM_BACKEND"], "holo")
            self.assertEqual(ov["HOPA_HOLO_OPENAI_URL"], "http://127.0.0.1:8080/v1")

    def test_no_app_skills_wins_over_app_skills(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = lb.build_arg_parser().parse_args(
                [
                    "--quant",
                    "Q4_K_M",
                    "--run-name",
                    "q4_no_app_skills",
                    "--out-dir",
                    tmp,
                    "--dry-run",
                    "--app-skills",
                    "--no-app-skills",
                ]
            )
            meta = lb.launch_batch(args)
            ov = meta["env_overrides"]
            self.assertEqual(ov["HOPA_APP_SKILLS"], "0")
            self.assertEqual(ov["HOPA_NON_GENERIC"], "0")

    def test_no_app_skills_alone_keeps_flags_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = lb.build_arg_parser().parse_args(
                [
                    "--quant",
                    "Q4_K_M",
                    "--run-name",
                    "q4_no_app_skills_alone",
                    "--out-dir",
                    tmp,
                    "--dry-run",
                    "--no-app-skills",
                ]
            )
            meta = lb.launch_batch(args)
            ov = meta["env_overrides"]
            self.assertEqual(ov["HOPA_APP_SKILLS"], "0")
            self.assertEqual(ov["HOPA_NON_GENERIC"], "0")

    def test_dry_run_writes_launch_json_without_spawning(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = lb.build_arg_parser().parse_args(
                [
                    "--quant",
                    "Q4_K_M",
                    "--run-name",
                    "q4_smoke",
                    "--out-dir",
                    tmp,
                    "--slice",
                    "0:15",
                    "--dry-run",
                ]
            )
            meta = lb.launch_batch(args)
            self.assertTrue(meta["dry_run"])
            self.assertIsNone(meta["pid"])
            self.assertEqual(meta["task_count"], 15)
            self.assertTrue(os.path.isfile(meta["artifacts"]["launch_json"]))
            self.assertFalse(os.path.exists(meta["artifacts"]["log"]))
            with open(meta["artifacts"]["launch_json"], encoding="utf-8") as fh:
                saved = json.load(fh)
            self.assertEqual(saved["quant"], "Q4_K_M")
            self.assertIn("--results-out", saved["cmd"])

    def test_detached_launch_spawns_popen_and_records_pid(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_proc = mock.MagicMock()
            fake_proc.pid = 42424
            with mock.patch("launch_batch.os.path.exists", return_value=True), mock.patch(
                "launch_batch.subprocess.Popen", return_value=fake_proc
            ) as popen_mock:
                args = lb.build_arg_parser().parse_args(
                    [
                        "--quant",
                        "Q4_K_M",
                        "--run-name",
                        "q4_live",
                        "--out-dir",
                        tmp,
                        "--tasks",
                        "SystemWifiTurnOff,MarkorDeleteNote",
                    ]
                )
                meta = lb.launch_batch(args)
                self.assertEqual(meta["pid"], 42424)
                self.assertFalse(meta["dry_run"])
                popen_mock.assert_called_once()
                self.assertTrue(os.path.isfile(meta["artifacts"]["log"]))
                self.assertTrue(os.path.isfile(meta["artifacts"]["launch_json"]))


if __name__ == "__main__":
    unittest.main()
