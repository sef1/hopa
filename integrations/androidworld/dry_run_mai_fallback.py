"""Mock / dry-run integration test demonstrating the full primary mmbert scorer +
MAI-UI-2B fallback loop through the real `awbridge` Kotlin AgentLoop and
printing structured JSONL runtime + response logs.

Usage:
  python dry_run_mai_fallback.py [--binary ../../apps/awbridge/app/build/install/awbridge/bin/awbridge.bat]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hopa_rpc
from mai_ui_client import MaiUiCompletion
from mai_ui_fallback import MaiUiConfig, MaiUiFallbackController
from runtime_logger import ModelRuntimeLogger, TimedScorer


def _make_dummy_png_bytes() -> bytes:
    try:
        from PIL import Image  # type: ignore

        buf = io.BytesIO()
        Image.new("RGB", (1080, 2400), color=(24, 32, 48)).save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        # Valid 1x1 PNG bytes fallback when Pillow is not installed
        return (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
            b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
        )


def _node(ref, type_="Button", text="", clickable=False, bounds=None):
    return {
        "ref": ref,
        "type": type_,
        "text": text,
        "clickable": clickable,
        "scrollable": False,
        "bounds": bounds or [0, 0, 100, 100],
        "children": [],
    }


class DryRunDevice(hopa_rpc.Device):
    def __init__(self):
        self.stage = 0
        self.log = []
        self.shot = _make_dummy_png_bytes()

    def observe(self):
        if self.stage == 0:
            kids = [
                _node("n1", text="Flights", clickable=True, bounds=[100, 200, 400, 300]),
                _node("n2", text="Clock", clickable=True, bounds=[100, 340, 400, 440]),
            ]
        elif self.stage == 1:
            kids = [
                _node("n3", "EditText", text="Destination", clickable=True, bounds=[80, 240, 960, 340]),
                _node("n4", text="Search", clickable=True, bounds=[80, 380, 960, 480]),
            ]
        else:
            kids = [_node("n5", "TextView", text="Flight LY315 TLV->LHR $420", bounds=[80, 500, 960, 620])]
        return {
            "width": 1080,
            "height": 2400,
            "app": "com.example.flights" if self.stage > 0 else "com.hopa.launcher",
            "text": "Flight LY315 TLV->LHR $420" if self.stage >= 2 else "",
            "tree": {"ref": "root", "type": "root", "children": kids},
        }

    def tap(self, ref, x, y):
        self.log.append(("tap", ref, x, y))
        self.stage = 1

    def type(self, text, ref):
        self.log.append(("type", text, ref))
        self.stage = 2

    def swipe(self, x1, y1, x2, y2):
        self.log.append(("swipe", x1, y1, x2, y2))

    def back(self):
        self.log.append(("back",))

    def home(self):
        self.log.append(("home",))

    def launch(self, app):
        self.log.append(("launch", app))
        self.stage = 1

    def screenshot(self):
        return self.shot


class _MockScorerEngine:
    def __init__(self, device: DryRunDevice):
        self.device = device
        self.last = {"prefix_tokens": 96}

    def score(self, goal_text, hist_text, screen_text, cand_texts):
        if self.device.stage == 0:
            # High-confidence primary hit on Flights
            return [9.0 if "node:n1" in c else 0.0 for c in cand_texts]
        # Low-confidence tie -> triggers MAI-UI-2B fallback
        return [0.0 for _ in cand_texts]


class _MockMaiUiClient:
    def __init__(self):
        self.calls = 0

    def complete(self, messages, images_b64, max_tokens=384, temperature=0.0, top_p=0.8, top_k=20):
        self.calls += 1
        if self.calls == 1:
            return MaiUiCompletion(
                text='<thinking>Type London into destination field</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"type","text":"London"}}</tool_call>',
                prefill_ms=192.4,
                decode_ms=340.8,
                prompt_tokens=512,
                generated_tokens=22,
                tokens_per_sec=64.55,
            )
        return MaiUiCompletion(
            text='<thinking>Flight result is displayed</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"answer","text":"Found flight LY315 TLV->LHR for $420."}}</tool_call>',
            prefill_ms=204.1,
            decode_ms=412.6,
            prompt_tokens=548,
            generated_tokens=28,
            tokens_per_sec=67.86,
        )


def run_dry_run(bin_path: str) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        log_path = os.path.join(tmp, "dry_run_telemetry.jsonl")
        logger = ModelRuntimeLogger(log_path=log_path)
        device = DryRunDevice()
        timed_scorer = TimedScorer(_MockScorerEngine(device), logger)
        vlm_ctrl = MaiUiFallbackController(
            vlm_client=_MockMaiUiClient(),
            config=MaiUiConfig(confidence_threshold=0.35, min_margin=0.10),
            telemetry=logger,
        )

        def scorer_rpc(req):
            step = int(req.get("step", 0))
            timed_scorer.set_context("dry-run-req-1", step)
            cands = [c["id"] for c in req["candidates"]]
            return timed_scorer.score(req["goal"], "", "", cands)

        def vlm_rpc(req):
            shot = device.screenshot() or b""
            return vlm_ctrl.decide(
                request_id="dry-run-req-1",
                goal=req["goal"],
                step=int(req.get("step", 0)),
                screenshot_bytes=shot,
                screen_width=int(req.get("width", 1080)),
                screen_height=int(req.get("height", 2400)),
                fallback_reason=req.get("reason", "low_confidence"),
            )

        res = hopa_rpc.run(
            bin_path,
            "Find flights to London",
            device,
            scorer_rpc,
            lambda g, r: None,
            lambda g: "Done",
            lambda g: None,
            max_steps=8,
            run_id="dry-run-req-1",
            vlm_source=vlm_rpc,
            vlm_fallback=True,
            confidence_threshold=0.35,
            min_margin=0.10,
        )

        print("=== DRY-RUN RESULT ===")
        print(json.dumps(res["done"], indent=2))
        print("=== DEVICE LOG ===")
        print(device.log)
        print("=== UNIFIED MODEL TELEMETRY LOGS (JSONL) ===")
        for rec in logger.records:
            print(json.dumps(rec))

        assert res["rc"] == 0, f"awbridge exited with rc={res['rc']} stderr={res['stderr']}"
        assert res["done"] and "LY315" in res["done"]["answer"], res["done"]
        roles = [r["model_role"] for r in logger.records]
        assert "primary_scorer" in roles and "fallback_vlm" in roles, roles
        print("DRY_RUN_OK")
        return 0


if __name__ == "__main__":
    default_bin = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..", "..", "apps", "awbridge", "app", "build", "install", "awbridge", "bin",
            "awbridge.bat" if os.name == "nt" else "awbridge",
        )
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default=default_bin)
    args = ap.parse_args()
    raise SystemExit(run_dry_run(args.binary))
