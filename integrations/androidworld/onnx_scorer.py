"""Real mmBERT UI-action scorer via ONNX Runtime, in-process (no C++ subprocess).

Faithful Python port of the HOPA Android app's `MmBertScorer` + `TreeCandidates`
(`apps/android/engine/mmbert` and `core/agent/.../tree/TreeCandidates.kt`). It
loads the `mmbert_ui_scorer` checkpoint exported by DroidFlowBench
(`sef1/android-ui-action-scorer-mmbert-small`) and scores the simple pair

    "Goal: <goal> | Screen: <summary>"   vs   "<candidate-label>"

padded to 256 tokens, returning raw logits (one per candidate). This is the same
model and format the on-device `MmBertScorer` runs via ONNX Runtime — except here
it runs inside the Python harness process, so there is no child process and no
pipe: only a native ONNX Runtime call on the calling thread.

Model artifacts (see DroidFlowBench `models_export/mmbert_scorer/`):
  - mmbert_ui_scorer_fp32.onnx   (float32, exact)
  - mmbert_ui_scorer_int8.onnx   (dynamic-quantized, faster/smaller)
Tokenizer: `apps/android/engine/mmbert/src/main/assets/mmbert_tokenizer.json.gz`.
"""
from __future__ import annotations

import gzip
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

MAX_TOKENS = 256
MAX_LABEL = 120
MAX_SCREEN = 800
MAX_NODES = 29
VETO_FLOOR = -1e29

DEFAULT_ONNX = (
    r"C:\h00408159\projects\DroidFlowBench\models_export\mmbert_scorer\mmbert_ui_scorer_fp32.onnx"
)
DEFAULT_TOKENIZER = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..", "..", "apps", "android", "engine", "mmbert",
        "src", "main", "assets", "mmbert_tokenizer.json.gz",
    )
)


def clean(s: str) -> str:
    return " ".join(s.split())


def label_of(node: Dict) -> str:
    """First of text, description, resource-id tail, then class (as TreeCandidates)."""
    text = clean(str(node.get("text") or ""))
    if text:
        return text[:MAX_LABEL]
    desc = clean(str(node.get("description") or node.get("content_description") or ""))
    if desc:
        return desc[:MAX_LABEL]
    rid = str(node.get("id") or node.get("resource_id") or "")
    if rid:
        tail = rid.rsplit("/", 1)[-1]
        if tail:
            return tail[:MAX_LABEL]
    return clean(str(node.get("type") or ""))[:MAX_LABEL]


def summary_label(node: Dict) -> str:
    """Label for the screen summary; `type` only counts for interactive nodes
    (mirrors `TreeCandidates.summary`, so structural nodes like `root` are skipped)."""
    text = clean(str(node.get("text") or ""))
    if text:
        return text[:MAX_LABEL]
    desc = clean(str(node.get("description") or node.get("content_description") or ""))
    if desc:
        return desc[:MAX_LABEL]
    rid = str(node.get("id") or node.get("resource_id") or "")
    if rid:
        tail = rid.rsplit("/", 1)[-1]
        if tail:
            return tail[:MAX_LABEL]
    if node.get("clickable") or node.get("scrollable"):
        return clean(str(node.get("type") or ""))[:MAX_LABEL]
    return ""


def is_editable(node: Dict) -> bool:
    t = str(node.get("type") or "").lower()
    return any(k in t for k in ("edittext", "textfield", "autocomplete", "searchview"))


def type_payload(goal: str) -> str:
    lower = goal.lower()
    if " that " in lower and lower.index(" that ") + 6 < len(goal):
        return goal[lower.index(" that ") + 6:].strip()
    if " saying " in lower and lower.index(" saying ") + 8 < len(goal):
        return goal[lower.index(" saying ") + 8:].strip()
    return goal[:64]


def walk_nodes(tree: Dict) -> List[Dict]:
    """Flatten an observation tree into a list of nodes that carry a ref."""
    out: List[Dict] = []

    def visit(node: Dict) -> None:
        for child in node.get("children", []) or []:
            out.append(child)
            visit(child)

    visit(tree)
    return out


def build_summary(observation: Dict) -> str:
    """`label | label` over every visible labelled node; capped at 800 chars."""
    labels: List[str] = []

    def visit(node: Dict) -> None:
        if not node.get("visible", True):
            return
        lab = summary_label(node)
        if lab:
            labels.append(lab)
        for child in node.get("children", []) or []:
            visit(child)

    visit(observation.get("tree", {}))
    return " | ".join(labels)[:MAX_SCREEN]


def candidate_label(cand: Dict, ref_to_node: Dict[str, Dict], goal: str) -> str:
    """Map an awbridge `describe(c)` record to an mmbert-small candidate label.

    The awbridge `ScorerPolicy` sends {id, kind, ref, editable, direction}. The
    `mmbert_ui_scorer` checkpoint was trained on `click <label>`,
    `type <label>: <payload>`, `task complete done`, `navigate back` and
    `navigate home`. Node candidates map cleanly; the awbridge-only fixed actions
    (directional scrolls, open_app) are mapped to their nearest labels.
    """
    kind = cand.get("kind")
    if kind == "node":
        node = ref_to_node.get(cand.get("ref") or "", {})
        lab = label_of(node) or cand.get("id") or ""
        if cand.get("editable"):
            return f"type {lab}: {type_payload(goal)}"
        return f"click {lab}"
    if kind == "scroll":
        return clean(f"scroll {cand.get('direction') or ''}")
    if kind == "back":
        return "navigate back"
    if kind == "home":
        return "navigate home"
    if kind == "open_app":
        return "open app"
    if kind == "finish":
        return "task complete done"
    return cand.get("id") or ""


def softmax(logits: List[float]) -> List[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s if s > 0 else 1.0 / len(exps) for e in exps]


RISKY = (
    "send", "delete", "remove", "erase", "reset", "uninstall", "format",
    "buy", "pay", "purchase", "checkout", "confirm", "authorize",
    "call", "dial", "share", "post", "publish", "block", "report",
)
TYPING = (
    "type ", "enter ", "search ", "search for", "write ", "fill ",
    "message", "text ", "say ", "send ",
)


def is_risky(candidate: Dict) -> bool:
    text = f"{candidate.get('label', '')} {candidate.get('screenLabel', '')}".lower()
    return any(k in text for k in RISKY)


def wants_typing(goal: str) -> bool:
    return any(k in goal.lower() for k in TYPING)


def build_tree_candidates(goal: str, observation: Dict, max_nodes: int = MAX_NODES) -> List[Dict]:
    """Port of `TreeCandidates.build`: the candidate space `mmbert_ui_scorer` was trained
    on (click/type/scroll-down per node + `task complete done`/back/home)."""
    payload = type_payload(goal)
    out: List[Dict] = []
    added = 0

    def visit(node: Dict) -> None:
        nonlocal added
        if added >= max_nodes:
            return
        if not node.get("visible", True):
            return
        ref = node.get("ref") or ""
        lab = label_of(node)
        if ref and lab:
            bounds = node.get("bounds") or []
            x = (bounds[0] + bounds[2]) // 2 if len(bounds) >= 4 else 0
            y = (bounds[1] + bounds[3]) // 2 if len(bounds) >= 4 else 0
            if is_editable(node):
                out.append(dict(label=f"type {lab}: {payload}", kind="type", screenLabel=lab,
                                ref=ref, text=payload, x=x, y=y))
                added += 1
            if node.get("clickable") and added < max_nodes:
                out.append(dict(label=f"click {lab}", kind="tap", screenLabel=lab,
                                ref=ref, x=x, y=y))
                added += 1
            if node.get("scrollable") and added < max_nodes:
                out.append(dict(label=f"scroll down {lab}", kind="scroll", screenLabel=lab,
                                ref=ref, x=x, y=y))
                added += 1
        for child in node.get("children", []) or []:
            if added >= max_nodes:
                return
            visit(child)

    visit(observation.get("tree", {}))
    out.append(dict(label="task complete done", kind="done"))
    out.append(dict(label="navigate back", kind="back"))
    out.append(dict(label="navigate home", kind="home"))
    return out


def assess(scores: List[float], min_confidence: float, min_margin: float) -> Tuple[int, Optional[str]]:
    """Mirror of `ScorerConfidence.assess`: returns (bestIndex, missReason|None)."""
    finite = [i for i, v in enumerate(scores) if math.isfinite(v) and v > VETO_FLOOR]
    if not finite:
        return -1, "no_finite_scores"
    max_logit = max(scores[i] for i in finite)
    exps = [math.exp(scores[i] - max_logit) for i in finite]
    s = sum(exps)
    probs = [e / s if s > 0 else 1.0 / len(exps) for e in exps]
    best_local = max(range(len(probs)), key=lambda k: probs[k])
    top_prob = probs[best_local]
    runner_up = max((probs[k] for k in range(len(probs)) if k != best_local), default=0.0)
    margin = top_prob - runner_up
    if top_prob < min_confidence:
        return finite[best_local], "low_confidence"
    if len(finite) >= 2 and margin < min_margin:
        return finite[best_local], "low_margin"
    return finite[best_local], None


class OnnxMmbertScorer:
    """Real mmbert-small UI scorer backed by ONNX Runtime + the HF tokenizer."""

    def __init__(self, onnx_path: str = DEFAULT_ONNX, tokenizer_path: str = DEFAULT_TOKENIZER,
                 max_tokens: int = MAX_TOKENS):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if not os.path.isfile(onnx_path):
            raise FileNotFoundError(f"mmbert ONNX not found: {onnx_path}")
        if not os.path.isfile(tokenizer_path):
            raise FileNotFoundError(f"mmbert tokenizer not found: {tokenizer_path}")

        self.onnx_path = onnx_path
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        with gzip.open(tokenizer_path, "rt", encoding="utf-8") as fh:
            self.tokenizer = Tokenizer.from_str(fh.read())
        self.max_tokens = max_tokens

    def score(self, goal: str, screen: str, candidates: List[str]) -> List[float]:
        if not candidates:
            return []
        text_a = f"Goal: {goal} | Screen: {screen}"
        encodings = self.tokenizer.encode_batch(
            [(text_a, c) for c in candidates], add_special_tokens=True,
        )
        ids = np.zeros((len(candidates), self.max_tokens), dtype=np.int64)
        mask = np.zeros((len(candidates), self.max_tokens), dtype=np.int64)
        for i, enc in enumerate(encodings):
            n = min(len(enc.ids), self.max_tokens)
            ids[i, :n] = enc.ids[:n]
            mask[i, :n] = enc.attention_mask[:n]
        logits = self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        return np.asarray(logits).reshape(-1).tolist()

    def close(self) -> None:
        pass
