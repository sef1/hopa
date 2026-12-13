"""[P4 guard-validation agent: aw_agent_p3_fix1 wiring + aw_policy_p4 (set_toggle bounded grammar + full-context forest binding).
New file; originals unchanged. Scorer, trained prefixes and ranker semantics unchanged: the guard only overrides scores after ranking.
Validation bounds: one 'Turn wifi off.' episode, 10 steps, 600 s episode cap, 30 s per-rank timeout (scorer killed and run aborted on breach),
forest mandatory (abort if unavailable). Evaluator-only: checkers and gold labels never reach this agent."""
import os, re, threading
from android_world.agents import base_agent
import aw_agent_p3_fix1 as base
from aw_agent_p3_fix1 import HopaAWAgent as BaseAgent
from aw_policy_p3 import PolicyState
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from aw_policy_p4 import rank_scores_p4
from p4_context import ForestCtx


class AWDeviceP4(base.AWDevice):
    """Adds forest retention for the guard's full-context binding; everything else unchanged."""

    def _cand_elements(self, st):
        self.last_forest = st.forest
        return super()._cand_elements(st)


class HopaAWAgentP4(BaseAgent):
    RANK_TIMEOUT = 30  # per-rank cap; breach kills the scorer process and aborts the run

    def _score_with_timeout(self, g, h, s, rows):
        box = {}
        def go():
            try: box["sc"] = self.scorer.score(g, h, s, rows)
            except Exception as ex: box["err"] = ex
        t = threading.Thread(target=go, daemon=True); t.start(); t.join(self.RANK_TIMEOUT)
        if t.is_alive():
            try:
                self.scorer.p.kill(); self.scorer.p.wait(timeout=5)
            except Exception: pass
            raise TimeoutError("per-rank timeout %ds exceeded; scorer process killed and reaped, run aborting" % self.RANK_TIMEOUT)
        if "err" in box: raise box["err"]
        return box["sc"]

    def _rank(self, req):
        nodes = self._nodes(req)
        for c in req["candidates"]:
            if c["kind"] != "node":
                continue
            e = self.dev.els[int(c["ref"][1:])]; b = e.bbox_pixels
            rec = (e.metadata or {}).get("rec") or []
            nodes[c["ref"]].update(bounds=[b.x_min, b.y_min, b.x_max, b.y_max] if b else None,
                                   cls=(e.class_name or "").split(".")[-1], uid=rec[6] if len(rec) > 6 else None)
        goal = req["goal"]
        self.state.last_tap_label = self.dev.last_tap
        self.state.last_action_kind = {"click": "tap", "input_text": "type"}.get(
            (self.dev.prior[-1]["action_type"] if self.dev.prior else ""),
            (self.dev.prior[-1]["action_type"] if self.dev.prior else ""))
        self.state.sigs = list(self.dev.sigs)
        forest = getattr(self.dev, "last_forest", None)
        if forest is None:
            raise RuntimeError("guard forest unavailable at step %s: aborting per validation bounds (fail-closed)" % req.get("step"))
        forest_ctx = ForestCtx(forest)
        def ranker(cs):
            import shared_policy as sp
            recs = [e.metadata["rec"] for e in self.dev.els]
            v = sp.step_view(recs)              # the SAME P1 function as training: scored node rows in canonical order, then the 7 fixed rows
            g, h, s = base.build_inputs(goal, self.dev.prior, recs)
            rows = v["rows"]; assert len(rows) == len(v["scored"]) + 7
            self.last_inputs = dict(goal=g, hist=h, screen=s, cands=rows)
            sc = self._score_with_timeout(g, h, s, rows)
            by_ref = {"i%d" % idx: sc[j] for j, idx in enumerate(v["scored"])}
            missing = [c["ref"] for c in cs if c["ref"] not in by_ref]
            if missing: raise RuntimeError("ranked candidates not among P1 scored rows: %s" % missing)   # fail loud, no silent NEG
            node = [by_ref[c["ref"]] for c in cs]; fixed = sc[len(v["scored"]):]
            self.rank_log.append(dict(step=req["step"], inputs=self.last_inputs, scores=sc, refs=["i%d" % idx for idx in v["scored"]],
                                      offered_refs=[c["ref"] for c in cs], scorer=dict(self.scorer.last)))
            return dict(node=node, fixed=fixed)
        return rank_scores_p4(req, self.state, nodes, ranker, self.max_steps, self.app,
                              n_elements=len([e for e in self.dev.els if e.package_name not in base.AWDevice.SYSTEM_PKGS or self.dev._is_slider_elem(e)]),
                              obs_invalid=(not self.dev.last_obs_complete) or self.dev.empty_retries[-1].get('fg_match') is False,
                              forest_ctx=forest_ctx,
                              allow_commit=getattr(self, "allow_commit", True))

    def step(self, goal):
        self.ep = getattr(self, 'ep', -1) + 1; self.env.hide_automation_ui()
        self.dev = AWDeviceP4(self.env, outdir=(os.path.join(self.trace_dir, 'ep%d_' % self.ep + re.sub(r'\W+', '_', goal)[:30]) if getattr(self, 'trace_dir', None) else None))
        self.state = PolicyState(); self.rank_log = []; self.used = set(); self.unsupported = []
        self.app = base.goal_rules.app_for_goal(goal)
        r = base.hopa_rpc.run(self.bin, goal, self.dev, self._rank, self._text, lambda g: None, self._app, max_steps=self.max_steps)
        return base_agent.AgentInteractionResult(True, {"hopa": r["done"], "events": r["events"], "rc": r["rc"],
            "coverage": self.state.coverage, "unsupported": self.unsupported, "app_rule": self.app, "stderr_tail": r["stderr"][-500:], "trace_dir": self.dev.outdir, "rank_log": self.rank_log, "empty_retries": self.dev.empty_retries, "infra_failure": any(c.get("infra_failure") for c in self.state.coverage), "action_log": self.dev.log})
