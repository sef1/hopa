"""[FIX1 experimental copy of aw_agent_p3.py: settle guard + checked-aware stuck signature; model input unchanged]
AndroidWorld agent: HOPA's real AgentLoop (Kotlin, via hopa_rpc) + GGUF node ranker.

Configuration 'rules+node-ranker' (option a): the checkpoint ranks UI nodes only.
Fixed actions (scroll/back/home/open_app), text to type, app name and finish are NOT
taken from the checkpoint (it was trained with those as gold-only candidates).
Evaluator-only: task success checkers and gold labels never reach this agent.
"""
import json, re, os, time
from android_world.agents import base_agent
from android_world.env import json_action
from android_world.env import actuation
from android_world.env import adb_utils
import hopa_rpc, hashlib
import slider_rule
import cand_repair
import sys as _s0, os as _o0; _s0.path.insert(0, _o0.path.join(_o0.path.dirname(_o0.path.abspath(__file__)), "train_prep"))
from android_world.env import representation_utils as _ru
from aw_policy_p3 import PolicyState, rank_scores
import goal_rules
from scorer_client import Scorer, node_text

def build_inputs(goal, prior, all_recs):
    """Delegates to train_prep/shared_policy.py, the SAME function that built the training strings. all_recs = candidate records of every
    candidate of the observation (original order, window-tagged); the policy picks screen text and scored rows."""
    import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train_prep'))
    import shared_policy as sp
    return sp.prefix_texts(goal, prior, all_recs)

class AWDevice(hopa_rpc.Device):
    """Device adapter. Every observation is saved (screenshot + element table) and every action is
    logged with the element it resolved to, so index/coordinate/target consistency is auditable.
    Taps use coordinates taken from the SAME observation the ranker saw: AndroidWorld's
    execute_action(index=...) re-fetches a fresh UI state and indexes into that one (interface.py),
    which can reorder/shift between our stable get_state and the click."""
    EMPTY_RETRIES, EMPTY_SLEEP = 5, 1.0
    def __init__(self, env, pause=1.0, outdir=None):
        self.env, self.pause, self.els, self.prior, self.sigs, self.last_tap = env, pause, [], [], [], ""
        self.screen = (1080, 2400); self.outdir = outdir; self.nobs = 0; self.log = []; self.empty_retries = []
        self.obs_total = 0.0; self.exec_total = 0.0; self.n_obs = 0
        if outdir: os.makedirs(outdir, exist_ok=True)
    def _rec(self, **kw):
        kw["t"] = time.time(); self.log.append(kw)
        if self.outdir:
            with open(os.path.join(self.outdir, "actions.jsonl"), "a") as f: f.write(json.dumps(kw, default=str) + "\n")
    SETTLE_MIN, FAST_SETTLE_MIN, POLL, TIMEOUT, SYSTEM_PKGS = 2.0, 0.5, 0.5, 12.0, ("com.android.systemui",)
    CAND_MODE = "raw"   # raw: candidates from the raw forest (cand_repair.py); flat: AW leaf-flattened list (v1-v3 behaviour)
    def _cand_elements(self, st):
        """Target-independent candidates from the SAME state's raw forest. text(desc case)=descendant text; flags are the node's own."""
        cands, excl = cand_repair.build(st.forest, tuple(self.env.logical_screen_size)); out = []
        for c in cands:
            b = c["bbox"]
            e = _ru.UIElement(text=c["vis"] if c["text_source"] == "desc" else None, class_name=c["full_cls"], bbox_pixels=_ru.BoundingBox(b[0], b[2], b[1], b[3]),
                              is_clickable=c["clickable"], is_long_clickable=c["long_clickable"], is_editable=c["editable"], is_scrollable=c["scrollable"],
                              is_enabled=c["enabled"], is_checked=c["checked"], is_focused=c["focused"], is_visible=True, package_name=c["pkg"],
                              resource_id=c["rid_full"] or None, metadata=dict(text_source=c["text_source"], rec=__import__("shared_policy").rec_from_cand(c)))
            if c["text_source"] == "own":   # keep the node's own fields separate, as in AW elements
                o = c["own"]; e.text, e.content_description, e.hint_text, e.tooltip = o["text"], o["content_description"], o["hint_text"], o["tooltip_text"]
            out.append(e)
        self.last_excluded = excl
        return out
    @staticmethod
    def _is_slider_elem(e):
        return "seekbar" in (e.class_name or "").lower()
    def _app_els(self, st):
        # Non-systemui elements, plus systemui SeekBars: Android's brightness dialog is a
        # com.android.systemui overlay, but its SeekBar is a legitimate action target, so it
        # must not read as an empty/invalid screen.
        return [e for e in st.ui_elements if e.package_name not in self.SYSTEM_PKGS or self._is_slider_elem(e)]
    def _fg_match(self, st):
        """Device-sync evidence only (never given to the policy): AndroidWorld's own foreground_activity_name vs the packages in
        the tree. True/False, or None if the foreground cannot be read. Used to keep waiting while a launched app's window is not yet in the tree."""
        try: fg = self.env.foreground_activity_name
        except Exception: fg = ""
        self.last_fg = fg
        if not fg: return None
        pkg = fg.split("/")[0]
        if pkg in {e.package_name for e in st.ui_elements}:
            return True
        # A system overlay (brightness slider) has a different package than the foreground
        # activity but is still a valid screen to act on.
        if any(self._is_slider_elem(e) for e in st.ui_elements):
            return True
        return False
    def foreground(self):
        """Cheap foreground-package read. The base Device.foreground() calls observe(),
        which re-runs the whole settle loop just to answer 'what app is showing'; _rank
        calls this once per scorer step (skill_v0 + skill_v1), so those redundant settle
        loops dominated wall time. This reads the same foreground AndroidWorld already
        exposes (used by _fg_match) with no observe()."""
        try:
            fg = self.env.foreground_activity_name
            return fg.split("/")[0] if fg else ""
        except Exception:
            return ""
    def observe(self):
        """AndroidWorld's forest is event-pushed and lags the screen (measured: obsval2: Settings appears in the forest ~1 s
        after open_app, Contacts' permission screen ~4 s, with an intermediate app window of 0 nodes; get_state(wait_to_stabilize)
        accepts the stale forest because it is identical on 3 reads). So after an action we wait at least SETTLE_MIN s, then poll
        until the tree has app (non-systemui) elements and is unchanged on two consecutive polls, up to TIMEOUT s."""
        t_act = getattr(self, "last_action_t", None); t0 = time.time(); tries = 0; _tobs = time.time()
        import settle_guard as _sg; self.last_extra = None
        # Action-aware settle window: open_app needs the full window (the a11y forest
        # lags 1-4 s); click / type / scroll settle faster. Also skip the wasted
        # immediate get_state() during the settle window.
        last_kind = self.prior[-1]["action_type"] if self.prior else None
        settle_min = self.SETTLE_MIN if last_kind in (None, "open_app") else self.FAST_SETTLE_MIN
        if t_act is not None and t0 - t_act < settle_min:
            time.sleep(settle_min - (t0 - t_act)); t0 = time.time()
        pre = getattr(self, "last_acc", None); guard = _sg.SettleGuard(pre, t_act, settle_min=settle_min, stable_gap=self.POLL, timeout=self.TIMEOUT, t_start=t0)
        st = self.env.get_state(wait_to_stabilize=False); first = None
        while True:
            B, P = _sg.tree_fp(st.forest), _sg.pix_fp(st.pixels)
            if first is None: first = dict(B=B, P=P, app_els=len(self._app_els(st)))
            app_ok = bool(self._app_els(st)) and self._fg_match(st) is not False
            done, verdict = guard.feed(time.time(), B, P, app_ok)
            if done: break
            tries += 1; time.sleep(self.POLL); st = self.env.get_state(wait_to_stabilize=False)
        if verdict == "stale_suspected":   # one bounded extra re-observe, log-only
            time.sleep(1.0); st2 = self.env.get_state(wait_to_stabilize=False); B2 = _sg.tree_fp(st2.forest)
            self.last_extra = dict(tree_changed_after_extra=(B2 != B)); st = st2 if B2 != B else st; B = _sg.tree_fp(st.forest); P = _sg.pix_fp(st.pixels)
        self.last_acc = dict(B=B, P=P); self.last_guard = dict(verdict=verdict, B=B, P=P, first_read=first, polls=len(guard.polls), extra=getattr(self, "last_extra", None))
        self.last_obs_waited = round(time.time() - t0, 2); self.last_obs_complete = bool(self._app_els(st))
        self.empty_retries.append(dict(guard=self.last_guard, polls=tries, waited=self.last_obs_waited, app_elements=len(self._app_els(st)), complete=self.last_obs_complete, foreground=getattr(self, 'last_fg', None), fg_match=self._fg_match(st)))
        self.flat_n = len(st.ui_elements)
        self.els = self._cand_elements(st) if self.CAND_MODE == "raw" else list(st.ui_elements)
        self.last_pixels = st.pixels  # retain the same stable frame so screenshot() reuses it (no second get_state)
        self.empty_retries[-1].update(cand_mode=self.CAND_MODE, flat_elements=self.flat_n, candidates=len(self.els),
                                      excluded_textless=len(getattr(self, "last_excluded", [])) if self.CAND_MODE == "raw" else None,
                                      scroll_only=sum(1 for e in self.els if self.CAND_MODE == "raw" and e.is_scrollable and not (e.is_clickable or e.is_long_clickable or e.is_editable)))
        sig = hashlib.md5(repr([(e.text, e.content_description, e.resource_id, e.is_checked, e.bbox_pixels and (e.bbox_pixels.x_min, e.bbox_pixels.y_min)) for e in self.els]).encode() + self.last_guard['B'].encode()).hexdigest()
        self.sigs.append(sig)
        w, h = self.env.logical_screen_size
        self.screen = (w, h)
        if self.outdir:
            n = self.nobs
            try:
                from PIL import Image
                Image.fromarray(st.pixels).save(os.path.join(self.outdir, f"obs{n:02d}.png"))
            except Exception as ex: self._rec(kind="screenshot_error", err=str(ex))
            tab = [dict(i=i, cls=e.class_name, text=e.text, desc=e.content_description, hint=e.hint_text, tip=e.tooltip, rid=e.resource_id,
                        pkg=e.package_name, clickable=e.is_clickable, scrollable=e.is_scrollable, editable=e.is_editable, visible=e.is_visible,
                        enabled=e.is_enabled, checked=e.is_checked, bbox=e.bbox_pixels and [e.bbox_pixels.x_min, e.bbox_pixels.y_min, e.bbox_pixels.x_max, e.bbox_pixels.y_max])
                   for i, e in enumerate(self.els)]
            json.dump(dict(obs=n, sig=sig, screen=[w, h], empty_retries=tries, elements=tab), open(os.path.join(self.outdir, f"obs{n:02d}.json"), "w"), default=str)
        self.nobs += 1
        kids = []
        for i, e in enumerate(self.els):
            b = e.bbox_pixels
            kids.append({"ref": f"i{i}", "type": e.class_name or "", "text": e.text or "",
                         "description": e.content_description or "", "id": e.resource_id or "",
                         "bounds": [int(b.x_min), int(b.y_min), int(b.x_max), int(b.y_max)] if b else None,
                         "clickable": bool(e.is_clickable or e.is_long_clickable), "enabled": e.is_enabled is not False,
                         "checked": bool(e.is_checked), "scrollable": bool(e.is_scrollable),
                         "visible": e.is_visible is not False, "focused": bool(e.is_focused), "children": []})
        # editable fields are flagged through type so the Kotlin side can see them
        for i, e in enumerate(self.els):
            if e.is_editable: kids[i]["type"] = (kids[i]["type"] or "") + "EditText"
        self.obs_total += time.time() - _tobs; self.n_obs += 1
        return {"width": w, "height": h, "app": (self.els[0].package_name if self.els else "") or "",
                "text": "", "tree": {"ref": "root", "type": "root", "children": kids}}
    def _idx(self, ref): return int(ref[1:]) if ref and ref.startswith("i") else None
    def _do(self, **kw):
        _t = time.time()
        action = json_action.JSONAction(**kw)
        if action.index is None and hasattr(self.env, "controller"):
            # interface.execute_action() does a full get_state() (a11y + pixels) before
            # actuation, but state.ui_elements is only read when action.index is set.
            # HOPA always passes explicit x/y/direction/app_name (never index), so the
            # dump is wasted work (4-7 extra get_state() calls per episode). Actuate
            # directly, and fall back to execute_action for stubs without .controller.
            actuation.execute_adb_action(action, [], self.env.logical_screen_size, self.env.controller)
        else:
            self.env.execute_action(action)
        self.exec_total += time.time() - _t; self.last_action_t = time.time()
    def _center(self, i):
        b = self.els[i].bbox_pixels
        return (int(b.center[0]), int(b.center[1])) if b is not None else None
    def tap(self, ref, x, y):
        i = self._idx(ref); c = None
        if i is not None and i < len(self.els):
            e = self.els[i]; c = self._center(i)
            st = getattr(self, "slider_target", None)
            if st and st.get("ref") == ref and slider_rule.is_slider(e.class_name):
                self._slide(i, st["level"]); return
            self.last_tap = node_text({"text": e.text, "content_description": e.content_description})
        cx, cy = c if c else (x, y)
        self._rec(kind="tap", obs=self.nobs - 1, ref=ref, hopa_xy=[x, y], used_xy=[cx, cy], bbox_center=c, hopa_matches_center=bool(c and x is not None and abs(c[0]-x) <= 2 and abs(c[1]-y) <= 2),
                  text=(self.els[i].text if c else None), desc=(self.els[i].content_description if c else None), rid=(self.els[i].resource_id if c else None), sig=self.sigs[-1])
        self._do(action_type="click", x=cx, y=cy)
        self.prior.append({"action_type": "click", "x": cx, "y": cy})
    def _slide(self, i, level):
        """Drag a SeekBar (element index i) horizontally to `level` (0..1) instead of a
        center tap, which would land it at ~50%."""
        e = self.els[i]
        b = e.bbox_pixels
        if b is None:
            return
        (sx, sy), (ex, ey) = slider_rule.slide_plan([b.x_min, b.y_min, b.x_max, b.y_max], level)
        # Clamp the overshoot to the display so the adb swipe coordinates stay valid.
        w, h = self.env.logical_screen_size
        sx = max(0, min(int(w) - 1, int(sx))); sy = max(0, min(int(h) - 1, int(sy)))
        ex = max(0, min(int(w) - 1, int(ex))); ey = max(0, min(int(h) - 1, int(ey)))
        self._rec(kind="slide", obs=self.nobs - 1, ref="i%d" % i, level=level, from_xy=[sx, sy], to_xy=[ex, ey], sig=self.sigs[-1])
        self.swipe(sx, sy, ex, ey)
        self.last_tap = node_text({"text": e.text, "content_description": e.content_description})
        self.slider_slid = getattr(self, "slider_slid", set()) | {"i%d" % i}
    def _brightness_value(self):
        """Read-only `settings get system screen_brightness` (the exact int the AndroidWorld
        brightness checker evaluates). Returns int or None on any failure. Never writes."""
        try:
            from android_env.proto import adb_pb2
            resp = adb_utils.issue_generic_request(['shell', 'settings', 'get', 'system', 'screen_brightness'], self.env.controller)
            if resp.status != adb_pb2.AdbResponse.Status.OK:
                return None
            return int(resp.generic.output.decode().strip())
        except Exception:
            return None
    def type(self, text, ref):
        i = self._idx(ref); c = self._center(i) if i is not None and i < len(self.els) else None
        self._rec(kind="type", obs=self.nobs - 1, ref=ref, text_len=len(text), used_xy=c, sig=self.sigs[-1])
        if c: self._do(action_type="input_text", text=text, x=c[0], y=c[1], clear_text=True)
        else: self._do(action_type="input_text", text=text, clear_text=True)
        self.prior.append({"action_type": "input_text", "text": text})
    def swipe(self, x1, y1, x2, y2):
        # Preserve the explicit (x1, y1) -> (x2, y2) coordinates: the old path discarded
        # them and re-derived a direction, which turned a VLM/slider drag into an
        # un-targeted whole-screen scroll. A coordinate swipe keeps ScrollGeometry's
        # full-screen scroll:down/up working AND lets a slider drag land on its real y.
        if all(v is not None for v in (x1, y1, x2, y2)):
            cmd = adb_utils.generate_swipe_command(int(x1), int(y1), int(x2), int(y2), 500)
            adb_utils.issue_generic_request(cmd, self.env.controller)
            self._rec(kind="swipe", obs=self.nobs - 1, hopa_swipe=[x1, y1, x2, y2])
            self.prior.append({"action_type": "swipe", "x1": x1, "y1": y1, "x2": x2, "y2": y2})
            self.last_action_t = time.time()
        else:
            # Defensive: the Kotlin ui.swipe / ui.scroll always supplies coordinates, so this
            # branch should not run. Avoid the None arithmetic of the old direction derivation.
            self._rec(kind="swipe_skip", obs=self.nobs - 1, reason="missing coordinates")
    def back(self): self._rec(kind="back", obs=self.nobs - 1); self._do(action_type="navigate_back"); self.prior.append({"action_type": "navigate_back"})
    def home(self): self._rec(kind="home", obs=self.nobs - 1); self._do(action_type="navigate_home"); self.prior.append({"action_type": "navigate_home"})
    def launch(self, app): self._rec(kind="open_app", obs=self.nobs - 1, app=app); self._do(action_type="open_app", app_name=app); self.prior.append({"action_type": "open_app", "app_name": app})

class HopaAWAgent(base_agent.EnvironmentInteractingAgent):
    """Rules+node-ranker configuration. Sources are goal-string rules (goal_rules.py);
    unsupported cases are recorded in result data, never silently dropped."""
    def __init__(self, env, bin_path, server=None, gguf=None, max_steps=10, name="hopa_loop_gguf_nodes"):
        super().__init__(env, name)
        self.bin, self.max_steps = bin_path, max_steps
        # server/gguf are optional so the VLM-only path does not spawn the
        # scorer_server child process at all.
        self.scorer = Scorer(server, gguf, 4) if server and gguf else None
        self.dev = None
    def set_max_steps(self, n):
        super().set_max_steps(n); self.max_steps = n
    def _label(self, i):
        e = self.dev.els[i]
        return " ".join(x for x in (e.text, e.content_description, e.hint_text, e.resource_id) if x)
    def _nodes(self, req):
        out = {}
        for c in req["candidates"]:
            if c["kind"] != "node": continue
            i = int(c["ref"][1:]); e = self.dev.els[i]
            out[c["ref"]] = dict(node_text=node_text({"text": e.text, "content_description": e.content_description,
                "hint_text": e.hint_text, "tooltip_text": e.tooltip, "resource_id": e.resource_id}), scrollable=bool(e.is_scrollable),
                tap_ok=(True if self.dev.CAND_MODE != "raw" else bool(e.is_clickable or e.is_long_clickable or e.is_editable)))
        return out
    def _rank(self, req):
        nodes = self._nodes(req); goal = req["goal"]
        self.state.last_tap_label = self.dev.last_tap
        self.state.last_action_kind = {"click": "tap", "input_text": "type"}.get((self.dev.prior[-1]["action_type"] if self.dev.prior else ""), (self.dev.prior[-1]["action_type"] if self.dev.prior else ""))
        if any(a.get("action_type") == "input_text" for a in self.dev.prior):
            self.state.typed_any = True  # covers VLM-typed text too, not just _text()
        self.state.sigs = list(self.dev.sigs)
        def ranker(cs):
            import shared_policy as sp
            recs = [e.metadata["rec"] for e in self.dev.els]
            v = sp.step_view(recs)              # the SAME P1 function as training: scored node rows in canonical order, then the 7 fixed rows
            g, h, s = build_inputs(goal, self.dev.prior, recs)
            rows = v["rows"]; assert len(rows) == len(v["scored"]) + 7
            self.last_inputs = dict(goal=g, hist=h, screen=s, cands=rows)
            sc = self.scorer.score(g, h, s, rows)
            by_ref = {"i%d" % idx: sc[j] for j, idx in enumerate(v["scored"])}
            missing = [c["ref"] for c in cs if c["ref"] not in by_ref]
            if missing: raise RuntimeError("ranked candidates not among P1 scored rows: %s" % missing)   # fail loud, no silent NEG
            node = [by_ref[c["ref"]] for c in cs]; fixed = sc[len(v["scored"]):]
            self.rank_log.append(dict(step=req["step"], inputs=self.last_inputs, scores=sc, refs=["i%d" % idx for idx in v["scored"]], offered_refs=[c["ref"] for c in cs], scorer=dict(self.scorer.last)))
            return dict(node=node, fixed=fixed)
        return rank_scores(req, self.state, nodes, ranker, self.max_steps, self.app, n_elements=len([e for e in self.dev.els if e.package_name not in AWDevice.SYSTEM_PKGS or self._is_slider_elem(e)]),
                           obs_invalid=(not self.dev.last_obs_complete) or self.dev.empty_retries[-1].get('fg_match') is False,
                           allow_commit=getattr(self, "allow_commit", True))
    def _text(self, goal, ref):
        n_edit = sum(1 for e in self.dev.els if getattr(e, "is_editable", False))
        v = goal_rules.value_for_field(
            goal,
            self._label(int(ref[1:])),
            self.used,
            extra_slots=getattr(self, "_extracted_params", None),
            n_editable=n_edit,
        )
        if v is None: self.unsupported.append(dict(kind="text", ref=ref, label=self._label(int(ref[1:]))))
        else: self.used.add(v); self.state.typed_any = True
        return v
    def _app(self, goal):
        if self.app is None: self.unsupported.append(dict(kind="app"))
        return self.app
    def step(self, goal):
        self.ep = getattr(self, 'ep', -1) + 1; self.env.hide_automation_ui(); self.dev = AWDevice(self.env, outdir=(os.path.join(self.trace_dir, f'ep{self.ep}_' + re.sub(r'\W+', '_', goal)[:30]) if getattr(self, 'trace_dir', None) else None)); self.state = PolicyState(); self.rank_log = []; self.used = set(); self.unsupported = []
        self.app = goal_rules.app_for_goal(goal)
        r = hopa_rpc.run(self.bin, goal, self.dev, self._rank, self._text, lambda g: None, self._app, max_steps=self.max_steps)
        return base_agent.AgentInteractionResult(True, {"hopa": r["done"], "events": r["events"], "rc": r["rc"],
            "coverage": self.state.coverage, "unsupported": self.unsupported, "app_rule": self.app, "stderr_tail": r["stderr"][-500:], "trace_dir": self.dev.outdir, "rank_log": self.rank_log, "empty_retries": self.dev.empty_retries, "infra_failure": any(c.get("infra_failure") for c in self.state.coverage), "action_log": self.dev.log})
