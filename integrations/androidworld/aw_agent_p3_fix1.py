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
        self.prior_labels = {}
        self.last_tap_rid = None
        self.last_tap_was_picker = False
        self._last_tap_focus_info = None
        self._last_type_info = None
        self.screen = (1080, 2400); self.outdir = outdir; self.nobs = 0; self.log = []; self.empty_retries = []
        self.obs_total = 0.0; self.exec_total = 0.0; self.n_obs = 0
        self._apps_cache = None
        if outdir: os.makedirs(outdir, exist_ok=True)
    def _rec(self, **kw):
        kw["t"] = time.time(); self.log.append(kw)
        if self.outdir:
            with open(os.path.join(self.outdir, "actions.jsonl"), "a") as f: f.write(json.dumps(kw, default=str) + "\n")
    SETTLE_MIN, FAST_SETTLE_MIN, POLL, TIMEOUT, SYSTEM_PKGS = 2.0, 0.5, 0.5, 12.0, ("com.android.systemui",)
    TYPE_FOCUS_SLEEP, TYPE_CLEAR_SLEEP = 0.5, 0.3
    LAUNCH_RETRIES, A11Y_RETRIES, MAX_APPS = 2, 2, 100
    _KEYCODES = {"enter": "KEYCODE_ENTER", "menu": "KEYCODE_MENU"}
    _IGNORED_PKG_PREFIXES = ("com.android.internal.",)
    _IGNORED_PKG_SUBSTRS = (".overlay", ".auto_generated_rro")
    _PLACEHOLDER_TEXTS = frozenset({
        "type a message", "enter message", "text message", "message",
        "first name", "last name", "phone", "phone number", "email",
        "search", "search...", "title", "name", "file name", "filename",
        "untitled", "add title", "note title", "enter text", "start typing",
        "write something", "type here",
    })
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
        st = self._get_state_with_recovery(); first = None
        while True:
            B, P = _sg.tree_fp(st.forest), _sg.pix_fp(st.pixels)
            if first is None: first = dict(B=B, P=P, app_els=len(self._app_els(st)))
            app_ok = bool(self._app_els(st)) and self._fg_match(st) is not False
            done, verdict = guard.feed(time.time(), B, P, app_ok)
            if done: break
            tries += 1; time.sleep(self.POLL); st = self._get_state_with_recovery()
        if verdict == "stale_suspected":   # one bounded extra re-observe, log-only
            time.sleep(1.0); st2 = self._get_state_with_recovery(); B2 = _sg.tree_fp(st2.forest)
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
    def _get_state_with_recovery(self):
        last_err = None
        for attempt in range(self.A11Y_RETRIES + 1):
            try:
                return self.env.get_state(wait_to_stabilize=False)
            except Exception as exc:
                last_err = exc
                if attempt >= self.A11Y_RETRIES:
                    raise
                self._rec(kind="a11y_retry", obs=self.nobs, attempt=attempt + 1, err=str(exc))
                time.sleep(self.POLL)
        raise last_err
    def _center(self, i):
        b = self.els[i].bbox_pixels
        return (int(b.center[0]), int(b.center[1])) if b is not None else None
    _PICKER_RID_HINTS = (
        "date_picker", "datepicker", "time_picker", "timepicker",
        "numberpicker", "material_timepicker", "material_calendar",
        "mtrl_picker", "mtrl_calendar", "month_navigation",
        "calendar_view", "radial_picker", "day_picker",
    )
    _PICKER_CLS_HINTS = (
        "datepicker", "timepicker", "numberpicker",
        "calendarview", "radialtimepickerview", "daypickerview",
    )

    def _clear_last_tap(self):
        self.last_tap = None
        self.last_tap_rid = None
        self.last_tap_was_picker = False
        self._last_tap_focus_info = None
        self._last_type_info = None

    def _is_picker_confirm(self, e):
        if e is None:
            return False
        rid = (getattr(e, "resource_id", None) or "").lower()
        if any(h in rid for h in self._PICKER_RID_HINTS):
            return True
        label = (node_text({"text": getattr(e, "text", None), "content_description": getattr(e, "content_description", None)}) or "").strip().lower()
        if label not in ("ok", "done", "confirm"):
            return False
        for el in getattr(self, "els", ()) or ():
            el_rid = (getattr(el, "resource_id", None) or "").lower()
            el_cls = (getattr(el, "class_name", None) or "").lower()
            if any(h in el_rid for h in self._PICKER_RID_HINTS) or any(h in el_cls for h in self._PICKER_CLS_HINTS):
                return True
        return False

    def _resolve_xy(self, ref, x, y):
        i = self._idx(ref); c = None; e = None
        if i is not None and i < len(self.els):
            e = self.els[i]; c = self._center(i)
            self.last_tap = node_text({"text": e.text, "content_description": e.content_description})
            self.last_tap_rid = getattr(e, "resource_id", None) or None
            self.last_tap_was_picker = self._is_picker_confirm(e)
        cx, cy = c if c else (x, y)
        return e, i, c, cx, cy
    def _tap_like(self, kind, ref, x, y):
        e, _i, c, cx, cy = self._resolve_xy(ref, x, y)
        if e is None and x is not None and y is not None:
            snap_fn = getattr(self, "_snap_tap_fn", None)
            if callable(snap_fn):
                try:
                    snap_res = snap_fn(getattr(self, "els", None), [int(x), int(y)])
                except Exception:
                    snap_res = None
                if snap_res and len(snap_res) >= 4:
                    snapped_xy, matched_el, snapped_ref, matched_label = snap_res[:4]
                    if (
                        matched_el is not None
                        and getattr(matched_el, "is_visible", True) is not False
                        and not self._is_slider_elem(matched_el)
                    ):
                        e = matched_el
                        if snapped_xy and len(snapped_xy) == 2:
                            cx, cy = int(snapped_xy[0]), int(snapped_xy[1])
                        if snapped_ref and not ref:
                            ref = snapped_ref
                        label = (matched_label or node_text({
                            "text": getattr(matched_el, "text", None),
                            "content_description": getattr(matched_el, "content_description", None),
                        }) or "").strip()
                        self.last_tap = label
                        self.last_tap_rid = getattr(matched_el, "resource_id", None) or None
                        self.last_tap_was_picker = self._is_picker_confirm(matched_el)
                        c = (cx, cy) if (cx is not None and cy is not None) else c
        if kind == "tap" and e is None:
            # Coordinate-only tap (e.g. VLM fallback with ref=None and no snap match):
            # never retain a stale ref-tap label like a dialog "OK" across subsequent steps.
            self._clear_last_tap()
        if cx is None or cy is None:
            raise ValueError(f"{kind} requires valid ref or (x, y); got ref={ref!r}, x={x!r}, y={y!r}")
        cx, cy = int(cx), int(cy)
        tap_focus_label = ""
        is_empty_ed = False
        if e is not None:
            tap_focus_label = (
                (self.last_tap or "").strip()
                or (getattr(e, "hint_text", None) or "").strip()
                or ((getattr(e, "resource_id", None) or "").rsplit("/", 1)[-1].strip())
            )
            cur_txt = (getattr(e, "text", None) or "").strip()
            hint_txt = (getattr(e, "hint_text", None) or "").strip()
            is_empty_ed = (not cur_txt) or (bool(hint_txt) and cur_txt.lower() == hint_txt.lower())
        self._last_tap_focus_info = {
            "ref": ref,
            "label": tap_focus_label or (ref or ""),
            "was_focused_empty_editable": bool(
                e is not None
                and getattr(e, "is_editable", False)
                and getattr(e, "is_focused", False)
                and is_empty_ed
            ),
            "step": self.nobs,
        }
        self._last_type_info = None
        self._rec(
            kind=kind, obs=self.nobs - 1, ref=ref, hopa_xy=[x, y], used_xy=[cx, cy], bbox_center=c,
            hopa_matches_center=bool(c and x is not None and abs(c[0] - x) <= 2 and abs(c[1] - y) <= 2),
            text=(e.text if (e is not None and c) else None),
            desc=(e.content_description if (e is not None and c) else None),
            rid=(e.resource_id if (e is not None and c) else None),
            sig=self.sigs[-1] if self.sigs else None,
        )
        action_type = "click" if kind == "tap" else kind
        self._do(action_type=action_type, x=cx, y=cy)
        prior_idx = len(self.prior)
        self.prior.append({"action_type": action_type, "x": cx, "y": cy})
        if e is not None and self.last_tap:
            self.prior_labels[prior_idx] = self.last_tap
    def tap(self, ref, x, y):
        i = self._idx(ref)
        if i is not None and i < len(self.els):
            e = self.els[i]
            st = getattr(self, "slider_target", None)
            if st and st.get("ref") == ref and slider_rule.is_slider(e.class_name):
                self._slide(i, st["level"]); return
        self._tap_like("tap", ref, x, y)
    def double_tap(self, ref, x, y):
        self._tap_like("double_tap", ref, x, y)
    def long_press(self, ref, x, y):
        self._tap_like("long_press", ref, x, y)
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
        self.last_tap_rid = getattr(e, "resource_id", None) or None
        self.last_tap_was_picker = False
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
    @classmethod
    def _is_multiline_editor(cls, e):
        if e is None:
            return False
        text = getattr(e, "text", None) or ""
        if "\n" in text or getattr(e, "is_scrollable", False):
            return True
        b = getattr(e, "bbox_pixels", None)
        if b is not None and (b.y_max - b.y_min) >= 240:
            return True
        rid = (getattr(e, "resource_id", None) or "").lower()
        return any(k in rid for k in ("content_editor", "note_editor", "document__fragment__edit__content"))
    @classmethod
    def _is_compact_numeric_input(cls, e, screen=(1080, 2400)):
        """True for compact 1-2 digit numeric chips (e.g. Material TimePicker hour/minute
        boxes) where KEYCODE_DEL on an empty box jumps focus to the previous field."""
        if e is None:
            return False
        cur = (getattr(e, "text", None) or "").strip()
        if not (1 <= len(cur) <= 2 and cur.isdigit()):
            return False
        b = getattr(e, "bbox_pixels", None)
        if b is None:
            return False
        sw = max(1, int(screen[0] or 1080))
        w, h = b.x_max - b.x_min, b.y_max - b.y_min
        return 0 < w <= int(0.45 * sw) and 0 < h < 240
    @classmethod
    def _should_clear_before_type(cls, e):
        """Clear existing text only when replacing a placeholder/hint or single-line value;
        never wipe existing multi-line/note editor content or unknown targets (ref=None)."""
        if e is None:
            return False
        cur = (getattr(e, "text", None) or "").strip()
        if not cur:
            return False
        hint = (getattr(e, "hint_text", None) or "").strip()
        if hint and cur.lower() == hint.lower():
            return True
        desc = (getattr(e, "content_description", None) or "").strip()
        if desc and cur.lower() == desc.lower():
            return True
        if cur.lower() in cls._PLACEHOLDER_TEXTS:
            return True
        return not cls._is_multiline_editor(e)
    def _find_matching_element(self, ui_elements, target_el, target_xy):
        if not ui_elements:
            return None
        t_rid = getattr(target_el, "resource_id", None) if target_el is not None else None
        cands = [
            el for el in ui_elements
            if getattr(el, "is_editable", False) and getattr(el, "is_visible", True) is not False
        ]
        if not cands:
            cands = list(ui_elements)
        if t_rid:
            rid_hits = [el for el in cands if getattr(el, "resource_id", None) == t_rid]
            if len(rid_hits) == 1:
                return rid_hits[0]
            if rid_hits:
                cands = rid_hits
        if target_xy is not None:
            px, py = int(target_xy[0]), int(target_xy[1])
            hits = []
            for el in cands:
                b = getattr(el, "bbox_pixels", None)
                if b is not None and b.x_min <= px <= b.x_max and b.y_min <= py <= b.y_max:
                    area = max(1, (b.x_max - b.x_min) * (b.y_max - b.y_min))
                    hits.append((area, el))
            if hits:
                hits.sort(key=lambda t: t[0])
                return hits[0][1]
        focused = [el for el in cands if getattr(el, "is_editable", False) and getattr(el, "is_focused", False)]
        return focused[0] if focused else None

    def _verify_and_finish_clear(self, target_el, target_xy):
        if not hasattr(self.env, "get_state"):
            return
        try:
            st = self.env.get_state(wait_to_stabilize=False)
            matched = self._find_matching_element(getattr(st, "ui_elements", None), target_el, target_xy)
            rem = (getattr(matched, "text", None) or "").strip() if matched is not None else ""
            if rem:
                del_n = min(max(len(rem), 1), 32)
                del_cmd = ["shell", "input", "keyevent", "123"]
                for _ in range(del_n):
                    del_cmd.extend(["&&", "input", "keyevent", "67"])
                adb_utils.issue_generic_request(del_cmd, self.env.controller)
                time.sleep(self.TYPE_CLEAR_SLEEP)
        except Exception:
            pass

    def type(self, text, ref):
        i = self._idx(ref)
        e = self.els[i] if i is not None and i < len(self.els) else None
        c = self._center(i) if e is not None else None
        tap_xy = c or getattr(self, "_pending_vlm_tap_xy", None)
        clear = self._should_clear_before_type(e)
        self._rec(kind="type", obs=self.nobs - 1, ref=ref, text_len=len(text), used_xy=tap_xy, clear_text=clear,
                  sig=self.sigs[-1] if self.sigs else None)
        if hasattr(self.env, "controller"):
            _t = time.time()
            if tap_xy:
                adb_utils.tap_screen(int(tap_xy[0]), int(tap_xy[1]), self.env.controller)
                time.sleep(self.TYPE_FOCUS_SLEEP)
            if clear:
                if self._is_compact_numeric_input(e, self.screen):
                    # Select-all without KEYCODE_DEL: AndroidX Material TimePicker moves
                    # focus from minute back to hour on KEYCODE_DEL when emptied.
                    adb_utils.issue_generic_request(
                        ["shell", "input", "keycombination", "113", "29"],
                        self.env.controller,
                    )
                    time.sleep(self.TYPE_CLEAR_SLEEP)
                else:
                    adb_utils.issue_generic_request(
                        ["shell", "input", "keycombination", "113", "29", "&&", "input", "keyevent", "67"],
                        self.env.controller,
                    )
                    time.sleep(self.TYPE_CLEAR_SLEEP)
                    self._verify_and_finish_clear(e, tap_xy)
            if text:
                adb_utils.type_text(text, self.env.controller, timeout_sec=10)
            self.exec_total += time.time() - _t
            self.last_action_t = time.time()
        else:
            kw = {"action_type": "input_text", "text": text, "clear_text": clear}
            if tap_xy:
                kw["x"], kw["y"] = int(tap_xy[0]), int(tap_xy[1])
            self._do(**kw)
        self._clear_last_tap()
        self._last_tap_focus_info = None
        type_label = ""
        if e is not None:
            type_label = (
                (getattr(e, "hint_text", None) or "").strip()
                or (getattr(e, "content_description", None) or "").strip()
                or (getattr(e, "text", None) or "").strip()
                or ((getattr(e, "resource_id", None) or "").rsplit("/", 1)[-1].strip())
            )
        self._last_type_info = {
            "ref": ref,
            "label": type_label or (ref or ""),
            "text": text,
            "rid": (getattr(e, "resource_id", None) or "") if e is not None else "",
            "bbox": (
                [e.bbox_pixels.x_min, e.bbox_pixels.y_min, e.bbox_pixels.x_max, e.bbox_pixels.y_max]
                if (e is not None and getattr(e, "bbox_pixels", None) is not None)
                else None
            ),
            "step": self.nobs,
        }
        self.prior.append({"action_type": "input_text", "text": text})
    def swipe(self, x1, y1, x2, y2):
        # Preserve the explicit (x1, y1) -> (x2, y2) coordinates: the old path discarded
        # them and re-derived a direction, which turned a VLM/slider drag into an
        # un-targeted whole-screen scroll. A coordinate swipe keeps ScrollGeometry's
        # full-screen scroll:down/up working AND lets a slider drag land on its real y.
        if all(v is not None for v in (x1, y1, x2, y2)):
            cmd = adb_utils.generate_swipe_command(int(x1), int(y1), int(x2), int(y2), 500)
            adb_utils.issue_generic_request(cmd, self.env.controller)
            self._last_tap_focus_info = None
            self._last_type_info = None
            self._rec(kind="swipe", obs=self.nobs - 1, hopa_swipe=[x1, y1, x2, y2])
            self.prior.append({"action_type": "swipe", "x1": x1, "y1": y1, "x2": x2, "y2": y2})
            self.last_action_t = time.time()
        else:
            # Defensive: the Kotlin ui.swipe / ui.scroll always supplies coordinates, so this
            # branch should not run. Avoid the None arithmetic of the old direction derivation.
            self._rec(kind="swipe_skip", obs=self.nobs - 1, reason="missing coordinates")
    def back(self): self._clear_last_tap(); self._last_tap_focus_info = None; self._last_type_info = None; self._rec(kind="back", obs=self.nobs - 1); self._do(action_type="navigate_back"); self.prior.append({"action_type": "navigate_back"})
    def home(self): self._clear_last_tap(); self._last_tap_focus_info = None; self._last_type_info = None; self._rec(kind="home", obs=self.nobs - 1); self._do(action_type="navigate_home"); self.prior.append({"action_type": "navigate_home"})
    def press_key(self, key):
        k = (key or "").strip().lower()
        keycode = self._KEYCODES.get(k)
        if keycode is None:
            raise ValueError(f"Unsupported key: {key!r}")
        self._rec(kind="key", obs=self.nobs - 1, key=k, keycode=keycode)
        if hasattr(self.env, "controller"):
            _t = time.time()
            adb_utils.press_keyboard_generic(keycode, self.env.controller)
            self.exec_total += time.time() - _t
            self.last_action_t = time.time()
        elif k == "enter":
            self._do(action_type="keyboard_enter")
        else:
            raise RuntimeError("press_key('menu') requires env.controller")
        self._clear_last_tap()
        self._last_tap_focus_info = None
        self._last_type_info = None
        self.prior.append({"action_type": "keyboard_enter" if k == "enter" else "press_key", "key": k})
    @staticmethod
    def _pattern_package_labels():
        pkg_to_label = {}
        for pattern, activity in adb_utils._PATTERN_TO_ACTIVITY.items():
            pkg = adb_utils.extract_package_name(activity)
            if pkg and pkg not in pkg_to_label:
                pkg_to_label[pkg] = pattern.split("|")[0].strip()
        return pkg_to_label
    @classmethod
    def _is_ignored_package(cls, pkg):
        low = pkg.lower()
        return any(low.startswith(p) for p in cls._IGNORED_PKG_PREFIXES) or any(s in low for s in cls._IGNORED_PKG_SUBSTRS)
    def apps(self):
        if self._apps_cache is not None:
            return list(self._apps_cache)
        pkg_to_label = self._pattern_package_labels()
        installed = []
        if hasattr(self.env, "controller"):
            try:
                installed = list(adb_utils.get_all_package_names(self.env.controller))
            except Exception:
                installed = []
        out, seen = [], set()
        if installed:
            for pkg in installed:
                if pkg in pkg_to_label and pkg not in seen:
                    seen.add(pkg)
                    out.append({"package": pkg, "label": pkg_to_label[pkg]})
            for pkg in installed:
                if len(out) >= self.MAX_APPS:
                    break
                if pkg not in seen and not self._is_ignored_package(pkg):
                    seen.add(pkg)
                    out.append({"package": pkg, "label": pkg.rsplit(".", 1)[-1] or pkg})
        else:
            for pkg, label in pkg_to_label.items():
                if len(out) >= self.MAX_APPS:
                    break
                if pkg not in seen:
                    seen.add(pkg)
                    out.append({"package": pkg, "label": label})
        self._apps_cache = out
        return list(out)
    @staticmethod
    def _resolve_launch_activity(app):
        act = adb_utils.get_adb_activity(app)
        if act is not None:
            return act
        low = (app or "").strip().lower()
        for activity in adb_utils._PATTERN_TO_ACTIVITY.values():
            if adb_utils.extract_package_name(activity).lower() == low:
                return activity
        return None
    def launch(self, app):
        self._rec(kind="open_app", obs=self.nobs - 1, app=app)
        if hasattr(self.env, "controller"):
            _t = time.time()
            from android_env.proto import adb_pb2
            act = None if app in adb_utils._DEFAULT_URIS else self._resolve_launch_activity(app)
            last_err = None
            for attempt in range(self.LAUNCH_RETRIES):
                try:
                    if act is not None:
                        resp = adb_utils.start_activity(act, extra_args=[], env=self.env.controller, timeout_sec=10)
                        if resp.status == adb_pb2.AdbResponse.Status.OK:
                            last_err = None
                            break
                        last_err = RuntimeError(f"start_activity {act} returned status {resp.status}")
                    else:
                        adb_utils.launch_app(app, self.env.controller)
                        last_err = None
                        break
                except Exception as exc:
                    last_err = exc
                if attempt + 1 < self.LAUNCH_RETRIES:
                    time.sleep(0.5)
            if last_err is not None and act is not None:
                # Fall back to AndroidWorld's launch_app (monkey) if start_activity failed.
                adb_utils.launch_app(app, self.env.controller)
            elif last_err is not None:
                raise last_err
            self.exec_total += time.time() - _t
            self.last_action_t = time.time()
        else:
            self._do(action_type="open_app", app_name=app)
        self._clear_last_tap()
        self._last_tap_focus_info = None
        self._last_type_info = None
        self.prior.append({"action_type": "open_app", "app_name": app})

class HopaAWAgent(base_agent.EnvironmentInteractingAgent):
    """Rules+node-ranker configuration. Sources are goal-string rules (goal_rules.py);
    unsupported cases are recorded in result data, never silently dropped."""
    def __init__(self, env, bin_path, server=None, gguf=None, max_steps=10, name="hopa_loop_gguf_nodes"):
        super().__init__(env, name)
        self.bin, self.max_steps = bin_path, int(max_steps)
        super().set_max_steps(self.max_steps)
        # server/gguf are optional so the VLM-only path does not spawn the
        # scorer_server child process at all.
        self.scorer = Scorer(server, gguf, 4) if server and gguf else None
        self.dev = None
    def set_max_steps(self, n):
        n = int(n)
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
                tap_ok=(True if self.dev.CAND_MODE != "raw" else bool(e.is_clickable or e.is_long_clickable or e.is_editable)),
                editable=bool(e.is_editable))
        return out
    def _rank(self, req):
        nodes = self._nodes(req); goal = req["goal"]
        self.state.last_tap_label = self.dev.last_tap
        self.state.last_tap_rid = getattr(self.dev, "last_tap_rid", None) or ""
        self.state.last_tap_is_picker = bool(getattr(self.dev, "last_tap_was_picker", False))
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
