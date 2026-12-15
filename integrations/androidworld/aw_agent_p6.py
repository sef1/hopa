"""[P6: P5 agent + skill_v1 (flagged). NEW FILE; originals unchanged. DRAFT: imports android_world, cannot run offline here.]
Order inside _rank: P5 (ranker + p3 tiers + p4 guard + skill_v0) then skill_v1 if HOPA_SKILLS_V1=1.
HOPA_SKILLS_ALL_OFF=1 skips skill_v0 as well (scorer-alone column)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aw_agent_p5 as p5
import p4_set_toggle as st
import skill_v1_hook as hook
import skill_v1 as v1
import form_guard
from app_skills import controller as app_skills
from aw_policy_p3 import NEG
from p4_context import ForestCtx


class HopaAWAgentP6(p5.HopaAWAgentP5):
    def step(self, goal):
        self.tracker = v1.Tracker()
        self._app_skills = app_skills.AppSkills() if app_skills.enabled() else None
        proof = app_skills.MarkorProof(goal, getattr(self, 'markor_note_reader', None)) if self._app_skills else None
        if not hook.enabled():
            result = super().step(goal)
        else:
            import goal_rules
            orig = goal_rules.app_for_goal
            goal_rules.app_for_goal = v1.with_hint(orig, getattr(goal_rules, '_vocab', None))
            try:
                result = super().step(goal)
            finally:
                goal_rules.app_for_goal = orig
        if proof is not None:
            verdict = proof.finish()
            if verdict is not None:
                result.data['markor_verification'] = verdict
        return result

    def _rank(self, req):
        if os.environ.get('HOPA_SKILLS_ALL_OFF') == '1':
            import aw_agent_p4 as p4
            scores = p4.HopaAWAgentP4._rank(self, req)          # ranker + p3 + p4 guard only
            if self.rank_log:
                self.rank_log[-1]['skills'] = 'all_off'
            return scores
        skills = getattr(self, '_app_skills', None)
        if skills is not None:
            latest = self.dev.empty_retries[-1] if self.dev.empty_retries else {}
            app_rows = app_skills.rows_from_elements(self.dev.els)
            app_fg = self.dev.foreground()
            fresh = latest.get('complete') and latest.get('fg_match') is True
            before_allow_commit = getattr(self, 'allow_commit', True)
            if skills.suppress_commit(req['goal'], app_rows, app_fg, self.dev.last_tap,
                                      self.dev.prior, fresh=fresh, step=req['step']):
                self.allow_commit = False
            try:
                scores = super()._rank(req)
            finally:
                self.allow_commit = before_allow_commit
        else:
            scores = super()._rank(req)                          # + skill_v0
        forest = getattr(self.dev, 'last_forest', None)
        forest_ctx = ForestCtx(forest) if forest is not None else None
        nodes = self._nodes(req)
        for c in req['candidates']:
            if c['kind'] != 'node':
                continue
            e = self.dev.els[int(c['ref'][1:])]
            b = e.bbox_pixels
            rec = (e.metadata or {}).get('rec') or []
            nodes[c['ref']].update(bounds=[b.x_min, b.y_min, b.x_max, b.y_max] if b else None,
                                   cls=(e.class_name or '').split('.')[-1],
                                   uid=rec[6] if len(rec) > 6 else None,
                                   rid=getattr(e, 'resource_id', None),
                                   pkg=getattr(e, 'package_name', None))
        rows = p5.rows_from_nodes(nodes)
        sigs = list(self.dev.sigs)
        sig = sigs[-1] if sigs else None
        if len(sigs) >= 2 and self.state.last_action_kind:
            self.tracker.note(sigs[-2], self.state.last_action_kind, self.state.last_tap_label)
        # 25f91b6e records scrolls as "swipe" in prior; count both so MAX_SCROLLS
        # and Tracker.scrolled_on keep working when scrolling does change screens.
        scrolls_used = sum(1 for a in self.dev.prior if a.get('action_type') in ('scroll', 'swipe'))
        v0_dec = (self.rank_log[-1].get('skill_v0') if self.rank_log else None) or (
            self.state.coverage[-1].get('skill_v0') if self.state.coverage else None)
        if v0_dec and v0_dec.get('fallback_to_non_toggle'):
            toggle_status = 'non_toggle'
        elif v0_dec and v0_dec.get('status') == 'active':
            toggle_status = 'ok'
        else:
            seq_status = st.parse_goal_sequence(req['goal'])['status']
            toggle_status = 'ok' if seq_status == 'ok' else st.parse_goal(req['goal'])['status']
        scores, rec = hook.v1_hook(req['goal'], req, scores, rows, forest_ctx, self.tracker, sig, scrolls_used,
                                   toggle_status=toggle_status,
                                   foreground=self.dev.foreground())
        if self.state.coverage:
            self.state.coverage[-1]['skill_v1'] = rec
        if self.rank_log:
            self.rank_log[-1]['skill_v1'] = rec
        # Form guard: veto commit controls (Save/Done/Submit) + finish while any
        # editable field still has an unused typed value from the goal.
        used = {a.get("text") for a in self.dev.prior if a.get("action_type") == "input_text"}
        editable = [e for e in self.dev.els if getattr(e, "is_editable", False)]
        node_els = {"i%d" % i: e for i, e in enumerate(self.dev.els)}
        fg = form_guard.decide(
            req["goal"],
            req["candidates"],
            node_els,
            editable,
            used,
            scores=scores,
            extra_slots=getattr(self, "_extracted_params", None),
        )
        for k, v in fg["overrides"].items():
            scores[k] = v
        # Promote unfilled editable fields above the (vetoed) commit control so the
        # ranker types the pending value directly, with a coordinate. This avoids the
        # VLM fallback's un-targeted `type` corrupting the form. Skip a candidate an
        # earlier guard (p4 / skill_v0 / skill_v1) already vetoed to NEG: promotion
        # must never un-veto.
        for k, _val in fg.get("promote", {}).items():
            if scores[k] > NEG:
                scores[k] = max(scores[k], 1e6)
        if self.state.coverage:
            self.state.coverage[-1]["form_guard"] = fg
        if self.rank_log:
            self.rank_log[-1]["form_guard"] = fg
        # Slider rule: if the goal sets a slider level and a SeekBar is on screen,
        # promote that node so mmbert picks it, and record the slide target so
        # AWDevice.tap drags it instead of a center tap (which lands at ~50%).
        # After the slide, promote finish (don't re-slide the same bar forever).
        import slider_rule as _sl
        self.dev.slider_target = None
        _lvl = _sl.parse_target(req["goal"])
        if _lvl is not None:
            slid = getattr(self.dev, "slider_slid", set())
            fin = next((k for k, c in enumerate(req["candidates"]) if c["kind"] == "finish"), None)
            sk = None
            for k, c in enumerate(req["candidates"]):
                if c["kind"] != "node":
                    continue
                e = self.dev.els[int(c["ref"][1:])]
                if _sl.is_slider(e.class_name):
                    sk = k
                    break
            if sk is not None:
                ref = req["candidates"][sk]["ref"]
                if ref in slid:
                    # Already slid: for a brightness goal, read-only verify and finish only
                    # when the system value matches, else re-slide (a single drag can undershoot
                    # 255/1). Other sliders have no system value to read, so finish directly.
                    if "brightness" in req["goal"].lower():
                        target = 255 if _lvl >= 0.999 else (1 if _lvl <= 0.001 else int(round(_lvl * 255)))
                        cur = self.dev._brightness_value()
                        if cur is not None and cur == target:
                            if fin is not None:
                                scores[fin] = max(scores[fin], v1.FINISH_PROMOTE)
                        else:
                            self.dev.slider_target = {"ref": ref, "level": _lvl}
                            scores[sk] = max(scores[sk], 1e6)
                    elif fin is not None:
                        scores[fin] = max(scores[fin], v1.FINISH_PROMOTE)
                else:
                    # Promote even a non-clickable (NEG) SeekBar: a slider is draggable
                    # even when mmbert's tap_ok gate would have left it NEG.
                    self.dev.slider_target = {"ref": ref, "level": _lvl}
                    scores[sk] = max(scores[sk], 1e6)
        if skills is not None:
            scores, app_dec = skills.rank(
                goal=req['goal'], step=req['step'], candidates=req['candidates'], scores=scores,
                rows=app_rows, foreground=app_fg, prior=self.dev.prior, fresh=fresh,
                settled_no_effect=(latest.get('guard') or {}).get('verdict') == 'no_effect',
            )
            files = getattr(self, '_files_delete', None)
            if files is not None:
                cov = self.state.coverage[-1] if self.state.coverage else {}
                # Keep safety/step caps. Legacy UI-only delete completion is not proof for this skill.
                scores, phase = files.rank(candidates=req['candidates'], scores=scores, rows=app_rows,
                    forest=forest, foreground=app_fg, fresh=bool(fresh), prior=self.dev.prior, step=req['step'],
                    settled_no_effect=(latest.get('guard') or {}).get('verdict') == 'no_effect',
                    hard_stop=cov.get('stop') in ('cap', 'observation_invalid', 'empty_tree'))
                app_dec['files_delete'] = phase
            if self.state.coverage:
                self.state.coverage[-1]['app_skills'] = app_dec
        return scores

    def _text(self, goal, ref):
        skills = getattr(self, '_app_skills', None)
        if skills is not None:
            proposed = skills.text(ref)
            if proposed is not None:
                self.used.add(proposed)
                self.state.typed_any = True
                return proposed
        return super()._text(goal, ref)
