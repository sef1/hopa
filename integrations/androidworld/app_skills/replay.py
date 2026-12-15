#!/usr/bin/env python3
"""Synthetic fixed-score comparisons and one unchanged recorded control."""
import ast
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

HARNESS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS))
from app_skills import controller, markor_note as markor
from app_verification.verify_skills import Evidence
from aw_policy_p3 import NEG, PolicyState, rank_scores

NAME = 'Weekend packing'
BODY = 'Pack the rain jacket.\nBring a snack.'
GOAL = f'Write a note in Markor called "{NAME}" with body: {BODY}'
FILES = 'com.google.android.documentsui'
SMS = 'com.google.android.apps.messaging'


def el(pkg, *, text='', rid='', cls='android.widget.TextView', edit=False, scroll=False, visible=True, enabled=True):
    return SimpleNamespace(package_name=pkg, resource_id=rid, text=text, content_description='',
                           class_name=cls, is_editable=edit, is_scrollable=scroll, is_visible=visible,
                           is_enabled=enabled, bbox_pixels=SimpleNamespace(x_min=0,x_max=20,y_min=0,y_max=20))


def markor_screen(content='', title=NAME, include_search=True):
    elems = [el(markor.PKG, text=title), el(markor.PKG, rid=markor.EDITOR, text=content, cls='android.widget.EditText', edit=True),
             el(markor.PKG, text='Save', rid=markor.SAVE, cls='android.widget.Button')]
    if include_search:
        elems.append(el(markor.PKG, text='Search', rid='search', cls='android.widget.EditText', edit=True))
    return controller.rows_from_elements(elems)


FORM = [{'kind':'node','ref':'i1','editable':True}, {'kind':'node','ref':'i2'},
        {'kind':'node','ref':'i3','editable':True}, {'kind':'finish'}]
LIST = [{'kind':'node','ref':'i1'}, {'kind':'scroll','id':'scroll:down'},
        {'kind':'scroll','id':'scroll:up'}, {'kind':'finish'}]
SWIPE = {'action_type':'swipe', 'x1':20, 'x2':20, 'y1':100, 'y2':10}


def base(candidates, node_vals, *, step=1, st=None, allow_commit=True, max_steps=12):
    st = st or PolicyState()
    nodes = {c['ref']:{'node_text':c['ref']} for c in candidates if c['kind']=='node'}
    def scorer(cs):
        return {'node': [node_vals[c['ref']] for c in cs], 'fixed':[0.10,0.95,-9,-9,-9,-9,-9]}
    return rank_scores({'candidates': candidates, 'step': step}, st, nodes, scorer, max_steps, None, allow_commit=allow_commit)


def rank(skills, candidates, scores, rows, fg, *, goal=GOAL, step=1, prior=(), fresh=True, no_effect=False):
    if skills is None:
        return list(scores), {}
    return skills.rank(goal=goal, step=step, candidates=candidates, scores=scores,
                       rows=rows, foreground=fg, prior=prior, fresh=fresh, settled_no_effect=no_effect)


def pick(scores):
    return max(range(len(scores)), key=scores.__getitem__)


def filename_dialog(name='', ext='.md', ok='OK'):
    return controller.rows_from_elements([
        el(markor.PKG, rid=markor.DIALOG_NAME, text=name, cls='android.widget.EditText', edit=True),
        el(markor.PKG, rid=markor.DIALOG_EXT, text=ext, cls='android.widget.EditText', edit=True),
        el(markor.PKG, rid=markor.POSITIVE_BUTTON, text=ok, cls='android.widget.Button'),
    ])


def real_timed_rank():
    # Compile just the actual wrapper method so this replay needs no AndroidEnv.
    source = ast.parse((HARNESS / 'aw_agent_mai_fallback.py').read_text())
    cls = next(x for x in source.body if isinstance(x, ast.ClassDef) and x.name == 'HopaAWAgentWithMaiFallback')
    fn = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == '_timed_rank')
    ns = {'query_goal': SimpleNamespace(is_query_goal=lambda _: False)}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(HARNESS / 'aw_agent_mai_fallback.py'), 'exec'), ns)
    return ns['_timed_rank']


def listings(pkg, *, clock='12:00', content='Folder A', scroll=True):
    return controller.rows_from_elements([el(pkg, cls='androidx.recyclerview.widget.RecyclerView', scroll=scroll),
        el(pkg, text=content), el('com.android.systemui', text=clock)])


def read_goal(before, after, *, post_at=22, post_ep='a', now=23):
    return markor.verified(markor.parse_create_goal(GOAL), episode='a', begin=0, stop=20, now=now,
                           before=Evidence(1,'a',before) if before is not None else None,
                           after=Evidence(post_at,post_ep,after) if after is not None else None)


class Replay(unittest.TestCase):
    def test_markor_pair_same_fixed_scores(self):
        skills = controller.AppSkills()
        rows = markor_screen()
        fixed = base(FORM, {'i1':0.1,'i2':0.9,'i3':-0.5})
        off, _ = rank(None, FORM, fixed, rows, markor.PKG)
        on, rec = rank(skills, FORM, fixed, rows, markor.PKG)
        self.assertEqual((pick(off), pick(on)), (1, 0))
        self.assertEqual(rec['markor'], 'fill_blank_editor')
        self.assertEqual(on[1], NEG)
        self.assertIsNone(skills.text('i3'))
        self.assertEqual(skills.text('i1'), BODY)
        self.assertIsNone(skills.text('i1'))
        # Explicit modeled UI response to input, not an observed emulator transition.
        post_on, _ = rank(skills, FORM, fixed, markor_screen(BODY), markor.PKG, step=2)
        self.assertEqual(pick(post_on), 1)
        self.assertEqual(read_goal({}, {NAME:''}).status, 'not_met')
        self.assertEqual(read_goal({}, {NAME:BODY}).status, 'verified')

    def test_markor_controls(self):
        fixed = [0.1,0.9,0.3,NEG]
        for rows, fg, goal, fresh, scores in [
            (markor_screen(BODY), markor.PKG, GOAL, True, fixed),
            (markor_screen(title='Different file'), markor.PKG, GOAL, True, fixed),
            (markor_screen(), 'other.app', GOAL, True, fixed),
            (markor_screen(), markor.PKG, 'Merge two notes.', True, fixed),
            (markor_screen(), markor.PKG, GOAL, False, fixed),
            (markor_screen(), markor.PKG, GOAL, True, [NEG,NEG,NEG,1e9]),
        ]:
            with self.subTest(title=rows[0]['text'], foreground=fg, fresh=fresh, goal=goal, scores=scores):
                s = controller.AppSkills()
                got, _ = rank(s, FORM, scores, rows, fg, goal=goal, fresh=fresh)
                self.assertEqual(got, scores)
                self.assertFalse(s.offer)

    def test_filename_dialog_ok_is_not_terminal_save(self):
        st = PolicyState()
        st.last_tap_label, st.last_action_kind, st.typed_any = 'OK', 'tap', True
        vals = {'i1':0.1,'i2':0.9,'i3':-0.5}
        skills = controller.AppSkills()
        prior = [{'action_type':'click'}]
        rows = markor_screen()
        self.assertTrue(skills.suppress_commit(GOAL, rows, markor.PKG, 'OK', prior, fresh=True))
        self.assertFalse(skills.suppress_commit(GOAL, rows, markor.PKG, 'Save', prior, fresh=True))
        self.assertFalse(skills.suppress_commit(GOAL, rows, markor.PKG, 'OK', prior, fresh=False))
        off = base(FORM, vals, st=st)
        self.assertEqual((pick(off), st.coverage[-1]['stop']), (3, 'commit'))
        on = base(FORM, vals, st=st, allow_commit=False)
        self.assertEqual(pick(rank(skills,FORM,on,rows,markor.PKG)[0]),0)
        capped = base(FORM, vals, st=st, allow_commit=False, max_steps=2)
        self.assertEqual((pick(rank(skills,FORM,capped,rows,markor.PKG)[0]), st.coverage[-1]['stop']), (3,'cap'))

    def test_titleless_editor_from_fresh_exact_dialog_transition(self):
        s = controller.AppSkills()
        goal = f'Create a new note in Markor named {NAME}.md with the following text: {BODY}'
        typed = {'action_type':'input_text', 'text':NAME}
        ok = {'action_type':'click', 'x':10, 'y':10}
        fixed = [0.1, 0.9, 0.3, NEG]
        blank = markor_screen(title='')
        rank(s, FORM, fixed, filename_dialog(), markor.PKG, goal=goal, step=1)
        rank(s, FORM, fixed, filename_dialog(NAME), markor.PKG, goal=goal, step=2, prior=[typed])
        self.assertTrue(s.suppress_commit(goal, blank, markor.PKG, 'OK', [typed, ok], fresh=True, step=3))
        st = PolicyState()
        st.last_tap_label, st.last_action_kind, st.typed_any = 'OK', 'tap', True
        vals = {'i1':0.1,'i2':0.9,'i3':-0.5}
        off = base(FORM, vals, step=3, st=st)
        self.assertEqual((pick(off), st.coverage[-1]['stop']), (3, 'commit'))
        on = base(FORM, vals, step=3, st=st, allow_commit=False)
        scores, verdict = rank(s, FORM, on, blank, markor.PKG, goal=goal, step=3, prior=[typed, ok])
        self.assertEqual((pick(scores), verdict['markor']), (0, 'fill_blank_editor'))
        self.assertEqual(s.text('i1'), BODY)
        self.assertIsNone(s.text('i1'))
        body = {'action_type':'input_text', 'text':BODY}
        after, verdict = rank(s, FORM, fixed, markor_screen(BODY, title=''), markor.PKG,
                              goal=goal, step=4, prior=[typed, ok, body])
        self.assertEqual((pick(after), verdict['markor']), (1, 'body_complete'))

    def test_titleless_binding_requires_complete_transaction(self):
        goal = f'Create a new note in Markor named {NAME}.md with the following text: {BODY}'
        fixed = [0.1, 0.9, 0.3, NEG]
        blank = markor_screen(title='')
        typing = {'action_type':'input_text', 'text':NAME}
        click = {'action_type':'click', 'x':10,'y':10}
        for scenario in ('wrong_extension', 'unknown_extension', 'wrong_name', 'prefilled', 'no_pre_dialog',
                         'invalid_dialog', 'skipped_observation', 'bad_tap', 'cancel_button', 'another_app',
                         'nonblank', 'still_in_dialog', 'title_stem_alone', 'non_type_action', 'multiple_editors'):
            with self.subTest(scenario=scenario):
                s = controller.AppSkills()
                if scenario != 'no_pre_dialog':
                    rank(s, FORM, fixed, filename_dialog(NAME if scenario == 'prefilled' else ''), markor.PKG, goal=goal, step=1)
                dlg = filename_dialog('Other' if scenario == 'wrong_name' else NAME,
                                      '.txt' if scenario == 'wrong_extension' else '.md',
                                      'Cancel' if scenario == 'cancel_button' else 'OK')
                if scenario == 'unknown_extension':
                    dlg = [r for r in dlg if r['rid'] != markor.DIALOG_EXT]
                prior = [dict(typing) if scenario != 'non_type_action' else click]
                rank(s, FORM, fixed, dlg, markor.PKG, goal=goal, step=2, prior=prior, fresh=scenario != 'invalid_dialog')
                prior += [dict(click, x=500) if scenario == 'bad_tap' else click]
                fg = 'other.app' if scenario == 'another_app' else markor.PKG
                rows = (markor_screen('preexisting', title='') if scenario == 'nonblank' else
                        blank + dlg if scenario == 'still_in_dialog' else
                        markor_screen(title=NAME) if scenario == 'title_stem_alone' else
                        blank+[blank[1]] if scenario == 'multiple_editors' else blank)
                step = 4 if scenario == 'skipped_observation' else 3
                if scenario == 'title_stem_alone':
                    # No matching positive tap, even though the stem is visible instead of the full name.
                    prior[-1] = dict(click, x=500)
                self.assertFalse(s.suppress_commit(goal, rows, fg, 'OK', prior, fresh=True, step=step))
                self.assertIsNone(s.text('i1'))
                self.assertEqual(rank(s, FORM, fixed, rows, fg, goal=goal, step=step, prior=prior)[0], fixed)

    def test_real_wrapper_cpu_dead_swipe_keeps_app_rank_scores(self):
        run = real_timed_rank()
        fixed = [0.72, 0.95, 0.10, NEG]
        s = controller.AppSkills()
        goal = 'Delete the requested file from the Android filesystem.'
        rows = listings(FILES)
        rank(s, LIST, fixed, rows, FILES, goal=goal, step=1)
        calls = []
        def score(req):
            calls.append(req['step'])
            return rank(s, LIST, fixed, rows, FILES, goal=goal, step=req['step'], prior=[SWIPE], no_effect=True)[0]
        agent = SimpleNamespace(vlm_controller=None, vlm_only=False, scorer=None,
                                dev=SimpleNamespace(prior=[SWIPE], sigs=['same','same']),
                                _prepare_param_slots=lambda _: None, _rank=score)
        req = {'goal':goal, 'step':2, 'candidates':LIST}
        scores = run(agent, req)
        self.assertEqual((calls, pick(scores), scores[1]), ([2], 0, NEG))
        agent._rank = lambda _: fixed
        self.assertEqual(run(agent, req), fixed)  # skills-off still has a viable CPU rank
        agent._rank = lambda _: [NEG, NEG, NEG, 1e9]
        self.assertEqual(pick(run(agent, req)), 3)  # preserve hard policy stop
        agent.vlm_controller = object()
        agent._rank = lambda _: self.fail('VLM-on dead-swipe routing changed')
        self.assertEqual(run(agent, req), {'fallback':True, 'fallback_reason':'unresolved_action'})
        agent.dev.sigs = ['before', 'changed']
        agent.state = SimpleNamespace(coverage=[{'stop':'cap'}])
        agent._rank = lambda _: [NEG, NEG, NEG, 1e9]
        self.assertEqual(pick(run(agent, req)), 3)  # productive swipe never takes dead-swipe handoff

    def test_no_partial_or_vetoed_editor_overwrite(self):
        for current, first in [('Pack the',0.1), ('',NEG)]:
            s = controller.AppSkills()
            got, status = rank(s, FORM, [first,0.9,0.3,NEG], markor_screen(current), markor.PKG)
            self.assertEqual(status['markor'], 'incomplete_body_no_safe_replacement')
            self.assertEqual(got[:2], [NEG,NEG])
            self.assertIsNone(s.text('i1'))

    def test_parse_and_verification(self):
        self.assertIsNotNone(markor.parse_create_goal('Create a new note in Markor named test.md with the following text: a'))
        for text in ['Copy a file in Markor', 'Create a note in Markor named ../bad.txt with text: foo',
                     'Create a note in Markor named a/b with text: foo', 'Write a note in Markor called x with body: ']:
            self.assertIsNone(markor.parse_create_goal(text))
        cases = [({}, {NAME:BODY}, {}, 'verified'), ({},{NAME:BODY.replace('\n','\r\n')},{},'verified'),
                 ({},{NAME:BODY[:-1]},{},'not_met'), ({},{'other':BODY},{},'not_met'),
                 ({NAME:'draft'},{NAME:BODY},{},'unverified'), (None,{NAME:BODY},{},'unverified'),
                 ({},None,{},'unverified'), ({},{NAME:BODY},{'post_at':19},'unverified'),
                 ({},{NAME:BODY},{'post_ep':'wrong'},'unverified'), ({},{NAME:BODY},{'now':29},'unverified'),
                 ({},{NAME:55},{},'unverified')]
        for before, after, kw, expected in cases:
            with self.subTest(expected=expected, kw=kw):
                self.assertEqual(read_goal(before,after,**kw).status, expected)

    def test_scroll_pair_and_progress(self):
        for pkg in (SMS, FILES):
            for content, no_effect, expected in [('Folder A',True,0),('Folder B',True,1),('Folder A',False,1)]:
                with self.subTest(pkg=pkg, content=content, stable=no_effect):
                    skills = controller.AppSkills()
                    fixed = base(LIST, {'i1':0.72})
                    self.assertEqual(pick(rank(skills,LIST,fixed,listings(pkg),pkg)[0]),1)
                    after = listings(pkg, clock='12:01',content=content)
                    off,_ = rank(None,LIST,fixed,after,pkg,step=2,prior=[SWIPE],no_effect=no_effect)
                    on,rec = rank(skills,LIST,fixed,after,pkg,step=2,prior=[SWIPE],no_effect=no_effect)
                    self.assertEqual((pick(off),pick(on)),(1,expected))
                    self.assertEqual(on[2:],off[2:])
                    self.assertEqual(rec['scroll_veto'], 'scroll:down' if expected==0 else None)

    def test_scroll_invalid_observation_missing_action_and_unrelated_app(self):
        for pkg, fresh, step, prior in [(FILES,False,2,[SWIPE]),(FILES,True,3,[SWIPE]),
                                         (FILES,True,2,[]),('other.app',True,2,[SWIPE])]:
            with self.subTest(pkg=pkg, fresh=fresh, step=step):
                skills = controller.AppSkills()
                fixed = base(LIST, {'i1':0.72})
                rank(skills,LIST,fixed,listings(pkg),pkg)
                self.assertEqual(rank(skills,LIST,fixed,listings(pkg),pkg,step=step,prior=prior,
                                      fresh=fresh,no_effect=True)[0],fixed)

    def test_shadow_adapter_uses_only_named_note_and_reports_no_content(self):
        times = iter(range(10))
        snapshots = iter(({}, {NAME:BODY}))
        seen = []
        def reader(name):
            seen.append(name)
            return next(snapshots)
        proof = controller.MarkorProof(GOAL, reader, clock=lambda: next(times))
        self.assertEqual(proof.finish(), {'status':'verified', 'reason':'new_file_and_body_match'})
        self.assertEqual(seen, [NAME, NAME])
        self.assertEqual(controller.MarkorProof(GOAL).finish()['status'], 'unverified')
        self.assertIsNone(controller.MarkorProof('Unrelated task', reader).finish())

    def test_recorded_wifi_nonterminal_and_flags(self):
        r = json.loads((HARNESS/'rank_step_obs02.jsonl').read_text().splitlines()[0])['rank']
        scores = r['scores']
        cands = [{'kind':'node','ref':ref} for ref in r['refs']]
        got, _ = rank(controller.AppSkills(), cands, scores, [], 'com.android.settings', goal='Turn Wi-Fi off.')
        self.assertEqual(got, scores)
        self.assertEqual(r['refs'][pick(got)],'i4')
        with patch.dict('os.environ',{'HOPA_APP_SKILLS':'1','HOPA_SKILLS_ALL_OFF':'0'}):
            self.assertTrue(controller.enabled())
        with patch.dict('os.environ',{'HOPA_APP_SKILLS':'1','HOPA_SKILLS_ALL_OFF':'1'}):
            self.assertFalse(controller.enabled())


if __name__ == '__main__':
    unittest.main(verbosity=2)
