#!/usr/bin/env python3
"""Synthetic fixed-score comparisons and one unchanged recorded control."""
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
