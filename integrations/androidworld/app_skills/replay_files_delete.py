#!/usr/bin/env python3
"""Modeled DocumentsUI observations, fixed scores; no Android runtime/ADB."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app_skills import files_delete as f
from app_skills.files_emulator_reader import make_reader, _prove_primary
from aw_policy_p3 import NEG

P = 'com.google.android.documentsui'
NAME = 'example memo-2.txt'
FOLDER = 'Work notes'
ROOT = 'Internal storage'
GOAL = f'Delete the file {NAME} from the Android filesystem located in the {FOLDER} folder within the {ROOT} storage area.'


def node(i, rid, text='', kids=(), click=False, long=False, scroll=False, desc='', pkg=P):
    return NS(unique_id=i, package_name=pkg, view_id_resource_name=rid if ':' in rid else P+':id/'+rid,
              text=text, class_name="android.widget.Button" if click else "android.widget.TextView",
              content_description=desc, child_ids=list(kids), is_visible_to_user=True,
              is_clickable=click, is_long_clickable=long, is_enabled=True, is_editable=False, is_scrollable=scroll,
              bounds_in_screen=NS(left=i*10, top=0, right=i*10+8, bottom=8))


def view(items=(NAME,), crumbs=(ROOT,FOLDER), selection=None, scroll=True, menu=True):
    nodes = [node(i+1,'breadcrumb_text', label) for i,label in enumerate(crumbs)]
    nodes += [node(4,'dir_list',kids=[6+2*i for i in range(len(items))],scroll=scroll)]
    for i,text in enumerate(items):
        j=6+2*i
        nodes += [node(j,'item_root',kids=[j+1],long=True,click=True),node(j+1,'android:id/title',text)]
    if selection is not None:
        nodes += [node(20,'action_mode_title', selection)]
        if menu:
            nodes += [node(21,'action_menu_delete',desc='Delete',click=True)]
    return nodes


def dialog(message, *, label='OK', cancel='Cancel'):
    msg=node(30,'android:id/message',message)
    msg.view_id_resource_name=''
    return [msg, node(31,'android:id/button1',label,click=True),
            node(32,'android:id/button2',cancel,click=True)]


def action(nid, kind='click'):
    return dict(action_type=kind, x=nid*10+4,y=4)


def run(skill, nodes, prior=(), *, step=None, fresh=True, no_effect=False, hard_stop=False, foreground=P, second_window=None, row_changes=None, window_id=7):
    cs = [{'kind':'node','ref':f'i{n.unique_id}','editable':False} for n in nodes if n.is_clickable or n.is_long_clickable]
    cs += [{'kind':'scroll','id':'scroll:down'}, {'kind':'scroll','id':'scroll:up'}, {'kind':'finish'}]
    # A model score favors the last visible button or a repeated downward scroll.
    scores = [0.1+0.3*k for k in range(len(cs)-3)] + [0.8, 0.2, NEG]
    rows = [{'ref':f'i{n.unique_id}','pkg':n.package_name,'rid':n.view_id_resource_name,'enabled':n.is_enabled,
             'visible':n.is_visible_to_user,'bounds':f._rect(n),'desc':n.content_description,'cls':n.class_name,
             **((row_changes or {}).get(n.unique_id,{}))} for n in nodes]
    windows = [NS(id=window_id,tree=NS(nodes=nodes))]
    if second_window is not None:
        windows.append(NS(id=8,tree=NS(nodes=second_window)))
    out, state = skill.rank(candidates=cs,scores=scores,rows=rows,forest=NS(windows=windows),foreground=foreground,
                            fresh=fresh, prior=prior, step=len(prior) if step is None else step,
                            settled_no_effect=no_effect, hard_stop=hard_stop) if skill else (scores, 'skills_off')
    best = cs[max(range(len(cs)), key=out.__getitem__)]
    return best.get('ref', best.get('id', best['kind'])), state


class FilesReplay(unittest.TestCase):
    def skill(self, reads=(True,True,False,False), *, root_title=ROOT):
        statuses = iter(reads)
        def reader(root, folder, name):
            self.assertEqual((root,folder,name),(ROOT,FOLDER,NAME))
            return next(statuses)
        if root_title is not None:
            reader.primary_binding = f.PrimaryStorageBinding(ROOT, root_title, 'primary', 'primary:')
        return f.FilesDelete(f.parse(GOAL), reader)

    def select_and_request(self, skill):
        long = action(6,'long_press')
        self.assertEqual(run(skill,view()),('i6','select'))
        self.assertEqual(skill.long_press_ref,'i6')
        self.assertEqual(run(skill,view(crumbs=(),selection='1 selected'),[long]),('i21','delete_menu'))
        self.assertIsNone(skill.long_press_ref)
        return [long,action(21)]

    def test_control_and_exact_same_scores_end_to_end(self):
        s = self.skill()
        self.assertEqual(run(None,view()),('scroll:down','skills_off'))
        prior = self.select_and_request(s)
        self.assertEqual(run(s,dialog(f'Delete "{NAME}"?'),prior),('i31','confirm'))
        self.assertEqual(run(s,view(items=()),prior+[action(31)]),('finish','complete'))
        self.assertEqual(s.proof(),{'status':'verified','reason':'exact_target_present_then_absent'})
        cap = self.skill(); prior = self.select_and_request(cap)
        run(cap,dialog(f'Delete "{NAME}"?'),prior)
        self.assertEqual(cap.proof(prior + [action(31)])['status'],'verified')

    def test_wrong_and_ambiguous_names_never_selected(self):
        for nodes in [view(items=(NAME,NAME)), view(crumbs=('Another volume',FOLDER)),
                      view(crumbs=(ROOT,'parent',FOLDER)), view(crumbs=(),scroll=False),
                      view(selection='2 selected')]:
            with self.subTest(nodes=len(nodes)):
                s=self.skill()
                self.assertEqual(run(s,nodes),('finish','abstain'))
                self.assertIsNone(s.long_press_ref)
        s=self.skill()
        self.assertEqual(run(s,view(items=(NAME.upper(),NAME+'2'))),('scroll:down','search_down'))
        self.assertIsNone(s.long_press_ref)

    def test_wrong_multi_or_cross_window_confirm_abstains(self):
        for prompt in ('Delete "other.txt"?', 'Delete 2 files?', f'Delete folder "{NAME}" and its contents?'):
            s = self.skill(); prior = self.select_and_request(s)
            self.assertEqual(run(s,dialog(prompt),prior),('finish','abstain'))
        s = self.skill(); prior=self.select_and_request(s)
        d=dialog(f'Delete "{NAME}"?')
        self.assertEqual(run(s,d[1:],prior,second_window=d[:1]),('finish','abstain'))
        s = self.skill(); prior=self.select_and_request(s)
        self.assertEqual(run(s,dialog(f'Delete "{NAME}"?'),prior[:-1]+[action(20)]),('finish','abstain'))

    def test_live_all_caps_cancel_still_requires_exact_same_window_question(self):
        exact = f'Delete "{NAME}"?'
        accepted = self.skill(); prior = self.select_and_request(accepted)
        self.assertEqual(run(accepted,dialog(exact,cancel='CANCEL'),prior),('i31','confirm'))
        for d in (dialog('Delete "other.txt"?',cancel='CANCEL'),
                  dialog(exact,cancel='Cancel later'),
                  dialog(exact,cancel='CANCEL')+[node(33,'android:id/button2','CANCEL',click=True)]):
            s=self.skill(); prior=self.select_and_request(s)
            self.assertEqual(run(s,d,prior),('finish','abstain'))

    def test_selection_must_be_adjacent_single_and_correct(self):
        for sel,tap,step in [('2 selected',action(6,'long_press'),1), ('1 selected',action(8,'long_press'),1),
                             ('1 selected',action(6,'click'),1), ('1 selected',action(6,'long_press'),2)]:
            s=self.skill(); run(s,view())
            self.assertEqual(run(s,view(crumbs=(), selection=sel),[tap],step=step),('finish','abstain'))

    def test_bounded_search_reverse_and_root_folder_navigation(self):
        s=self.skill()
        self.assertEqual(run(s,view(items=(FOLDER,),crumbs=(ROOT,))),('i6','navigate_folder'))
        v=view(items=('other.txt',))
        self.assertEqual(run(s,v,[action(6)]),('scroll:down','search_down'))
        swipe=dict(action_type='swipe')
        self.assertEqual(run(s,v,[action(6),swipe],no_effect=True),('scroll:up','search_up'))
        self.assertEqual(run(s,v,[action(6),swipe,swipe],no_effect=True),('finish','abstain'))
        s=self.skill(); self.assertEqual(run(s,v,hard_stop=True),run(None,v)[:1]+('policy_stop',))
        self.assertEqual(run(s,v,fresh=False),('finish','abstain'))

    def test_folder_scope_survives_only_a_proven_in_list_swipe(self):
        before = view(items=('other.txt',))
        collapsed = view(crumbs=())
        swipe=dict(action_type='swipe', x1=44, y1=7, x2=44, y2=1)
        s=self.skill()
        self.assertEqual(run(s,before),('scroll:down','search_down'))
        self.assertEqual(run(s,collapsed,[swipe]),('i6','select'))
        self.assertEqual(s.scope_source,'tracked_scroll')
        no_long_flag = view(crumbs=())
        target_row = next(n for n in no_long_flag if n.unique_id == 6)
        target_row.is_long_clickable = False
        self.assertTrue(target_row.is_clickable)
        s=self.skill(); run(s,before)
        self.assertEqual(run(s,no_long_flag,[swipe]),('i6','select'))
        target_row.is_clickable = False
        s=self.skill(); run(s,before)
        self.assertEqual(run(s,no_long_flag,[swipe]),('finish','abstain'))
        for action2,wi,step,screen in [(dict(swipe,x1=15),7,1,collapsed),(action(6),7,1,collapsed),
                (swipe,12,1,collapsed),(swipe,7,2,collapsed),(swipe,7,1,view(crumbs=(ROOT,'Wrong folder')))]:
            s=self.skill(); run(s,before)
            self.assertEqual(run(s,screen,[action2],step=step,window_id=wi),('finish','abstain'))
            self.assertIsNone(s.long_press_ref)

    def test_absence_by_ui_alone_is_not_proof_and_unsafe_intent_is_rejected(self):
        s=self.skill((True,True,True,True)); prior=self.select_and_request(s)
        run(s,dialog(f'Delete "{NAME}"?'),prior)
        self.assertEqual(run(s,view(items=()),prior+[action(31)]),('finish','abstain'))
        self.assertEqual(s.proof()['status'],'not_met')
        s=self.skill((None,))
        self.assertEqual(run(s,view()),('finish','abstain'))
        self.assertEqual(s.proof()['status'],'unverified')
        for bad in (GOAL.replace(NAME,'../../example.txt'), GOAL.replace(FOLDER,'a/b'),
                    'Delete all files in Files.', GOAL.replace('Delete','Move')):
            self.assertIsNone(f.parse(bad))

    def test_live_drawer_shape_accepts_only_unique_matching_missing_id(self):
        nav = node(41,'ignored',click=True,desc='Show roots')
        nav.view_id_resource_name = ''
        screen = view(items=(),crumbs=('Downloads',)) + [nav]
        for absent in (None,''):
            self.assertEqual(run(self.skill(),screen,row_changes={41:{'rid':absent}}),('i41','navigate_drawer'))
        for changed in ({'desc':'Open folder'}, {'bounds':(5,0,10,5)}, {'pkg':'other.app'}, {'rid':P+':id/delete'}):
            self.assertEqual(run(self.skill(),screen,row_changes={41:{'rid':None,**changed}}),('finish','abstain'))
        other = node(42,'ignored',click=True,desc='Show roots')
        other.view_id_resource_name = ''
        self.assertEqual(run(self.skill(),screen+[other]),('finish','abstain'))

    def test_exact_alternate_label_comes_only_from_primary_binding(self):
        alternate = 'Primary test handset'
        roots = [node(50,'roots_list',kids=[51,53]),node(51,'root_row',kids=[52],click=True),
                 node(52,'android:id/title',alternate),node(53,'root_row',kids=[54],click=True),
                 node(54,'android:id/title',ROOT)]
        roots[1].view_id_resource_name = ''  # AOSP RootItemView has no resource ID.
        proven = self.skill(root_title=alternate)
        self.assertEqual(run(proven,roots,row_changes={51:{'rid':None}}),('i51','navigate_root'))
        self.assertEqual(run(self.skill(root_title=alternate),roots,row_changes={51:{'rid':None, 'cls':'wrong class'}}),('finish','abstain'))
        self.assertEqual(run(proven,view(items=(FOLDER,),crumbs=(alternate,)),[action(51)]),('i6','navigate_folder'))
        unproven = self.skill(root_title=None)
        self.assertEqual(run(unproven,roots),('finish','abstain'))
        self.assertEqual(run(unproven,view()),('finish','abstain'))
        self.assertEqual(unproven.proof()['reason'],'primary_storage_binding_unverified')
        self.assertEqual(run(self.skill(root_title=alternate),view(crumbs=('Primary test handse',FOLDER))),('finish','abstain'))
        self.assertEqual(run(self.skill(root_title=alternate),view(crumbs=(alternate,FOLDER))),('i6','select'))
        generic = f.parse(f'Delete file "{NAME}" from "{FOLDER}" in Files on "{ROOT}".')
        reader = lambda *a: True
        reader.primary_binding = f.PrimaryStorageBinding(ROOT, alternate, 'primary', 'primary:')
        self.assertEqual(run(f.FilesDelete(generic, reader), roots), ('finish','abstain'))
        roots[-1].text=alternate
        self.assertEqual(run(self.skill(root_title=alternate),roots),('finish','abstain'))

    def test_provider_proof_rejects_missing_duplicate_and_conflicting_metadata(self):
        title = 'Named test AVD'
        primary = f'Row: 1 root_id=primary, title={title}, document_id=primary:'.encode()
        other = b'Row: 2 root_id=sd, title=Internal storage, document_id=sd:'
        def proof(payload, device_name=title, user=b'0'):
            return _prove_primary(ROOT, lambda cmd: (user if cmd.startswith('am ') else
                payload if cmd.startswith('content query') else device_name.encode()))
        self.assertEqual(proof(other+b'\n'+primary).ui_title,title)
        for bad in (other, b'No result found.', b'Permission denied', primary+b'\n'+primary,
                    primary.replace(b'document_id=primary:', b'document_id=sd:'),
                    primary.replace(b'Named test AVD',b'Test, AVD')):
            self.assertIsNone(proof(bad))
        self.assertIsNone(proof(primary,device_name='Other title'))
        self.assertIsNone(proof(primary,user=b'10'))
        def denied(_):
            raise PermissionError()
        self.assertIsNone(_prove_primary(ROOT,denied))

    def test_read_only_transport_uses_only_matching_emulator_root(self):
        def result(stdout): return NS(stdout=stdout)
        with patch('app_skills.files_emulator_reader.subprocess.run', side_effect=[result(b'1'),result(b'1'),result(b'0'),
            result(b'Row: 0 root_id=primary, title=Proven AVD, document_id=primary:'), result(b'Proven AVD'),
            result(b'present'),result(b'absent')]) as adb:
            r=make_reader('/sdk/adb',5558,ROOT)
            self.assertTrue(r(ROOT,FOLDER,NAME))
            self.assertFalse(r(ROOT,FOLDER,NAME))
            self.assertIsNone(r('Other root',FOLDER,NAME))
            self.assertIsNone(r(ROOT,'../Documents',NAME))
            self.assertEqual(r.primary_binding.ui_title, 'Proven AVD')
            self.assertEqual(adb.call_count,7)
            self.assertEqual(adb.call_args[0][0][1:5],['-s','emulator-5558','shell','-T'])
            self.assertEqual(adb.call_args[1]['timeout'],3)


if __name__=='__main__':
    unittest.main(verbosity=2)
