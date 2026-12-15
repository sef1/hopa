#!/usr/bin/env python3
"""Exercise the real awbridge long-press RPC against a fake device."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hopa_rpc


class FakeFiles(hopa_rpc.Device):
    def __init__(self, rid):
        self.rid = rid
        self.log = []

    def observe(self):
        return dict(width=200, height=400, app='com.google.android.documentsui', text='', tree={
            'ref':'root', 'type':'root', 'children':[{'ref':'i0', 'type':'TextView', 'text':'fixture.txt',
              'id':self.rid, 'clickable':True, 'bounds':[10,20,110,60]}]})

    def long_press(self, ref, x, y):
        self.log.append(('long_press',ref,x,y))

    def tap(self, ref, x, y):
        self.log.append(('tap',ref,x,y))


def scores(req):
    wanted = 'node:i0' if req['step'] == 0 else 'finish'
    return {'scores':[5e7 if c['id'] == wanted else -1e30 for c in req['candidates']],
            **({'long_press_ref':'i0'} if req['step']==0 else {})}


for rid, vlm, expected in [
    ('com.google.android.documentsui:id/item_root',False,'long_press'),
    ('com.google.android.documentsui:id/item_root',True,'tap'),
    ('unrelated:id/item_root',False,None),
]:
    device = FakeFiles(rid)
    result = hopa_rpc.run(sys.argv[1], 'Select one synthetic file', device, scores,
                          lambda *a: None, lambda *a: 'done', max_steps=2, vlm_fallback=vlm)
    want = [] if expected is None else [(expected,'i0',60,40)]
    assert result['rc']==0 and device.log==want, (result['rc'],device.log,want,result['done'])
    print(f'PASS: {"VLM" if vlm else "CPU"}, expected gesture {expected}')
