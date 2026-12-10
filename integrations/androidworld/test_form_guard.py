"""Unit tests for form_guard (commit veto while editable fields unfilled)."""
import sys; sys.path.insert(0, '.')
from form_guard import decide, pending_fields

class E:
    def __init__(self, text=None, desc=None, hint=None, rid=None, editable=False):
        self.text = text
        self.content_description = desc
        self.hint_text = hint
        self.resource_id = rid
        self.is_editable = editable

GOAL = "Create a new contact for Hugo Pereira. Their number is +13920741751."

ok = []
def chk(n, c):
    print(("PASS " if c else "FAIL ") + n); ok.append(c)

first = E(hint="First name", editable=True)
last = E(hint="Last name", editable=True)
phone = E(hint="Phone", editable=True)
save = E(text="Save")

cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish"}]
node_els = {"i0": save}

# After typing "Hugo" and "+13920741751", "Last name" ("Pereira") is still pending.
used = {"Hugo", "+13920741751"}
chk("pending when last name unfilled", pending_fields(GOAL, [first, last, phone], used))
dec = decide(GOAL, cands, node_els, [first, last, phone], used)
chk("finish vetoed", 1 in dec["overrides"])
chk("Save node vetoed", 0 in dec["overrides"])
chk("vetoed_commit True when Save vetoed", dec["vetoed_commit"] is True)

# All fields filled -> no veto.
dec2 = decide(GOAL, cands, node_els, [first, last, phone], {"Hugo", "Pereira", "+13920741751"})
chk("no veto when all fields filled", dec2["overrides"] == {})
chk("vetoed_commit False when all filled", dec2["vetoed_commit"] is False)

# No editable fields -> inactive (no veto).
dec3 = decide(GOAL, cands, node_els, [], set())
chk("inactive when no editable fields", dec3["status"] == "inactive" and dec3["overrides"] == {})

# Non-commit node ("Back") is NOT vetoed even when fields are pending; finish still is.
back = E(text="Back")
dec4 = decide(GOAL, [{"kind": "node", "ref": "i0"}, {"kind": "finish"}], {"i0": back},
              [first, last, phone], used)
chk("non-commit node not vetoed", 0 not in dec4["overrides"])
chk("finish still vetoed with non-commit node", 1 in dec4["overrides"])
chk("vetoed_commit False without commit control", dec4["vetoed_commit"] is False)

sys.exit(0 if all(ok) else 1)
