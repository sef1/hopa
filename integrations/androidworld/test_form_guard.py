"""Unit tests for form_guard (commit veto + promotion while editable fields unfilled)."""
import sys; sys.path.insert(0, '.')
from form_guard import decide, pending_fields, STOP_SCORE
from aw_policy_p3 import NEG

class E:
    def __init__(self, text=None, desc=None, hint=None, rid=None, editable=False):
        self.text = text
        self.content_description = desc
        self.hint_text = hint
        self.resource_id = rid
        self.is_editable = editable


def main():
    ok = []
    def chk(n, c):
        print(("PASS " if c else "FAIL ") + n); ok.append(c)

    GOAL = "Create a new contact for Hugo Pereira. Their number is +13920741751."
    first = E(hint="First name", editable=True)
    last = E(hint="Last name", editable=True)
    phone = E(hint="Phone", editable=True)
    save = E(text="Save")
    back = E(text="Back")

    # After typing "Hugo" and "+13920741751", "Last name" ("Pereira") is still pending.
    used = {"Hugo", "+13920741751"}
    chk("pending when last name unfilled", pending_fields(GOAL, [first, last, phone], used))

    # Save is mmbert's top pick -> vetoed + vetoed_commit True.
    cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish"}]
    node_els = {"i0": save}
    dec = decide(GOAL, cands, node_els, [first, last, phone], used, scores=[10.0, 1.0])
    chk("finish vetoed", 1 in dec["overrides"])
    chk("Save node vetoed", 0 in dec["overrides"])
    chk("vetoed_commit True when Save is top pick", dec["vetoed_commit"] is True)

    # Save present but NOT top pick (Back ranks higher) -> vetoed, vetoed_commit False.
    cands2 = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "finish"}]
    node_els2 = {"i0": save, "i1": back}
    dec2 = decide(GOAL, cands2, node_els2, [first, last, phone], used, scores=[1.0, 10.0, 5.0])
    chk("Save still vetoed when not top pick", 0 in dec2["overrides"])
    chk("vetoed_commit False when Save not top pick", dec2["vetoed_commit"] is False)

    # All fields filled -> no veto.
    dec3 = decide(GOAL, cands, node_els, [first, last, phone], {"Hugo", "Pereira", "+13920741751"})
    chk("no veto when all fields filled", dec3["overrides"] == {})

    # No editable fields -> inactive.
    dec4 = decide(GOAL, cands, node_els, [], set())
    chk("inactive when no editable fields", dec4["status"] == "inactive")

    # No commit control present -> finish vetoed, vetoed_commit False.
    dec5 = decide(GOAL, [{"kind": "node", "ref": "i0"}, {"kind": "finish"}], {"i0": back},
                  [first, last, phone], used)
    chk("non-commit node not vetoed", 0 not in dec5["overrides"])
    chk("finish still vetoed with non-commit node", 1 in dec5["overrides"])
    chk("vetoed_commit False without commit control", dec5["vetoed_commit"] is False)

    # The unfilled "Last name" field IS a candidate -> promoted (not just vetoed), and
    # the commit control no longer triggers the VLM fallback (vetoed_commit False).
    cands3 = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "finish"}]
    node_els3 = {"i0": save, "i1": last}
    dec6 = decide(GOAL, cands3, node_els3, [first, last, phone], used, scores=[10.0, 1.0, 5.0])
    chk("Last name field promoted", dec6["promote"].get(1) == "Pereira")
    chk("Save still vetoed alongside promotion", 0 in dec6["overrides"])
    chk("vetoed_commit False when a field is promoted", dec6["vetoed_commit"] is False)

    # All fields filled -> no promote, inactive.
    dec7 = decide(GOAL, cands3, node_els3, [first, last, phone], {"Hugo", "Pereira", "+13920741751"})
    chk("no promote when all fields filled", dec7["promote"] == {})

    # Multiple pending fields -> promote ONLY the first (no score tie -> no VLM fallback).
    cands4 = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "node", "ref": "i2"}, {"kind": "finish"}]
    node_els4 = {"i0": first, "i1": last, "i2": phone}
    dec8 = decide(GOAL, cands4, node_els4, [first, last, phone], set(), scores=[1.0, 2.0, 3.0, 4.0])
    chk("only first pending field promoted", list(dec8["promote"].keys()) == [0])
    chk("promoted value is Hugo", dec8["promote"].get(0) == "Hugo")

    # A rule stop already decided by aw_policy_p3 (finish = 1e9 cap/stuck) is preserved:
    # the form guard must NOT override it back to NEG.
    dec9 = decide(GOAL, cands4, node_els4, [first, last, phone], set(), scores=[1.0, 2.0, 3.0, STOP_SCORE])
    chk("finish rule stop not overridden", dec9["overrides"].get(3) is None)

    # Promotion never un-vetoes: the first pending field is already NEG, so the next
    # non-vetoed pending field is promoted instead.
    cands5 = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "node", "ref": "i2"}, {"kind": "finish"}]
    node_els5 = {"i0": first, "i1": last, "i2": phone}
    dec10 = decide(GOAL, cands5, node_els5, [first, last, phone], set(), scores=[NEG, 2.0, 3.0, 4.0])
    chk("vetoed field skipped for promotion", list(dec10["promote"].keys()) == [1])
    chk("promoted value is Pereira (skipped vetoed Hugo)", dec10["promote"].get(1) == "Pereira")

    return all(ok)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
