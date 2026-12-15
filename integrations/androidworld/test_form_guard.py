"""Unit tests for form_guard (commit veto + promotion while editable fields unfilled)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from form_guard import decide, is_dropdown_field, pending_fields, STOP_SCORE
from aw_policy_p3 import NEG


class E:
    def __init__(self, text=None, desc=None, hint=None, rid=None, editable=False, class_name=None):
        self.text = text
        self.content_description = desc
        self.hint_text = hint
        self.resource_id = rid
        self.is_editable = editable
        self.class_name = class_name


class FormGuardTests(unittest.TestCase):
    def test_existing_commit_veto_and_promotion_cases(self):
        GOAL = "Create a new contact for Hugo Pereira. Their number is +13920741751."
        first = E(hint="First name", editable=True)
        last = E(hint="Last name", editable=True)
        phone = E(hint="Phone", editable=True)
        save = E(text="Save")
        back = E(text="Back")

        # After typing "Hugo" and "+13920741751", "Last name" ("Pereira") is still pending.
        used = {"Hugo", "+13920741751"}
        self.assertTrue(pending_fields(GOAL, [first, last, phone], used))

        # Save is mmbert's top pick -> vetoed + vetoed_commit True.
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish"}]
        node_els = {"i0": save}
        dec = decide(GOAL, cands, node_els, [first, last, phone], used, scores=[10.0, 1.0])
        self.assertIn(1, dec["overrides"])
        self.assertIn(0, dec["overrides"])
        self.assertIs(dec["vetoed_commit"], True)

        # Save present but NOT top pick (Back ranks higher) -> vetoed, vetoed_commit False.
        cands2 = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "finish"}]
        node_els2 = {"i0": save, "i1": back}
        dec2 = decide(GOAL, cands2, node_els2, [first, last, phone], used, scores=[1.0, 10.0, 5.0])
        self.assertIn(0, dec2["overrides"])
        self.assertIs(dec2["vetoed_commit"], False)

        # All fields filled -> no veto.
        dec3 = decide(GOAL, cands, node_els, [first, last, phone], {"Hugo", "Pereira", "+13920741751"})
        self.assertEqual(dec3["overrides"], {})

        # No editable fields -> inactive.
        dec4 = decide(GOAL, cands, node_els, [], set())
        self.assertEqual(dec4["status"], "inactive")

        # No commit control present -> finish vetoed, vetoed_commit False.
        dec5 = decide(GOAL, [{"kind": "node", "ref": "i0"}, {"kind": "finish"}], {"i0": back},
                      [first, last, phone], used)
        self.assertNotIn(0, dec5["overrides"])
        self.assertIn(1, dec5["overrides"])
        self.assertIs(dec5["vetoed_commit"], False)

        # The unfilled "Last name" field IS a candidate -> promoted (not just vetoed), and
        # the commit control no longer triggers the VLM fallback (vetoed_commit False).
        cands3 = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "finish"}]
        node_els3 = {"i0": save, "i1": last}
        dec6 = decide(GOAL, cands3, node_els3, [first, last, phone], used, scores=[10.0, 1.0, 5.0])
        self.assertEqual(dec6["promote"].get(1), "Pereira")
        self.assertIn(0, dec6["overrides"])
        self.assertIs(dec6["vetoed_commit"], False)

        # All fields filled -> no promote, inactive.
        dec7 = decide(GOAL, cands3, node_els3, [first, last, phone], {"Hugo", "Pereira", "+13920741751"})
        self.assertEqual(dec7["promote"], {})

        # Multiple pending fields -> promote ONLY the first (no score tie -> no VLM fallback).
        cands4 = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "node", "ref": "i2"}, {"kind": "finish"}]
        node_els4 = {"i0": first, "i1": last, "i2": phone}
        dec8 = decide(GOAL, cands4, node_els4, [first, last, phone], set(), scores=[1.0, 2.0, 3.0, 4.0])
        self.assertEqual(list(dec8["promote"].keys()), [0])
        self.assertEqual(dec8["promote"].get(0), "Hugo")

        # A rule stop already decided by aw_policy_p3 (finish = 1e9 cap/stuck) is preserved:
        # the form guard must NOT override it back to NEG.
        dec9 = decide(GOAL, cands4, node_els4, [first, last, phone], set(), scores=[1.0, 2.0, 3.0, STOP_SCORE])
        self.assertIsNone(dec9["overrides"].get(3))

        # Promotion never un-vetoes: the first pending field is already NEG, so the next
        # non-vetoed pending field is promoted instead.
        cands5 = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "node", "ref": "i2"}, {"kind": "finish"}]
        node_els5 = {"i0": first, "i1": last, "i2": phone}
        dec10 = decide(GOAL, cands5, node_els5, [first, last, phone], set(), scores=[NEG, 2.0, 3.0, 4.0])
        self.assertEqual(list(dec10["promote"].keys()), [1])
        self.assertEqual(dec10["promote"].get(1), "Pereira")

    def test_is_dropdown_field_detection_and_free_text_exclusions(self):
        self.assertFalse(is_dropdown_field(None))
        self.assertFalse(is_dropdown_field(E(text="Mobile", desc="Mobile Phone Label", editable=False, class_name="android.widget.Spinner")))
        self.assertTrue(is_dropdown_field(E(text="Mobile", editable=True, class_name="android.widget.Spinner")))
        self.assertTrue(is_dropdown_field(E(text="", rid="com.example:id/label_dropdown", editable=True)))
        self.assertTrue(
            is_dropdown_field(
                E(
                    text="Mobile",
                    desc="Mobile Phone Label",
                    editable=True,
                    class_name="android.widget.AutoCompleteTextView",
                )
            )
        )
        self.assertTrue(is_dropdown_field(E(text="Food", hint="Category", editable=True)))
        self.assertTrue(is_dropdown_field(E(text="Personal", rid="com.example:id/phone_type", editable=True)))
        # Free-text fields must NOT be misclassified as dropdowns even if they contain "label" or option words.
        self.assertFalse(is_dropdown_field(E(text="Home", hint="Home address label", editable=True)))
        self.assertFalse(is_dropdown_field(E(text="Work", hint="First name", editable=True)))
        self.assertFalse(is_dropdown_field(E(text="Work", hint="Note label", editable=True)))
        self.assertFalse(is_dropdown_field(E(text="Something custom", hint="Phone label", editable=True)))

    def test_contacts_mobile_phone_label_not_promoted_for_ui_type(self):
        goal = (
            "Go to the new contact screen: First Name: Alice, Last Name: Smith, "
            "Phone: +15550102, Phone Label: Work. Do NOT hit save."
        )
        slots = {
            "first_name": "Alice",
            "last_name": "Smith",
            "phone": "+15550102",
            "phone_label": "Work",
        }
        first = E(hint="First name", editable=True)
        last = E(hint="Last name", editable=True)
        phone = E(hint="Phone", editable=True)
        phone_label = E(
            text="Mobile",
            desc="Mobile Phone Label",
            editable=True,
            class_name="android.widget.AutoCompleteTextView",
        )
        save = E(text="Save")
        cands = [
            {"kind": "node", "ref": "i0"},
            {"kind": "node", "ref": "i1"},
            {"kind": "node", "ref": "i2"},
            {"kind": "node", "ref": "i3"},
            {"kind": "node", "ref": "i4"},
            {"kind": "finish"},
        ]
        node_els = {"i0": first, "i1": last, "i2": phone, "i3": phone_label, "i4": save}
        editables = [first, last, phone, phone_label]

        # When phone is still unfilled, phone is promoted and phone_label is skipped.
        dec1 = decide(goal, cands, node_els, editables, {"Alice", "Smith"}, scores=[0.1, 0.1, 1.0, 2.0, 5.0, NEG], extra_slots=slots)
        self.assertEqual(dec1["promote"], {2: "+15550102"})

        # Once all real text boxes are filled, "Mobile Mobile Phone Label" MUST NOT be promoted for ui.type("Work").
        used_all_text = {"Alice", "Smith", "+15550102"}
        self.assertFalse(pending_fields(goal, editables, used_all_text, extra_slots=slots))
        dec2 = decide(goal, cands, node_els, editables, used_all_text, scores=[0.1, 0.1, 0.1, 8.0, 9.0, NEG], extra_slots=slots)
        self.assertEqual(dec2["promote"], {})
        self.assertIn(4, dec2["overrides"])  # Save still vetoed by negative-commit guard
        self.assertNotIn(5, dec2["overrides"])  # finish allowed


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(FormGuardTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return res.wasSuccessful()


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
