import sys; sys.path.insert(0, '.')
from goal_rules import *


def main():
    ok = []
    def chk(n, c):
        print(("PASS " if c else "FAIL ") + n); ok.append(c)
    g = "Create a new contact for Ian Pereira. Their number is +19093406621."
    used = set()
    chk("phone field", value_for_field(g, "Phone", used) == "+19093406621")
    chk("first name", value_for_field(g, "First name", used) == "Ian")
    chk("last name", value_for_field(g, "Last name", used) == "Pereira")
    chk("unknown field w/o quoted -> None", value_for_field(g, "Company", used) is None)
    chk("quoted text", value_for_field('Create a note named "Shopping" with text "milk"', "note", set()) == "Shopping")
    chk("second quoted after first used", value_for_field('Create a note "A" with text "B"', "body", {"A"}) == "B")
    return all(ok)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
