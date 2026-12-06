"""CPU, no emulator, no scorer. Run from the repo root: python check_hint_wiring.py
Verifies (1) aw_agent_p4's goal_rules is the same module object that aw_agent_p6 patches, (2) the patched resolver gives
'clock' for a stopwatch goal and leaves the original result for a Wi-Fi goal, (3) names are in the live open_app vocabulary."""
import sys, os
sys.path.insert(0, os.getcwd())
import goal_rules, aw_agent_p4 as p4, skill_v1 as v1
print("same module:", p4.base.goal_rules is goal_rules)
f = v1.with_hint(goal_rules.app_for_goal, goal_rules._vocab)
for g in ("Run the stopwatch.", "Turn wifi off.", "What events do I have in the calendar next week?", "Do something unlisted."):
    print(repr(g), "orig:", goal_rules.app_for_goal(g), "patched:", f(g))
print("vocab has clock/simple calendar pro/files:", [n for n in ("clock", "simple calendar pro", "files") if n in {x.lower() for x in goal_rules._vocab()}])
