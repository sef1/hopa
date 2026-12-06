# AndroidWorld integration for the HOPA Decision Model

Draft text. Limits are part of the claim.

Plug a small on-device action ranker (the Decision Model) into HOPA's agent loop and run it on live Android through AndroidWorld.
The ranker is a 140M-parameter encoder (mmBERT-small). For each step it scores every tappable element on screen plus seven fixed
actions (scroll x4, back, home, open app) from the task, the last six actions and the screen text. Around it sits a thin, readable
rule layer. Each layer only vetoes a score or raises it:

- p3 tiers: open the app the goal names, finish on a stuck screen or at the step cap
- p4 guard: block taps that change the wrong setting
- skill_v0: Settings toggles with an independent system-state check
- skill_v1 (optional, flag HOPA_SKILLS_V1=1): dialog policy, scroll-to-find, delete-verify, loop breaker, app hints

Flags switch layers off, so you can measure the ranker with the basic tiers and the ranker with the full rule layer side by side.

What we measured
- The ranker reaches 68.1% top-1 (432/634) on AndroidControl's repaired validation steps (single run, one split).
- On AndroidWorld, the model inside this wrapper turned Wi-Fi off in 2 of 2 live trials (one task). The rule layer also reaches steps the
  model alone misses, for example opening an app the goal only implies.

What we have not shown
- Broad AndroidWorld success. Offline accuracy has not predicted live success so far.
- Anything about tasks that need typed text beyond what the goal text supplies by rule: the ranker cannot invent text.
- Results on other benchmarks. Those runs are in progress and will be added here with their sample sizes.

Needs (not in this repo)
- AndroidWorld, an Android emulator, and the awbridge build from apps/awbridge in this branch (Kotlin, built inside the upstream HOPA repo).
- A scorer process that serves the checkpoint (a GGUF scorer server, see scorer_client.py) and the checkpoint itself, published separately
  on Hugging Face (sef1/android-ui-action-scorer-mmbert-small-v2-repaired). No weights or results are included here.

Credit
- The agent loop, device bridge design and on-device scoring path are HOPA's (upstream: agents-demo/hopa). This branch adds the AndroidWorld
  harness, wrapper and rule layers only.

Tests
- Run from this directory: `python -m unittest test_skill_v1` (24 tests, CPU, no emulator) and `python test_goal_rules.py`.
  test_skill_v1.py needs the two small fixtures next to it: obs02_recs.json (one recorded Settings screen) and
  rank_step_obs02.jsonl (the ranker's scores for one recorded step). No other data is included.
- The p4 guard's unit and integration tests are not shipped: they read recorded emulator traces that are not part of this repo.
- apps/awbridge: `python test_bridge.py <path to built awbridge binary>` drives the real Kotlin loop through the RPC bridge against a fake
  device. Build it inside the upstream HOPA checkout at the base commit (the Gradle wrapper jar is not included).
