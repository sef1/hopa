# AndroidWorld integration for the HOPA Decision Model

Early results. More benchmark runs are in progress; this file will be updated with them, with sample sizes. Limits are part of the claim.

Plug a small on-device action ranker (the Decision Model) into HOPA's agent loop and run it on live Android through AndroidWorld.
The ranker is a 140M-parameter encoder (mmBERT-small). For each step it scores every tappable element on screen plus seven fixed
actions (scroll x4, back, home, open app) from the task, the last six actions and the screen text. Around it sits a thin, readable
rule layer. Each layer only vetoes a score or raises it, so every decision can be traced.

- p3 tiers: open the app the goal names, finish on a stuck screen or at the step cap
- p4 guard: block taps that change the wrong setting
- skill_v0: Settings toggles with an independent system-state check
- skill_v1 (optional, flag `HOPA_SKILLS_V1=1`): dialog policy, scroll-to-find, delete-verify, loop breaker, app hints

Flags switch layers off, so you can measure the ranker alone and the ranker with the full rule layer side by side.

## What we measured

- The ranker reaches 68.1% top-1 (432/634) on AndroidControl's repaired validation steps (single run, one split).
- On AndroidWorld, the model inside this wrapper turned Wi-Fi off in 2 of 2 live trials (one task). The model alone with only the basic tiers did it in 0 of 3.
  The rule layer also reaches steps the model alone misses, for example opening an app the goal only implies.
- The model is small enough to run on a phone: the whole scorer is a 140M-parameter encoder, and a step's scoring took a few hundred ms on a desktop CPU in our runs.

## What we have not shown

- Broad AndroidWorld success. Offline accuracy has not predicted live success so far.
- Anything about tasks that need typed text beyond what the goal text supplies by rule: the ranker cannot invent text.
- Results on other benchmarks. Those runs are in progress.
- Anything on a real phone. Every live run so far used an Android emulator (AVD). See "Real device".

## Base and credit

- This branch is meant to sit on top of upstream HOPA (agents-demo/hopa) at base commit `e9631a32619dddc14f0f6d0eb051ab7ba8f5847b`.
  apps/awbridge is the only app added to that tree.
- The agent loop, device bridge design and on-device scoring path are HOPA's. This branch adds the AndroidWorld harness, wrapper and rule layers.

## What is in this folder, and what is not

In this branch: the agent classes (`aw_agent_p3_fix1.py` base, `aw_agent_p4.py`, `aw_agent_p5.py`, `aw_agent_p6.py` on top), the rule layers, the
scorer client, goal rules, the RPC bridge (`hopa_rpc.py`), the Kotlin bridge (apps/awbridge) and the offline tests.

Not in this branch (you need these to run live; we have not published them, and there is no download link yet):

- `train_prep/shared_policy.py`, the function that builds the model's input strings exactly as in training. `aw_agent_p3_fix1.py` imports it from a
  `train_prep/` folder next to it. Without it the agent classes do not run.
- `scorer_server`, the small program that `scorer_client.py` starts. It reads one line per step on stdin and answers `OK <ms> <trimmed> <prefix_tokens> <scores...>`.
  It serves a GGUF conversion of the checkpoint. Our live runs used a float32 GGUF.
- A run script that creates the AndroidWorld environment and the agent. The calls are shown below.

Treat the live path as "read and adapt", not "clone and run", until those pieces are published. The offline tests below do run from this branch.

## Prerequisites

1. AndroidWorld (https://github.com/google-research/android_world) with its Python dependencies, plus the Android SDK and an emulator image set up as its README
   describes (an AVD, with the AndroidWorld apps installed). Version used: not recorded in this branch. Unverified for other versions.
2. Java and Gradle for the Kotlin bridge. The build uses the upstream HOPA build files (`build-logic`, `core/*`, `apps/android/gradle/libs.versions.toml`), so you need an upstream HOPA checkout at the base commit.
   The Gradle wrapper script `apps/awbridge/gradlew` is included but the wrapper jar is not. Use a Gradle install, or copy the wrapper jar from upstream. JDK version: not recorded here, use what upstream HOPA requires.
3. The scorer: the checkpoint on Hugging Face, `sef1/android-ui-action-scorer-mmbert-small-v2-repaired` (safetensors; read its "Limits" first), a GGUF conversion of it,
   and a `scorer_server` that loads that GGUF. See "not in this branch" above.
4. Python 3 with the standard library for the tests. The live path also needs Pillow and AndroidWorld's dependencies.

## Build apps/awbridge

From an upstream HOPA checkout at the base commit:

```
cp -r <this branch>/apps/awbridge  <hopa checkout>/apps/awbridge
cd <hopa checkout>/apps/awbridge
gradle :awbridge:installDist          # or ./gradlew once the wrapper jar is in place
```

The binary lands in `app/build/install/awbridge/bin/awbridge`. The Gradle target and path follow from `app/build.gradle.kts` (application plugin, main class `com.hopa.awbridge.MainKt`);
the exact command was not re-run for this README and the Kotlin build is not verified offline. If it fails, the first things to check are the Gradle and JDK versions.

## Start the scorer

`scorer_client.Scorer(server, gguf, threads=4)` starts the server itself as a child process and waits for a `READY` line:

```
<path to scorer_server> <path to model.gguf> <threads>
```

You do not start it by hand for a run. To check it alone, start it that way and confirm it prints `READY`.

## Run one AndroidWorld task

The agent is built like this (taken from our live driver; paths are yours):

```python
from aw_agent_p6 import HopaAWAgentP6
agent = HopaAWAgentP6(env, "<awbridge binary>", "<scorer_server>", "<model.gguf>", max_steps=15)
agent.setting_reader = make_setting_transport(env.controller)   # from aw_agent_p5; needed for the Settings toggle check
# then drive it with AndroidWorld's usual task loop: task.initialize_task(env); agent.step(goal) until done; task.is_successful(env)
```

`env` comes from AndroidWorld (`env_launcher.load_and_setup_env`, console port of the emulator). `setting_reader` is required by default: without it the Settings-toggle probe fails closed (no toggle, no finish).

Layer flags (environment variables, read at run time):

| Column | Flags | What runs |
|---|---|---|
| Ranker alone | `HOPA_SKILLS_ALL_OFF=1` | ranker + p3 tiers + goal rules + p4 guard. skill_v0 and skill_v1 off |
| Ranker + skill_v0 | (neither flag set) | the above plus Settings toggles |
| Ranker + full rule layer | `HOPA_SKILLS_V1=1` | the above plus skill_v1 |

The p3 tiers and goal rules are in all three columns. One run is one emulator, one task at a time.

Expected output: AndroidWorld's task result (success 1.0 or 0.0), plus the agent's own per-step log: for each step the guard verdict, how long the screen took to settle,
the scorer's scores and its milliseconds. AndroidWorld's `episode_length` counts agent.step() calls, not taps; use the agent's action log for real action counts.

## Run the offline tests

All CPU, no emulator, no scorer. From `integrations/androidworld/`:

| Command | Needs | Expected |
|---|---|---|
| `python -m unittest test_skill_v1` | the two fixtures next to it: `obs02_recs.json`, `rank_step_obs02.jsonl` | `Ran 24 tests ... OK` |
| `python test_goal_rules.py` | nothing extra | a list of `PASS ...` lines |
| `python check_hint_wiring.py` | AndroidWorld importable (it reads AndroidWorld's app vocabulary) | prints that the goal-rule module is shared and the hint resolver maps a stopwatch goal to `clock` |

From `apps/awbridge/`:

| Command | Needs | Expected |
|---|---|---|
| `python test_bridge.py <path to built awbridge binary>` | the Kotlin build above | `PASS`/`FAIL` lines from driving the real Kotlin loop against a fake device |

The first two were run from this branch's files without AndroidWorld (24 tests OK; PASS lines). `check_hint_wiring.py` and `test_bridge.py` were not run for this README
(no AndroidWorld and no built binary on the machine that prepared it). The p4 guard's unit and integration tests are not shipped: they read recorded emulator traces that are not part of this repo.

## Real device (read this before you plug in a phone)

Status, plainly: we have only run on AVD emulators. Nothing here has been run on a physical phone. What follows is what the files show, plus what is untested.

What the code shows
- The agent loop talks to a device through the small `Device` interface in `hopa_rpc.py` (`observe`, `tap`, `type`, `swipe`, `back`, `home`, `launch`, `foreground`, `apps`).
  Our `AWDevice` implements it on top of an AndroidWorld `env`, which in turn talks to an emulator over adb on a console port (our runs used the emulator on port 5554).
- So "emulator vs device" is decided by what you put behind that interface and by how AndroidWorld's `env` is created, not by a flag in this branch.
  There is no real-device switch in this folder.
- The Kotlin bridge (apps/awbridge) runs on the JVM on your computer and never touches the phone; it speaks JSON lines to the Python side.
- Upstream HOPA also has its own Android app under `apps/android` (the settings file refers to its version catalog). We did not use or test that path here.
  For a phone-native run, follow upstream's documentation for that app, not this README.

What a phone needs (general Android requirements; none verified by us on a phone)
- Developer options on, USB debugging on, the computer authorised (`adb devices` lists it as `device`). Use `adb -s <serial>` if an emulator is also running.
- An AndroidWorld `env` that can drive a physical device. AndroidWorld is built around emulators (console port, its own accessibility forwarder, AVD snapshots).
  Whether it runs on your phone's Android version and OEM skin is untested. Check AndroidWorld's documentation before you plan on it.
- The accessibility tree must be readable: the agent only sees on-screen text and structure, no pixels. Apps that hide their tree (some games, secure screens) will look empty to it.
- `adb shell settings get global ...` access: the Settings-toggle check reads system settings over adb (`make_setting_transport`). Some OEM builds restrict this. Untested.
- Screen unlocked and kept awake. Not handled by this code.
- Language: goal rules and app names are English. Other locales are untested.

Safety notes
- Use a test phone or a throwaway account. Do not point this at your daily phone.
- Tasks can change settings (Wi-Fi, Bluetooth, volume, brightness) and can add or delete data (contacts, calendar events, files). Our AVD runs used a disposable copy of the emulator
  disk so changes were discarded; a phone has no such undo. Back up first.
- The bridge denies approval requests (payments and similar), so payment screens should not be completed through it. This is a bridge default we read in the code, not a tested guarantee on a phone.
- The ranker is not validated for unattended or safety-sensitive control. Watch the screen, and keep a finger on the power button.
- Step cap: use `max_steps` (we used 15) and a wall-clock limit around the whole run; the agent also stops on its own repeat guard.

## Known limits

- 68.1% is offline top-1 on one validation split. Live success on AndroidWorld is much lower; we have not yet run a broad set and will publish it with sample sizes.
- The ranker picks among on-screen elements and seven fixed actions. It does not type; typed text comes from goal rules (quoted strings and simple "named X" patterns).
- Screen settling dominates wall time in our runs (waiting for the UI to stop changing, up to about 12.7 s per wait). The scorer itself is a small part.
- Some stale wording remains in a few docstrings from an earlier checkpoint (p3_fix1, aw_policy_p3). The code is what the tests check.
- The scrubbed files in this branch are not byte-identical to the files we ran live (private paths and names were removed).
