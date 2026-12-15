# HOPA AndroidWorld: two opt-in action skills

This patch adds two skills to the AndroidWorld P6 controller, including the mmBERT path in the MAI fallback wrapper. It does not change the checkpoint, VLM prompt, Android app, or existing Contacts and Wi-Fi verifiers. It is off by default.

| Skill | Controller decision | Evidence needed |
| --- | --- | --- |
| Markor note | A filename-dialog OK that opens the requested blank editor is not final Save. Veto a premature Save and offer the literal goal body to the specific editable candidate. Do not overwrite nonempty content. | A fresh Markor tree with the known editor resource and exact requested title, or a tracked creation: the visible filename and extension fields form the exact requested name after typing, then the observed OK click opens the single known blank editor on the next fresh observation. A title stem alone is never proof. No changes to filename/format selection, edit, merge, clipboard or multi-app workflows. |
| Files and Messages scroll recovery | Veto the previous vertical direction for the next pick so the controller can choose another already-ranked action. | Same allowed foreground app, same visible scrollable list, one newly recorded swipe, confirmed settled no effect and a viable alternative. Changing content, other apps and forced stops are untouched. |

`HOPA_APP_SKILLS=1` opts in; omit it or use `HOPA_APP_SKILLS=0` for the baseline. Hold `HOPA_SKILLS_V1`, the checkpoint, and all fallback settings fixed across a comparison. `HOPA_SKILLS_ALL_OFF=1` disables the new skills too. With a VLM enabled, the existing MAI stuck-scroll handoff still takes precedence. Without a VLM, that handoff now keeps the CPU rank and any eligible scroll veto instead of returning a fallback signal with no scores. The skills do not constrain what the VLM itself decides in its separate fallback path.

The Markor proof is independent of the stop. The opt-in runner can supply a read-only, timeout-bounded `agent.markor_note_reader(basename)` for a disposable AndroidWorld emulator. It must read the exact file from the known Markor folder and return `{basename: body_text}`, `{}` for confidently absent, or `None` on failure. Without this reader, the runner reports `unverified`. With it, the proof requires a newly present exact filename and body (only CRLF vs LF is normalized), separate from the grader. This patch contains no Android storage transport or task grader calls. The reader contract was tested with stubs only. Raw note content is not included in the new verdict field.

## CPU checks and evidence

From repo root, Python 3.10+:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 integrations/androidworld/app_skills/replay.py
PYTHONDONTWRITEBYTECODE=1 python3 integrations/androidworld/app_verification/replay.py
```

The replay tests include paired same-input cases around the real HOPA policy and controller adapter, with synthetic ranker scores held fixed. Markor switches from premature Save to a targeted body offer, then releases Save once the modeled screen contains the exact body. The modeled file check rejects empty and truncated notes, approves the complete new note and leaves missing or stale evidence unverified. Files and Messages fixtures switch from a repeated down scroll to the next-ranked node; a productive scroll still wins. Fixtures do not show that the second action really completes a device task. One published HOPA Wi-Fi decision remains unchanged at `i4`; it is nonterminal and tests regression only. Reported historical Markor and scroll failures motivated the fixtures but were not replayed from raw HOPA traces. No Android emulator, H100, device, checkpoint or VLM was run for this patch. No AndroidWorld accuracy gain is measured.

The approach is inspired by [Lusor's AndroidWorld method](https://github.com/lusor-ai/androidworld/blob/main/METHOD.md): open relevant app guidance, rather than wire benchmark task names to scripts. This patch implements its own screen- and app-scoped rules. Markor 2.10.9 (APK version 146) was used to check the create-dialog resource IDs and name-plus-extension behavior. The titleless-flow and stuck-wrapper replays model the live diagnostic gates, with synthetic UI and fixed scores. They do not show that an actual emulator exposes all required dialog fields or gives the editor a viable rank after the commit guard is suppressed. It does not use Lusor's benchmark traces or task answers. Lusor's full-system score is not a skills-only comparison.

## Patch base

Use `hopa-app-skills.patch` on `sef1-app-verification-skills`, base `7bd70739a5dc97c2980ad1837a5e0e666af871d7`:

```sh
git apply --check /path/to/hopa-app-skills.patch
git apply /path/to/hopa-app-skills.patch
```

### Files: exact single-file delete (CPU-only, experimental)

With `HOPA_APP_SKILLS=1` and no VLM, the MAI wrapper supports an explicit
single file, single folder, and named internal-storage root. The AndroidWorld
prompt form and one quoted Files form are accepted. No benchmark state or grader
is used to select the target; the name and location come from the goal. The independent reader
must establish that the exact target is present before the skill is usable. Use
`run_task.py --files-disposable-root 'CONFIGURED BENCHMARK ROOT'` only for a
private disposable emulator; the supplied name must match the root in the goal.
The runtime independently queries Android's external-storage provider for its
unique canonical `primary` / `primary:` row for Android user 0 and compares the
title with the OS device name. For the AndroidWorld prompt form, the configured
benchmark root names this verified primary volume. For an ordinary quoted Files
request, the requested name must already equal the verified title. The exact
proven provider title, not an inferred alias or model number, is used in the
drawer and breadcrumbs. If the provider query is
denied, missing, ambiguous, or inconsistent, no root selection or deletion is
attempted. No file bytes are read. Phones and non-primary roots are unsupported.

The skill binds the current DocumentsUI root/folder from fresh breadcrumbs and
matches the exact title under a single list row by raw-tree ancestry. Before
starting deletion it requires a selected target from its own preceding long
press, a single-selection count, then the exact single-file question in the
positive button's own dialog window. It does not use relaxed string matching,
press Delete on an unbound selection, affect multiple files, or treat a file
scrolling out of view as proof. Missing, ambiguous, or inconsistent evidence
stops this goal rather than falling through to arbitrary taps. If the file is
not visible, search is restricted to the verified list: at most three swipes,
reversing at most once after a settled ineffective swipe, plus bounded exact
root/folder navigation. The unique same-window `Show roots` control can bind
when its absent ID is represented as `None` or empty text, but only at the
matching bounds with the exact drawer description. No global CPU low-confidence or VLM fallback policy is
changed by this skill.

The separate result field `files_delete_verification` requires exact-path
presence before the actions and exact-path absence after the observed confirm.
A missing or unreadable parent directory does not prove absence. The benchmark
still grades independently. The modeled fixtures cover DocumentsUI's AOSP
Android 13 layouts and texts; OEM, locale and actual accessibility differences
can make this skill stop. No Files task success is claimed before a live run.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 integrations/androidworld/app_skills/replay_files_delete.py
# After building awbridge, test the real bridge against a synthetic device:
PYTHONDONTWRITEBYTECODE=1 python3 integrations/androidworld/app_skills/replay_files_bridge.py /path/to/awbridge
```
