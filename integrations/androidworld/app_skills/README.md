# HOPA AndroidWorld: two opt-in action skills

This patch adds two skills to the AndroidWorld P6 controller, including the mmBERT path in the MAI fallback wrapper. It does not change the checkpoint, VLM prompt, Android app, or existing Contacts and Wi-Fi verifiers. It is off by default.

| Skill | Controller decision | Evidence needed |
| --- | --- | --- |
| Markor note | A filename-dialog OK that opens the requested blank editor is not final Save. Veto a premature Save and offer the literal goal body to the specific editable candidate. Do not overwrite nonempty content. | A fresh Markor tree with the known editor resource and exact requested title. No full filename is guessed from a title stem. Markor versions that hide the extension may not activate this skill for extension-bearing requests. No changes to filename/format selection, edit, merge, clipboard or multi-app workflows. |
| Files and Messages scroll recovery | Veto the previous vertical direction for the next pick so the controller can choose another already-ranked action. | Same allowed foreground app, same visible scrollable list, one newly recorded swipe, confirmed settled no effect and a viable alternative. Changing content, other apps and forced stops are untouched. |

`HOPA_APP_SKILLS=1` opts in; omit it or use `HOPA_APP_SKILLS=0` for the baseline. Hold `HOPA_SKILLS_V1`, the checkpoint, and all fallback settings fixed across a comparison. `HOPA_SKILLS_ALL_OFF=1` disables the new skills too. The old MAI stuck-scroll handoff is unchanged and may take precedence. The skills do not constrain what the VLM itself decides in its separate fallback path.

The Markor proof is independent of the stop. The opt-in runner can supply a read-only, timeout-bounded `agent.markor_note_reader(basename)` for a disposable AndroidWorld emulator. It must read the exact file from the known Markor folder and return `{basename: body_text}`, `{}` for confidently absent, or `None` on failure. Without this reader, the runner reports `unverified`. With it, the proof requires a newly present exact filename and body (only CRLF vs LF is normalized), separate from the grader. This patch contains no Android storage transport or task grader calls. The reader contract was tested with stubs only. Raw note content is not included in the new verdict field.

## CPU checks and evidence

From repo root, Python 3.10+:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 integrations/androidworld/app_skills/replay.py
PYTHONDONTWRITEBYTECODE=1 python3 integrations/androidworld/app_verification/replay.py
```

The nine replay tests include paired same-input cases around the real HOPA policy and controller adapter, with synthetic ranker scores held fixed. Markor switches from premature Save to a targeted body offer, then releases Save once the modeled screen contains the exact body. The modeled file check rejects empty and truncated notes, approves the complete new note and leaves missing or stale evidence unverified. Files and Messages fixtures switch from a repeated down scroll to the next-ranked node; a productive scroll still wins. Fixtures do not show that the second action really completes a device task. One published HOPA Wi-Fi decision remains unchanged at `i4`; it is nonterminal and tests regression only. Reported historical Markor and scroll failures motivated the fixtures but were not replayed from raw HOPA traces. No Android emulator, H100, device, checkpoint or VLM was run for this patch. No AndroidWorld accuracy gain is measured.

The approach is inspired by [Lusor's AndroidWorld method](https://github.com/lusor-ai/androidworld/blob/main/METHOD.md): open relevant app guidance, rather than wire benchmark task names to scripts. This patch implements its own screen- and app-scoped rules. It does not use Lusor's benchmark traces or task answers. Lusor's full-system score is not a skills-only comparison.

## Patch base

Use `hopa-app-skills.patch` on `sef1-app-verification-skills`, base `7bd70739a5dc97c2980ad1837a5e0e666af871d7`:

```sh
git apply --check /path/to/hopa-app-skills.patch
git apply /path/to/hopa-app-skills.patch
```
