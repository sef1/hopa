# HOPA verification skills: CPU replay

```sh
PYTHONDONTWRITEBYTECODE=1 python3 integrations/androidworld/app_verification/replay.py
```

Run from the repository root with Python 3.10 or later. No install, network, model load, ADB, Android emulator or GPU. The replay does not send results anywhere. For this assert-based replay, do not use Python optimization (`-O` or `PYTHONOPTIMIZE`).

## What is being compared

The existing HOPA policy can request a stop on commit, cap, no progress, or other conditions. A stop is not proof of failure or success. Report the existing stop and a separate app-specific verdict from fresh read-only evidence. HOPA keeps the same scores, actions and stop behavior; the verifier never rescues an incomplete task or replaces AndroidWorld's external grader.

- **New: Contacts save.** A previously absent contact ID must now carry both the requested name and number. Missing, duplicate or stale evidence cannot certify success. The adapter records only the verdict, reason and timing. It is meant for an explicitly approved disposable AndroidWorld emulator, never a personal device. No live test of the provider route or runtime integration has been done.
- **Control: Settings Wi-Fi.** A fresh switch and an independent system setting must agree and match the request. This reuses the verification idea already in HOPA v0; only its replay postcondition is here.

## Evidence

14 modeled Contacts stop cases use the actual published HOPA p3 finish policy with constructed app evidence. One correct create was verified, six postconditions were not met, seven had insufficient evidence. The modeled cases are not user/device episodes or an estimate of a false-success rate. Five Wi-Fi cases are fixtures. One already tracked HOPA Wi-Fi rank step is nonterminal and cannot establish success; the replay preserves its rank pick and reports it unverified. The shadow adapter and ADB output parser are exercised only with local stubs.

The public source snapshot is HOPA `dev/mai-ui-2b-fallback` commit `ab7edb7745045496487cfe1229886fe7aa9dc2fc`; the replay uses the existing `../aw_policy_p3.py` and `../rank_step_obs02.jsonl` directly. No new run logs, captured traces, weights, or user records are included. Compare with Lusor's AndroidWorld method for the separate app-specific verification pattern, not for HOPA results. No Lusor action trace is used as if it were HOPA's.

Do not run `contact_shadow.py` as a command. It is the optional shadow hook for a later approved live experiment. It is not wired into the runtime. If a later experiment uses it, supply a non-raising verdict sink. The replay above is the complete CPU-only workflow.
