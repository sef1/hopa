# scorer_server

A small C++ program that scores one step: it loads the GGUF once, then answers one line per step.

Protocol (also in the header of scorer_server.cpp)
- start: `scorer_server <model.gguf> <threads>`; it prints `READY` when loaded
- in: one line per step, tab-separated hex strings: goal, history, screen text, then one string per candidate (at least two)
- out: `OK <ms> <history_trimmed 0/1> <prefix_tokens> <score> <score> ...` or `ERR <reason>`
- fixed in the source: context 512 tokens, rank pooling, CPU only, candidates packed in chunks that share one prefix, no candidate dropped

## Packed shared-prefix attention (DROIDFLOW_MMBERT_PACKED)

The scorer now builds against llama.cpp `b12534` patched with the
`DROIDFLOW_MMBERT_PACKED` fast path (ported from DroidFlowBench): a 2-kernel CPU
attention op in `modern-bert.cpp` (`droidflow_mmbert_packed_attn_op`) plus the
asymmetric `seq_set(query) ⊆ seq_set(key)` masking in `llama-graph.cpp`. The packed
batch layout the scorer already submits (shared prefix broadcast to all candidate
sequences via `seq_id`, each candidate seeing only prefix + itself) is detected by
`extract_packed_layout` and routed through the specialized kernel instead of the full
`O(T²)` self-attention matrix.

The patch is `patches/apply_mmbert_packed.cmake` (idempotent) and is applied during
CMake configure.

## Build

Requires CMake ≥ 3.22.1 and a C++17 compiler (MinGW-w64, MSVC, or clang).

```bash
cmake -S integrations/androidworld/scorer_server -B <build-dir> \
  -DLLAMA_SRC_DIR=<path to llama.cpp b12534> -DCMAKE_BUILD_TYPE=Release
cmake --build <build-dir> -j
```

- `LLAMA_SRC_DIR` points at a local llama.cpp `b12534` checkout (fast, no network).
  If omitted, CMake downloads `ggml-org/llama.cpp` `b12534` via FetchContent.
- On Windows with MinGW-w64, use the `MinGW Makefiles` generator:
  `cmake ... -G "MinGW Makefiles"`.

Example (Windows, MinGW + Android SDK CMake):

```powershell
cmake -S integrations/androidworld/scorer_server -B integrations/androidworld/scorer_server/build \
  -G "MinGW Makefiles" -DLLAMA_SRC_DIR=.../llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build integrations/androidworld/scorer_server/build -j
```

## Check

- `printf` is not enough here (hex input). Use `scorer_client.Scorer(<server>, <gguf>)` from the parent folder: it waits for READY and returns scores.
- The scorer uses the history-format input (`task: / | prior_actions: / | screen: / candidate: ` prefixes, see `train_prep/shared_policy.py`). It is paired with the `mmbert_history6` / `mmbert_no_history` GGUFs (or the published `c1_last_f32.gguf`).
