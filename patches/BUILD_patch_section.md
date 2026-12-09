## Required patch: DROIDFLOW_MMBERT_PACKED (packed-batch attention for mmBERT)

The scorer's scores depend on a llama.cpp patch that is NOT part of stock release b12534.
Building against unpatched b12534 compiles and runs, but produces materially different scores
(on our recorded step: the goal-relevant candidate scored -18.90 instead of -10.86), which
changes what the agent picks. The published results were produced with the patch applied.

`droidflow_mmbert_packed_b12534.patch` (this folder) carries the full change: a packed-batch
attention kernel for ModernBERT (mmBERT) where one prefix is shared by N candidate
sequences in a single batch. It touches three files:

- src/models/modern-bert.cpp  (custom packed attention op, marker DROIDFLOW_MMBERT_PACKED)
- src/llama-graph.h           (packed_mmbert_meta / packed_layer_ctx metadata)
- src/llama-graph.cpp         (packed-layout extraction from the ubatch, marker DROIDFLOW_MMBERT_PACKED_V2)

Apply, rebuild, link:

```
tar xzf llama_b12534.tar.gz                      # or git checkout of tag b12534
cd llama.cpp-b12534
patch -p1 < droidflow_mmbert_packed_b12534.patch # 3 files, applies clean, no offsets
cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build --target llama -j
g++ -O2 -std=c++17 scorer_server.cpp -I include -I ggml/include \
    -L build/bin -lllama -lggml -Wl,-rpath,$PWD/build/bin -o scorer_server
```

Check the patch is in effect: score a recorded step and compare against the published
scores (goal-relevant candidate within 1e-3). A fast smoke check is the README scorer
check plus one recorded rank_log step; the numbers should match to float noise.
