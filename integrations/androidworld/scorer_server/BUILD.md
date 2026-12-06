# scorer_server

A small C++ program that scores one step: it loads the GGUF once, then answers one line per step.

Protocol (also in the header of scorer_server.cpp)
- start: `scorer_server <model.gguf> <threads>`; it prints `READY` when loaded
- in: one line per step, tab-separated hex strings: goal, history, screen text, then one string per candidate (at least two)
- out: `OK <ms> <history_trimmed 0/1> <prefix_tokens> <score> <score> ...` or `ERR <reason>`
- fixed in the source: context 512 tokens, rank pooling, CPU only, candidates packed in chunks that share one prefix, no candidate dropped

Build
- Needs llama.cpp. We used release b12534 (https://github.com/ggml-org/llama.cpp). The program uses the C API in `llama.h`.
- Build llama.cpp as shared or static libs, then compile this file against `llama.h` and link `libllama` and `libggml`, for example
  `g++ -O2 -std=c++17 scorer_server.cpp -I<llama.cpp>/include -I<llama.cpp>/ggml/include -L<llama.cpp build>/bin -lllama -lggml -o scorer_server`.
- That compile line is a template. We did not re-run it for this repo, and library names differ between llama.cpp versions. Unverified.

Check
- `printf` is not enough here (hex input). Use `scorer_client.Scorer(<server>, <gguf>)` from the parent folder: it waits for READY and returns scores.
