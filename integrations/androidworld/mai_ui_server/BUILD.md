# mai_ui_server

Multimodal `llama.cpp` (`libmtmd`) inference server for 4-bit quantized **MAI-UI-2B** (`Q4_K_M` GGUF + `F16`/`Q8_0` `mmproj`).

## Build

```bash
cmake -S integrations/androidworld/mai_ui_server -B build/mai_ui_server \
  -DLLAMA_CPP_DIR=<optional path to llama.cpp checkout> \
  -DHOPA_ENABLE_VULKAN=OFF
cmake --build build/mai_ui_server --config Release -j
```

## Run

```bash
./build/mai_ui_server/mai_ui_server \
  /path/to/MAI-UI-2B.Q4_K_M.gguf \
  /path/to/MAI-UI-2B.mmproj-Q8_0.gguf \
  4 4096 0
```

Wait for `READY` on stdout, then drive via `integrations/androidworld/mai_ui_client.py`.
