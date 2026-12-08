// Multimodal llama.cpp (libmtmd) inference server for 4-bit quantized MAI-UI-2B.
// Start: mai_ui_server <llm.gguf> <mmproj.gguf> [threads=4] [n_ctx=4096] [n_gpu_layers=0]
// Prints READY on stdout once loaded.
//
// Request line (tab-separated):
//   max_tokens\ttemp\ttop_p\ttop_k\tn_msgs\thex(role0)\thex(content0)...\tn_imgs\tb64(img0)...
// Response line (tab-separated):
//   OK\tprefill_ms\tdecode_ms\tprompt_tokens\tgenerated_tokens\ttok_per_sec\thex(output_text)
//   ERR\t<reason>
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::vector<std::string> split(const std::string & s, char delim) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == delim) {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

std::string unhex(const std::string & h) {
    std::string out;
    out.reserve(h.size() / 2);
    for (size_t i = 0; i + 1 < h.size(); i += 2) {
        out.push_back(static_cast<char>(std::strtol(h.substr(i, 2).c_str(), nullptr, 16)));
    }
    return out;
}

std::string tohex(const std::string & s) {
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        out.push_back(kHex[(c >> 4) & 0xF]);
        out.push_back(kHex[c & 0xF]);
    }
    return out;
}

std::vector<unsigned char> b64decode(const std::string & in) {
    static const int kTable[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<unsigned char> out;
    int val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (kTable[c] == -1) continue;
        val = (val << 6) + kTable[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<unsigned char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

double elapsed_ms(
        const std::chrono::steady_clock::time_point & a,
        const std::chrono::steady_clock::time_point & b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: mai_ui_server <llm.gguf> <mmproj.gguf> [threads=4] [n_ctx=4096] [n_gpu_layers=0]\n");
        return 2;
    }
    const char * llmPath = argv[1];
    const char * mmprojPath = argv[2];
    const int threads = argc >= 4 ? std::atoi(argv[3]) : 4;
    const int nCtx = argc >= 5 ? std::atoi(argv[4]) : 4096;
    const int gpuLayers = argc >= 6 ? std::atoi(argv[5]) : 0;

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = gpuLayers;
    llama_model * model = llama_model_load_from_file(llmPath, mp);
    if (!model) {
        std::fprintf(stderr, "failed to load llm: %s\n", llmPath);
        return 1;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(nCtx);
    cp.n_batch = 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        std::fprintf(stderr, "failed to init llama_context\n");
        return 1;
    }

    mtmd_context_params mparams = mtmd_context_params_default();
    mparams.use_gpu = gpuLayers > 0;
    mparams.n_threads = threads;
    mparams.warmup = false;
    mtmd_context * mtmd = mtmd_init_from_file(mmprojPath, model, mparams);
    if (!mtmd) {
        llama_free(ctx);
        llama_model_free(model);
        std::fprintf(stderr, "failed to init mtmd from mmproj: %s\n", mmprojPath);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const char * marker = mtmd_get_marker(mtmd);
    const std::string markerStr = marker ? marker : "<__media__>";

    std::puts("READY");
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        const auto fields = split(line, '\t');
        if (fields.size() < 6) {
            std::puts("ERR\tbad request format");
            std::fflush(stdout);
            continue;
        }
        const int maxTokens = std::max(1, std::atoi(fields[0].c_str()));
        const float temperature = static_cast<float>(std::atof(fields[1].c_str()));
        const float topP = static_cast<float>(std::atof(fields[2].c_str()));
        const int topK = std::atoi(fields[3].c_str());
        const size_t nMsgs = static_cast<size_t>(std::max(0, std::atoi(fields[4].c_str())));

        const size_t imgCountIdx = 5 + nMsgs * 2;
        if (fields.size() <= imgCountIdx) {
            std::puts("ERR\ttruncated message fields");
            std::fflush(stdout);
            continue;
        }
        std::vector<std::string> roles(nMsgs);
        std::vector<std::string> contents(nMsgs);
        std::vector<llama_chat_message> chatMsgs(nMsgs);
        for (size_t i = 0; i < nMsgs; ++i) {
            roles[i] = unhex(fields[5 + i * 2]);
            contents[i] = unhex(fields[5 + i * 2 + 1]);
            chatMsgs[i] = {roles[i].c_str(), contents[i].c_str()};
        }

        const size_t nImgs = static_cast<size_t>(std::max(0, std::atoi(fields[imgCountIdx].c_str())));
        if (fields.size() < imgCountIdx + 1 + nImgs) {
            std::puts("ERR\ttruncated image fields");
            std::fflush(stdout);
            continue;
        }

        std::string prompt;
        const char * tmpl = llama_model_chat_template(model, nullptr);
        if (tmpl && !chatMsgs.empty()) {
            const int32_t needed = llama_chat_apply_template(
                    tmpl, chatMsgs.data(), chatMsgs.size(), true, nullptr, 0);
            if (needed > 0) {
                std::vector<char> buf(static_cast<size_t>(needed) + 1);
                const int32_t written = llama_chat_apply_template(
                        tmpl, chatMsgs.data(), chatMsgs.size(), true, buf.data(),
                        static_cast<int32_t>(buf.size()));
                if (written > 0) {
                    prompt.assign(buf.data(), static_cast<size_t>(written));
                }
            }
        }
        if (prompt.empty()) {
            for (size_t i = 0; i < nMsgs; ++i) {
                prompt += roles[i] + ": " + contents[i] + "\n\n";
            }
            prompt += "assistant:";
        }
        if (markerStr != "<__media__>") {
            size_t pos = 0;
            while ((pos = prompt.find("<__media__>", pos)) != std::string::npos) {
                prompt.replace(pos, 11, markerStr);
                pos += markerStr.size();
            }
        }

        llama_memory_clear(llama_get_memory(ctx), true);
        const auto tPrefill0 = std::chrono::steady_clock::now();

        std::vector<mtmd_bitmap *> bitmaps;
        bool imgOk = true;
        for (size_t i = 0; i < nImgs; ++i) {
            auto bytes = b64decode(fields[imgCountIdx + 1 + i]);
            auto w = mtmd_helper_bitmap_init_from_buf(
                    mtmd, bytes.data(), bytes.size(), false, mtmd_helper_init_opt_default());
            if (!w.bitmap) {
                imgOk = false;
                break;
            }
            bitmaps.push_back(w.bitmap);
        }
        if (!imgOk) {
            for (auto * b : bitmaps) mtmd_bitmap_free(b);
            std::puts("ERR\timage decode failed");
            std::fflush(stdout);
            continue;
        }

        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        mtmd_input_text inp{prompt.c_str(), prompt.size(), true, true};
        const int32_t tokRc = mtmd_tokenize(
                mtmd, chunks, &inp, bitmaps.empty() ? nullptr : bitmaps.data(), bitmaps.size());
        for (auto * b : bitmaps) mtmd_bitmap_free(b);

        if (tokRc != 0) {
            mtmd_input_chunks_free(chunks);
            std::puts("ERR\tmtmd_tokenize failed");
            std::fflush(stdout);
            continue;
        }

        llama_pos nPast = 0;
        const int32_t evalRc = mtmd_helper_eval_chunks(mtmd, ctx, chunks, 0, 0, 512, true, &nPast);
        mtmd_input_chunks_free(chunks);
        if (evalRc != 0) {
            std::puts("ERR\tmtmd_helper_eval_chunks failed");
            std::fflush(stdout);
            continue;
        }
        const double prefillMs = elapsed_ms(tPrefill0, std::chrono::steady_clock::now());
        const int32_t promptTokens = static_cast<int32_t>(nPast);

        llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        // Repetition penalty first, so greedy decoding does not loop on the same
        // `<tool_call>` block (observed with Qwen3-VL on GUI tasks at temperature 0).
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(
            llama_vocab_n_tokens(vocab), 64, 1.05f, 0.0f, 0.0f));
        if (topK > 0) llama_sampler_chain_add(chain, llama_sampler_init_top_k(topK));
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(topP, 1));
        llama_sampler_chain_add(chain, llama_sampler_init_min_p(0.05f, 1));
        if (temperature > 0.0f) {
            llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature));
            llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
        } else {
            llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        }

        const auto tDec0 = std::chrono::steady_clock::now();
        std::string out;
        int32_t generated = 0;
        for (; generated < maxTokens; ++generated) {
            llama_token tok = llama_sampler_sample(chain, ctx, -1);
            if (llama_vocab_is_eog(vocab, tok)) break;
            char piece[256];
            const int32_t len = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, true);
            if (len > 0) out.append(piece, static_cast<size_t>(len));
            llama_batch next = llama_batch_get_one(&tok, 1);
            if (llama_decode(ctx, next) != 0) break;
        }
        const double decodeMs = elapsed_ms(tDec0, std::chrono::steady_clock::now());
        llama_sampler_free(chain);

        const double tokSec = decodeMs > 0.0 ? (static_cast<double>(generated) * 1000.0 / decodeMs) : 0.0;
        std::printf(
                "OK\t%.3f\t%.3f\t%d\t%d\t%.3f\t%s\n",
                prefillMs,
                decodeMs,
                promptTokens,
                generated,
                tokSec,
                tohex(out).c_str());
        std::fflush(stdout);
    }

    mtmd_free(mtmd);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
