#include <jni.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

namespace {

struct MaiUiSession {
    llama_model * model = nullptr;
    llama_context * context = nullptr;
    mtmd_context * mtmd = nullptr;
    const llama_vocab * vocab = nullptr;
};

std::atomic<bool> g_mai_cancel{false};

std::string to_string(JNIEnv * env, jstring value) {
    if (value == nullptr) return {};
    const char * chars = env->GetStringUTFChars(value, nullptr);
    if (chars == nullptr) return {};
    std::string out(chars);
    env->ReleaseStringUTFChars(value, chars);
    return out;
}

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string json_error(const std::string & message) {
    return "{\"error\":\"" + json_escape(message) + "\"}";
}

double elapsed_ms(
        const std::chrono::steady_clock::time_point & start,
        const std::chrono::steady_clock::time_point & end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_hopa_engine_llama_MaiUiMtmdEngine_nativeLoad(
        JNIEnv * env,
        jobject /* thiz */,
        jstring llmPath,
        jstring mmprojPath,
        jint contextTokens,
        jint threads,
        jint gpuLayers,
        jint minImageTokens,
        jint maxImageTokens) {
    const std::string modelPath = to_string(env, llmPath);
    const std::string projPath = to_string(env, mmprojPath);
    if (modelPath.empty() || projPath.empty()) return 0;

    llama_backend_init();

    llama_model_params modelParams = llama_model_default_params();
    modelParams.n_gpu_layers = gpuLayers;
    llama_model * model = llama_model_load_from_file(modelPath.c_str(), modelParams);
    if (model == nullptr) return 0;

    llama_context_params contextParams = llama_context_default_params();
    contextParams.n_ctx = static_cast<uint32_t>(contextTokens);
    contextParams.n_batch = 512;
    contextParams.n_threads = threads;
    contextParams.n_threads_batch = threads;
    llama_context * context = llama_init_from_model(model, contextParams);
    if (context == nullptr) {
        llama_model_free(model);
        return 0;
    }

    mtmd_context_params mtmdParams = mtmd_context_params_default();
    mtmdParams.use_gpu = gpuLayers > 0;
    mtmdParams.n_threads = threads;
    mtmdParams.warmup = false;
    if (minImageTokens > 0) mtmdParams.image_min_tokens = minImageTokens;
    if (maxImageTokens > 0) mtmdParams.image_max_tokens = maxImageTokens;

    mtmd_context * mtmd = mtmd_init_from_file(projPath.c_str(), model, mtmdParams);
    if (mtmd == nullptr) {
        llama_free(context);
        llama_model_free(model);
        return 0;
    }

    auto * session = new MaiUiSession{model, context, mtmd, llama_model_get_vocab(model)};
    return reinterpret_cast<jlong>(session);
}

JNIEXPORT void JNICALL
Java_com_hopa_engine_llama_MaiUiMtmdEngine_nativeFree(
        JNIEnv * /* env */,
        jobject /* thiz */,
        jlong handle) {
    auto * session = reinterpret_cast<MaiUiSession *>(handle);
    if (session == nullptr) return;
    if (session->mtmd != nullptr) mtmd_free(session->mtmd);
    if (session->context != nullptr) llama_free(session->context);
    if (session->model != nullptr) llama_model_free(session->model);
    delete session;
}

JNIEXPORT void JNICALL
Java_com_hopa_engine_llama_MaiUiMtmdEngine_nativeCancel(
        JNIEnv * /* env */,
        jobject /* thiz */) {
    g_mai_cancel.store(true);
}

JNIEXPORT jstring JNICALL
Java_com_hopa_engine_llama_MaiUiMtmdEngine_nativeMediaMarker(
        JNIEnv * env,
        jobject /* thiz */,
        jlong handle) {
    auto * session = reinterpret_cast<MaiUiSession *>(handle);
    const char * marker = (session != nullptr && session->mtmd != nullptr)
            ? mtmd_get_marker(session->mtmd)
            : mtmd_default_marker();
    return env->NewStringUTF(marker != nullptr ? marker : "<__media__>");
}

JNIEXPORT jstring JNICALL
Java_com_hopa_engine_llama_MaiUiMtmdEngine_nativeApplyTemplate(
        JNIEnv * env,
        jobject /* thiz */,
        jlong handle,
        jobjectArray roles,
        jobjectArray contents) {
    auto * session = reinterpret_cast<MaiUiSession *>(handle);
    if (session == nullptr || roles == nullptr || contents == nullptr) {
        return env->NewStringUTF("");
    }
    const char * tmpl = llama_model_chat_template(session->model, nullptr);
    if (tmpl == nullptr) {
        return env->NewStringUTF("");
    }
    const jsize count = env->GetArrayLength(roles);
    if (count <= 0 || count != env->GetArrayLength(contents)) {
        return env->NewStringUTF("");
    }
    std::vector<std::string> roleText;
    std::vector<std::string> contentText;
    roleText.reserve(static_cast<size_t>(count));
    contentText.reserve(static_cast<size_t>(count));
    for (jsize i = 0; i < count; ++i) {
        auto role = static_cast<jstring>(env->GetObjectArrayElement(roles, i));
        auto content = static_cast<jstring>(env->GetObjectArrayElement(contents, i));
        roleText.push_back(to_string(env, role));
        contentText.push_back(to_string(env, content));
        env->DeleteLocalRef(role);
        env->DeleteLocalRef(content);
    }
    std::vector<llama_chat_message> messages;
    messages.reserve(static_cast<size_t>(count));
    for (jsize i = 0; i < count; ++i) {
        messages.push_back({roleText[static_cast<size_t>(i)].c_str(),
                            contentText[static_cast<size_t>(i)].c_str()});
    }
    const int32_t needed = llama_chat_apply_template(
            tmpl, messages.data(), messages.size(), true, nullptr, 0);
    if (needed <= 0) {
        return env->NewStringUTF("");
    }
    std::vector<char> buffer(static_cast<size_t>(needed) + 1);
    const int32_t written = llama_chat_apply_template(
            tmpl, messages.data(), messages.size(), true, buffer.data(),
            static_cast<int32_t>(buffer.size()));
    if (written <= 0) {
        return env->NewStringUTF("");
    }
    buffer[static_cast<size_t>(written)] = '\0';
    return env->NewStringUTF(buffer.data());
}

JNIEXPORT jstring JNICALL
Java_com_hopa_engine_llama_MaiUiMtmdEngine_nativeCompleteMultimodal(
        JNIEnv * env,
        jobject /* thiz */,
        jlong handle,
        jstring prompt,
        jobjectArray imageBuffers,
        jint maxTokens,
        jfloat temperature,
        jfloat topP,
        jint topK,
        jfloat repeatPenalty) {
    auto * session = reinterpret_cast<MaiUiSession *>(handle);
    if (session == nullptr || session->mtmd == nullptr) {
        return env->NewStringUTF(json_error("MAI-UI-2B mtmd session not loaded").c_str());
    }

    // Reset cancellation per inference call; nativeCancel() is intended to abort an in-flight call.
    g_mai_cancel.store(false);
    llama_memory_clear(llama_get_memory(session->context), true);

    const std::string promptText = to_string(env, prompt);
    if (promptText.empty()) {
        return env->NewStringUTF(json_error("empty prompt").c_str());
    }

    const auto tPrefillStart = std::chrono::steady_clock::now();

    std::vector<mtmd_bitmap *> bitmaps;
    const jsize nImages = imageBuffers != nullptr ? env->GetArrayLength(imageBuffers) : 0;
    bitmaps.reserve(static_cast<size_t>(nImages));

    auto cleanupBitmaps = [&]() {
        for (mtmd_bitmap * bmp : bitmaps) {
            if (bmp != nullptr) mtmd_bitmap_free(bmp);
        }
        bitmaps.clear();
    };

    for (jsize i = 0; i < nImages; ++i) {
        auto jBytes = static_cast<jbyteArray>(env->GetObjectArrayElement(imageBuffers, i));
        if (jBytes == nullptr) {
            cleanupBitmaps();
            return env->NewStringUTF(json_error("null image buffer").c_str());
        }
        const jsize len = env->GetArrayLength(jBytes);
        jbyte * raw = env->GetByteArrayElements(jBytes, nullptr);
        mtmd_helper_bitmap_wrapper wrapper = mtmd_helper_bitmap_init_from_buf(
                session->mtmd,
                reinterpret_cast<const unsigned char *>(raw),
                static_cast<size_t>(len),
                false,
                mtmd_helper_init_opt_default());
        env->ReleaseByteArrayElements(jBytes, raw, JNI_ABORT);
        env->DeleteLocalRef(jBytes);
        if (wrapper.bitmap == nullptr) {
            cleanupBitmaps();
            return env->NewStringUTF(json_error("failed to decode screenshot buffer").c_str());
        }
        bitmaps.push_back(wrapper.bitmap);
    }

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    mtmd_input_text inputText{promptText.c_str(), promptText.size(), true, true};
    const int32_t tokRc = mtmd_tokenize(
            session->mtmd,
            chunks,
            &inputText,
            bitmaps.empty() ? nullptr : bitmaps.data(),
            bitmaps.size());
    cleanupBitmaps();

    if (tokRc != 0) {
        mtmd_input_chunks_free(chunks);
        return env->NewStringUTF(json_error("mtmd_tokenize failed (marker/bitmap mismatch or encode error)").c_str());
    }

    llama_pos nPast = 0;
    const int32_t evalRc = mtmd_helper_eval_chunks(
            session->mtmd,
            session->context,
            chunks,
            /* n_past */ 0,
            /* seq_id */ 0,
            /* n_batch */ 512,
            /* logits_last */ true,
            &nPast);
    mtmd_input_chunks_free(chunks);

    if (evalRc != 0) {
        return env->NewStringUTF(json_error("mtmd_helper_eval_chunks failed").c_str());
    }

    const auto tPrefillEnd = std::chrono::steady_clock::now();
    const double prefillMs = elapsed_ms(tPrefillStart, tPrefillEnd);
    const int32_t promptTokens = static_cast<int32_t>(nPast);

    llama_sampler_chain_params samplerParams = llama_sampler_chain_default_params();
    llama_sampler * chain = llama_sampler_chain_init(samplerParams);
    if (repeatPenalty > 1.0f) {
        llama_sampler_chain_add(
                chain,
                llama_sampler_init_penalties(
                        llama_vocab_n_tokens(session->vocab), 64, repeatPenalty, 0.0f, 0.0f));
    }
    if (topK > 0) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(topK));
    }
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(topP, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_min_p(0.05f, 1));
    if (temperature > 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    } else {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    }

    const auto tDecodeStart = std::chrono::steady_clock::now();
    std::string out;
    int32_t generated = 0;
    for (; generated < maxTokens && !g_mai_cancel.load(); ++generated) {
        llama_token token = llama_sampler_sample(chain, session->context, -1);
        if (llama_vocab_is_eog(session->vocab, token)) break;
        char piece[256];
        const int32_t length =
                llama_token_to_piece(session->vocab, token, piece, sizeof(piece), 0, true);
        if (length > 0) {
            out.append(piece, static_cast<size_t>(length));
        }
        llama_batch next = llama_batch_get_one(&token, 1);
        if (llama_decode(session->context, next) != 0) break;
    }
    const auto tDecodeEnd = std::chrono::steady_clock::now();
    llama_sampler_free(chain);

    const double decodeMs = elapsed_ms(tDecodeStart, tDecodeEnd);
    const double tokPerSec = decodeMs > 0.0 ? (static_cast<double>(generated) * 1000.0 / decodeMs) : 0.0;

    char jsonBuf[512];
    std::snprintf(
            jsonBuf,
            sizeof(jsonBuf),
            "{\"prefill_ms\":%.3f,\"decode_ms\":%.3f,\"prompt_tokens\":%d,"
            "\"generated_tokens\":%d,\"tokens_per_sec\":%.3f,\"text\":\"",
            prefillMs,
            decodeMs,
            promptTokens,
            generated,
            tokPerSec);
    std::string result(jsonBuf);
    result += json_escape(out);
    result += "\"}";
    return env->NewStringUTF(result.c_str());
}

}  // extern "C"
