# Idempotent patch script for bundled llama.cpp (b12534) adding:
#   1. Asymmetric shared-prefix sequence subset masking in llm_graph_input_attn_no_cache
#      (seq_set(query) subseteq seq_set(key)) + packed layout metadata extraction.
#   2. True 2-kernel attn_packed CPU op in modern-bert.cpp (Kernel 1: (P+S)xP Prefix+Cross,
#      Kernel 2: varlen Nx(L_k x L_k) Self + Online-LSE merge, SWA-aware).

if(NOT DEFINED LLAMA_SRC_DIR OR NOT EXISTS "${LLAMA_SRC_DIR}/src/llama-graph.h")
    message(FATAL_ERROR "apply_mmbert_packed.cmake: invalid LLAMA_SRC_DIR=${LLAMA_SRC_DIR}")
endif()

# ---------------------------------------------------------------------------
# 1. Patch src/llama-graph.h
# ---------------------------------------------------------------------------
set(_hdr "${LLAMA_SRC_DIR}/src/llama-graph.h")
file(READ "${_hdr}" _hdr_txt)
string(FIND "${_hdr_txt}" "DROIDFLOW_MMBERT_PACKED" _hdr_patched)
if(_hdr_patched EQUAL -1)
    string(REPLACE
        "#include <vector>\n"
        "#include <vector>\n#include <deque>\n"
        _hdr_txt "${_hdr_txt}"
    )

    set(_hdr_old
"class llm_graph_input_attn_no_cache : public llm_graph_input_i {
public:
    llm_graph_input_attn_no_cache(const llama_hparams & hparams, const llama_cparams & cparams) :
        hparams(hparams),
        cparams(cparams) {
    }
    ~llm_graph_input_attn_no_cache() = default;

    void set_input(const llama_ubatch * ubatch) override;

    // n_tokens == n_batch, n_kv == n_tokens padded to 256
    llm_attn_mask self_attn_mask;
    llm_attn_mask self_attn_mask_swa;

    const llama_hparams hparams;
    const llama_cparams cparams;
};"
    )
    set(_hdr_new
"class llm_graph_input_attn_no_cache : public llm_graph_input_i {
public:
    llm_graph_input_attn_no_cache(const llama_hparams & hparams, const llama_cparams & cparams) :
        hparams(hparams),
        cparams(cparams) {
    }
    ~llm_graph_input_attn_no_cache() = default;

    // DROIDFLOW_MMBERT_PACKED: metadata for [Prefix (0..P-1) | Cand_0 | ... | Cand_{N-1}]
    struct packed_mmbert_meta {
        bool is_packed = false;
        int32_t P = 0;
        int32_t N = 0;
        int32_t T = 0;
        std::vector<int32_t> cand_start;
        std::vector<int32_t> cand_end;
        std::vector<int32_t> cand_id_of_tok;
        std::vector<int32_t> pos;
    };

    struct packed_layer_ctx {
        const packed_mmbert_meta * meta = nullptr;
        float scale = 1.0f;
        int32_t half_n_swa = 0;
        bool is_swa = false;
    };

    static bool is_packed_layout(const llama_ubatch * ubatch);

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    // n_tokens == n_batch, n_kv == n_tokens padded to 256
    llm_attn_mask self_attn_mask;
    llm_attn_mask self_attn_mask_swa;

    mutable packed_mmbert_meta packed_meta;
    std::deque<packed_layer_ctx> packed_layers;
    bool built_packed = false;

    const llama_hparams hparams;
    const llama_cparams cparams;
};"
    )
    string(FIND "${_hdr_txt}" "${_hdr_old}" _idx)
    if(_idx EQUAL -1)
        message(FATAL_ERROR "Failed to match llm_graph_input_attn_no_cache in llama-graph.h")
    endif()
    string(REPLACE "${_hdr_old}" "${_hdr_new}" _hdr_txt "${_hdr_txt}")
    file(WRITE "${_hdr}" "${_hdr_txt}")
    message(STATUS "DroidFlowBench: Patched llama-graph.h for DROIDFLOW_MMBERT_PACKED")
endif()

# ---------------------------------------------------------------------------
# 2. Patch src/llama-graph.cpp
# ---------------------------------------------------------------------------
set(_cpp "${LLAMA_SRC_DIR}/src/llama-graph.cpp")
file(READ "${_cpp}" _cpp_txt)
string(FIND "${_cpp_txt}" "DROIDFLOW_MMBERT_PACKED" _cpp_patched)
set(_cpp_v2_old
"static bool extract_packed_layout(const llama_ubatch * ubatch, llm_graph_input_attn_no_cache::packed_mmbert_meta * out) {
    if (!ubatch || ubatch->n_tokens <= 1 || ubatch->n_seqs_unq < 2) {
        return false;
    }")
set(_cpp_v2_new
"// DROIDFLOW_MMBERT_PACKED_V2
static bool extract_packed_layout(const llama_ubatch * ubatch, llm_graph_input_attn_no_cache::packed_mmbert_meta * out) {
    if (out) {
        *out = {};
    }
    if (!ubatch || ubatch->n_tokens <= 1 || ubatch->n_seqs_unq < 2) {
        return false;
    }")
set(_cpp_v2_reuse_old
"bool llm_graph_input_attn_no_cache::can_reuse(const llm_graph_params & params) {
    return built_packed == is_packed_layout(&params.ubatch);
}

void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    if (!extract_packed_layout(ubatch, &packed_meta)) {
        packed_meta.is_packed = false;
    }")
set(_cpp_v2_reuse_new
"bool llm_graph_input_attn_no_cache::can_reuse(const llm_graph_params & params) {
    packed_mmbert_meta next_meta;
    const bool next_packed = extract_packed_layout(&params.ubatch, &next_meta);
    if (built_packed != next_packed) {
        return false;
    }
    if (!built_packed) {
        return true;
    }
    return packed_meta.P == next_meta.P &&
           packed_meta.N == next_meta.N &&
           packed_meta.T == next_meta.T &&
           packed_meta.cand_start == next_meta.cand_start &&
           packed_meta.cand_end   == next_meta.cand_end;
}

void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    if (!extract_packed_layout(ubatch, &packed_meta)) {
        packed_meta = {};
    }")

if(_cpp_patched EQUAL -1)
    set(_cpp_old
"void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    const int64_t n_kv     = self_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    const auto fill_mask = [&](auto * data, int64_t ne, int n_swa, llama_swa_type swa_type, bool causal, const int32_t * group) {
        using T = std::remove_reference_t<decltype(*data)>;
        std::fill(data, data + ne, llama_cast<T>(-INFINITY));

        for (int i1 = 0; i1 < n_tokens; ++i1) {
            const llama_seq_id s1 = ubatch->seq_id[i1][0];
            const llama_pos    p1 = ubatch->pos[i1];
            const int32_t      g1 = group ? group[i1] : 0;

            const uint64_t idst = i1*n_kv;

            for (int i0 = 0; i0 < n_tokens; ++i0) {
                const llama_seq_id s0 = ubatch->seq_id[i0][0];
                const llama_pos p0    = ubatch->pos[i0];
                const int32_t   g0    = group ? group[i0] : 0;

                // mask different sequences
                if (s0 != s1) {
                    continue;
                }"
    )
    set(_cpp_new
"// DROIDFLOW_MMBERT_PACKED helpers
static bool extract_packed_layout(const llama_ubatch * ubatch, llm_graph_input_attn_no_cache::packed_mmbert_meta * out) {
    if (!ubatch || ubatch->n_tokens <= 1 || ubatch->n_seqs_unq < 2) {
        return false;
    }
    const int32_t T = static_cast<int32_t>(ubatch->n_tokens);
    const int32_t N = static_cast<int32_t>(ubatch->n_seqs_unq);
    int32_t P = 0;
    while (P < T && ubatch->n_seq_id[P] == N) {
        ++P;
    }
    if (P <= 0 || P >= T) {
        return false;
    }
    // Verify suffix tokens P..T-1 have single seq_id and appear grouped contiguously in 0..N-1
    std::vector<int32_t> cand_start(N, -1);
    std::vector<int32_t> cand_end(N, -1);
    std::vector<int32_t> cand_id_of_tok(T, -1);
    int32_t cur_cid = -1;
    for (int32_t i = P; i < T; ++i) {
        if (ubatch->n_seq_id[i] != 1) {
            return false;
        }
        const llama_seq_id sid = ubatch->seq_id[i][0];
        const int32_t cid = ubatch->seq_idx[sid];
        if (cid < 0 || cid >= N) {
            return false;
        }
        if (cid != cur_cid) {
            if (cand_start[cid] != -1) {
                return false;
            }
            cand_start[cid] = i;
            cur_cid = cid;
        }
        cand_end[cid] = i + 1;
        cand_id_of_tok[i] = cid;
    }
    for (int32_t cid = 0; cid < N; ++cid) {
        if (cand_start[cid] < 0) {
            return false;
        }
    }
    if (out) {
        out->is_packed = true;
        out->P = P;
        out->N = N;
        out->T = T;
        out->cand_start = std::move(cand_start);
        out->cand_end = std::move(cand_end);
        out->cand_id_of_tok = std::move(cand_id_of_tok);
        out->pos.resize(T);
        for (int32_t i = 0; i < T; ++i) {
            out->pos[i] = static_cast<int32_t>(ubatch->pos[i]);
        }
    }
    return true;
}

bool llm_graph_input_attn_no_cache::is_packed_layout(const llama_ubatch * ubatch) {
    return extract_packed_layout(ubatch, nullptr);
}

bool llm_graph_input_attn_no_cache::can_reuse(const llm_graph_params & params) {
    return built_packed == is_packed_layout(&params.ubatch);
}

void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    if (!extract_packed_layout(ubatch, &packed_meta)) {
        packed_meta.is_packed = false;
    }

    if (!self_attn_mask.raw || !self_attn_mask.raw->buffer) {
        // CPU 2-kernel attn_packed path does not allocate/read self_attn_mask
        return;
    }

    const int64_t n_kv     = self_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    const auto fill_mask = [&](auto * data, int64_t ne, int n_swa, llama_swa_type swa_type, bool causal, const int32_t * group) {
        using T = std::remove_reference_t<decltype(*data)>;
        std::fill(data, data + ne, llama_cast<T>(-INFINITY));

        for (int i1 = 0; i1 < n_tokens; ++i1) {
            const int32_t      n1 = ubatch->n_seq_id[i1];
            const llama_pos    p1 = ubatch->pos[i1];
            const int32_t      g1 = group ? group[i1] : 0;

            const uint64_t idst = i1*n_kv;

            for (int i0 = 0; i0 < n_tokens; ++i0) {
                const int32_t   n0    = ubatch->n_seq_id[i0];
                const llama_pos p0    = ubatch->pos[i0];
                const int32_t   g0    = group ? group[i0] : 0;

                // Asymmetric shared-prefix subset check: query i1 attends to key i0 iff seq_set(i1) <= seq_set(i0)
                bool seq_ok = false;
                if (n1 == 1 && n0 == 1) {
                    seq_ok = (ubatch->seq_id[i1][0] == ubatch->seq_id[i0][0]);
                } else if (n1 <= n0) {
                    seq_ok = true;
                    for (int32_t a = 0; a < n1; ++a) {
                        const llama_seq_id target = ubatch->seq_id[i1][a];
                        bool found = false;
                        for (int32_t b = 0; b < n0; ++b) {
                            if (ubatch->seq_id[i0][b] == target) {
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            seq_ok = false;
                            break;
                        }
                    }
                }
                if (!seq_ok) {
                    continue;
                }"
    )
    string(FIND "${_cpp_txt}" "${_cpp_old}" _idx)
    if(_idx EQUAL -1)
        message(FATAL_ERROR "Failed to match set_input in llama-graph.cpp")
    endif()
    string(REPLACE "${_cpp_old}" "${_cpp_new}" _cpp_txt "${_cpp_txt}")
    file(WRITE "${_cpp}" "${_cpp_txt}")
    message(STATUS "DroidFlowBench: Patched llama-graph.cpp for DROIDFLOW_MMBERT_PACKED")
endif()

string(FIND "${_cpp_txt}" "DROIDFLOW_MMBERT_PACKED_V2" _cpp_v2_patched)
if(_cpp_v2_patched EQUAL -1)
    string(FIND "${_cpp_txt}" "${_cpp_v2_old}" _idx_v2a)
    string(FIND "${_cpp_txt}" "${_cpp_v2_reuse_old}" _idx_v2b)
    if(_idx_v2a EQUAL -1 OR _idx_v2b EQUAL -1)
        message(FATAL_ERROR "Failed to apply DROIDFLOW_MMBERT_PACKED_V2 hardening in llama-graph.cpp")
    endif()
    string(REPLACE "${_cpp_v2_old}" "${_cpp_v2_new}" _cpp_txt "${_cpp_txt}")
    string(REPLACE "${_cpp_v2_reuse_old}" "${_cpp_v2_reuse_new}" _cpp_txt "${_cpp_txt}")
    file(WRITE "${_cpp}" "${_cpp_txt}")
    message(STATUS "DroidFlowBench: Applied DROIDFLOW_MMBERT_PACKED_V2 hardening to llama-graph.cpp")
endif()

# ---------------------------------------------------------------------------
# 3. Patch src/models/modern-bert.cpp
# ---------------------------------------------------------------------------
set(_mb "${LLAMA_SRC_DIR}/src/models/modern-bert.cpp")
file(READ "${_mb}" _mb_txt)
string(FIND "${_mb_txt}" "DROIDFLOW_MMBERT_PACKED" _mb_patched)
if(_mb_patched EQUAL -1)
    set(_mb_hdr_old "#include \"models.h\"\n")
    set(_mb_hdr_new
"#include \"models.h\"
// DROIDFLOW_MMBERT_PACKED
#include \"ggml-backend.h\"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

static void droidflow_mmbert_packed_attn_op(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        const struct ggml_tensor * c,
        int ith,
        int nth,
        void * userdata) {
    const auto * lp = static_cast<const llm_graph_input_attn_no_cache::packed_layer_ctx *>(userdata);
    const auto * meta = lp->meta;
    GGML_ASSERT(meta && meta->is_packed);
    GGML_ASSERT(a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && c->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    const int64_t D       = a->ne[0];
    const int64_t n_head  = a->ne[1];
    const int64_t T       = a->ne[2];
    const int64_t n_kv    = b->ne[1];
    const int64_t gqa_div = std::max<int64_t>(1, n_head / n_kv);
    GGML_ASSERT(T == meta->T);

    const int32_t P = meta->P;
    const float scale = lp->scale;
    const bool is_swa = lp->is_swa;
    const int32_t half_n_swa = lp->half_n_swa;

    const int64_t total_work = n_head * T;
    const int64_t work_per_thread = (total_work + nth - 1) / nth;
    const int64_t w0 = std::min<int64_t>(total_work, ith * work_per_thread);
    const int64_t w1 = std::min<int64_t>(total_work, (ith + 1) * work_per_thread);

    float stack_acc1[256];
    float stack_acc2[256];
    std::vector<float> heap_acc1, heap_acc2;
    float * acc1 = stack_acc1;
    float * acc2 = stack_acc2;
    if (D > 256) {
        heap_acc1.resize(static_cast<size_t>(D));
        heap_acc2.resize(static_cast<size_t>(D));
        acc1 = heap_acc1.data();
        acc2 = heap_acc2.data();
    }

    auto run_range = [&](const float * q, int32_t pos_q, int64_t h_kv,
                         int32_t k0, int32_t k1,
                         float & m_out, float & l_out, float * acc) {
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        std::fill(acc, acc + D, 0.0f);
        for (int32_t k_idx = k0; k_idx < k1; ++k_idx) {
            if (is_swa) {
                const int32_t diff = pos_q - meta->pos[k_idx];
                if (diff < -half_n_swa || diff > half_n_swa) {
                    continue;
                }
            }
            const float * k = reinterpret_cast<const float *>(reinterpret_cast<const char *>(b->data) + k_idx * b->nb[2] + h_kv * b->nb[1]);
            const float * v = reinterpret_cast<const float *>(reinterpret_cast<const char *>(c->data) + k_idx * c->nb[2] + h_kv * c->nb[1]);
            float dot = 0.0f;
            for (int64_t d = 0; d < D; ++d) {
                dot += q[d] * k[d];
            }
            const float score = dot * scale;
            if (score > m) {
                const float alpha = (l > 0.0f) ? expf(m - score) : 0.0f;
                for (int64_t d = 0; d < D; ++d) {
                    acc[d] = acc[d] * alpha + v[d];
                }
                l = l * alpha + 1.0f;
                m = score;
            } else {
                const float w = expf(score - m);
                for (int64_t d = 0; d < D; ++d) {
                    acc[d] += w * v[d];
                }
                l += w;
            }
        }
        m_out = m;
        l_out = l;
    };

    for (int64_t w = w0; w < w1; ++w) {
        const int64_t h     = w / T;
        const int32_t q_idx = static_cast<int32_t>(w % T);
        const int64_t h_kv  = h / gqa_div;
        const float * q = reinterpret_cast<const float *>(reinterpret_cast<const char *>(a->data) + q_idx * a->nb[2] + h * a->nb[1]);
        float * out     = reinterpret_cast<float *>(reinterpret_cast<char *>(dst->data) + q_idx * dst->nb[2] + h * dst->nb[1]);
        const int32_t pos_q = meta->pos[q_idx];

        float m1 = 0.0f, l1 = 0.0f;
        // Kernel 1: Prefix-only (q < P) or Candidate->Prefix cross-attention (q >= P)
        run_range(q, pos_q, h_kv, 0, P, m1, l1, acc1);

        if (q_idx < P) {
            const float inv_l = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            for (int64_t d = 0; d < D; ++d) {
                out[d] = acc1[d] * inv_l;
            }
        } else {
            // Kernel 2: Candidate self-attention + Online-LSE merge with Kernel 1
            const int32_t cid = meta->cand_id_of_tok[q_idx];
            float m2 = 0.0f, l2 = 0.0f;
            run_range(q, pos_q, h_kv, meta->cand_start[cid], meta->cand_end[cid], m2, l2, acc2);
            const float m = std::max(m1, m2);
            const float e1 = (l1 > 0.0f) ? expf(m1 - m) : 0.0f;
            const float e2 = (l2 > 0.0f) ? expf(m2 - m) : 0.0f;
            const float l  = l1 * e1 + l2 * e2;
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (int64_t d = 0; d < D; ++d) {
                out[d] = (acc1[d] * e1 + acc2[d] * e2) * inv_l;
            }
        }
    }
}
"
    )
    string(FIND "${_mb_txt}" "${_mb_hdr_old}" _idx1)
    if(_idx1 EQUAL -1)
        message(FATAL_ERROR "Failed to match header in modern-bert.cpp")
    endif()
    string(REPLACE "${_mb_hdr_old}" "${_mb_hdr_new}" _mb_txt "${_mb_txt}")

    set(_mb_attn_old
"        cur = build_attn(inp_attn,
                    model.layers[il].wo, nullptr, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);"
    )
    set(_mb_attn_new
"        const bool use_packed_cpu =
            (model.layers[il].wqkv->buffer && ggml_backend_buffer_is_host(model.layers[il].wqkv->buffer)) &&
            (model.layers[il].wo->buffer   && ggml_backend_buffer_is_host(model.layers[il].wo->buffer)) &&
            (il < n_layer_enc) && (n_layer_dec == 0) &&
            llm_graph_input_attn_no_cache::is_packed_layout(&ubatch);
        if (use_packed_cpu) {
            inp_attn->built_packed = true;
            const int32_t half_swa = (hparams.is_swa(il) && hparams.swa_type == LLAMA_SWA_TYPE_SYMMETRIC)
                ? static_cast<int32_t>(hparams.n_swa / 2)
                : 0;
            inp_attn->packed_layers.push_back({
                &inp_attn->packed_meta,
                1.0f / sqrtf(float(n_embd_head)),
                half_swa,
                hparams.is_swa(il)
            });
            cur = ggml_map_custom3(
                ctx0, Qcur, Kcur, Vcur,
                droidflow_mmbert_packed_attn_op,
                GGML_N_TASKS_MAX,
                &inp_attn->packed_layers.back()
            );
            cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, ubatch.n_tokens);
            cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
            ggml_build_forward_expand(gf, Qcur);
            ggml_build_forward_expand(gf, Kcur);
            ggml_build_forward_expand(gf, Vcur);
            ggml_build_forward_expand(gf, cur);
        } else {
            cur = build_attn(inp_attn,
                        model.layers[il].wo, nullptr, model.layers[il].wo_s,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
        }"
    )
    string(FIND "${_mb_txt}" "${_mb_attn_old}" _idx2)
    if(_idx2 EQUAL -1)
        message(FATAL_ERROR "Failed to match build_attn in modern-bert.cpp")
    endif()
    string(REPLACE "${_mb_attn_old}" "${_mb_attn_new}" _mb_txt "${_mb_txt}")
    file(WRITE "${_mb}" "${_mb_txt}")
    message(STATUS "DroidFlowBench: Patched modern-bert.cpp for DROIDFLOW_MMBERT_PACKED")
endif()
