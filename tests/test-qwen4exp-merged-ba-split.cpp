// Test: qwen4exp merged ssm_beta_alpha split in build_layer_attn_linear.
//
// The merged tensor holds the beta rows first, then the alpha rows. The
// split must produce:
//   - the same beta and alpha values as the separate-tensor path
//   - sigmoid applied to beta (the op input is sigmoid(beta), not beta)
//   - a contiguous beta, because ggml_gated_delta_net asserts
//     ggml_is_contiguous(beta) and a raw row-split view never is
//
// Graph expressions below are kept in sync with the merged and separate
// branches of llama_model_qwen4exp::graph::build_layer_attn_linear.

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <vector>

static int n_fails = 0;

static void check(bool cond, const char * msg) {
    if (!cond) {
        printf("FAIL: %s\n", msg);
        n_fails++;
    }
}

int main() {
    const int64_t H  = 4;  // num_v_heads
    const int64_t Ts = 3;  // n_seq_tokens
    const int64_t Ns = 2;  // n_seqs
    const int64_t nt = Ts * Ns;
    const int64_t S_v = 4;

    ggml_init_params iparams = {
        /*.mem_size=*/ 16 * 1024 * 1024,
        /*.mem_buffer=*/ nullptr,
        /*.no_alloc=*/ true,
    };
    ggml_context * ctx = ggml_init(iparams);

    // merged mm output ba [2H, nt] with recognizable values ba(r, c) = r + 0.01*c
    ggml_tensor * ba = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * H, nt);
    // separate mm outputs with the same values: tb = beta rows, ta = alpha rows
    ggml_tensor * tb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, nt);
    ggml_tensor * ta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, nt);
    std::vector<float> ba_data(ggml_nelements(ba));
    std::vector<float> tb_data(ggml_nelements(tb));
    std::vector<float> ta_data(ggml_nelements(ta));
    for (int64_t r = 0; r < 2 * H; r++) {
        for (int64_t c = 0; c < nt; c++) {
            ba_data[c * 2 * H + r] = r + 0.01f * c;
            if (r < H) {
                tb_data[c * H + r] = ba_data[c * 2 * H + r];
            } else {
                ta_data[c * H + (r - H)] = ba_data[c * 2 * H + r];
            }
        }
    }

    // merged path: one matmul output split with views, sigmoid after the split
    ggml_tensor * beta_m = ggml_view_4d(ctx, ba, 1, H, Ts, Ns,
            ggml_element_size(ba), ba->nb[1], ba->nb[1] * Ts, 0);
    ggml_tensor * alpha_m = ggml_view_3d(ctx, ba, H, Ts, Ns,
            ba->nb[1], ba->nb[1] * Ts, ggml_row_size(GGML_TYPE_F32, H));
    ggml_tensor * beta_m_s = ggml_sigmoid(ctx, beta_m);
    ggml_tensor * alpha_m_c = ggml_cont(ctx, alpha_m);

    // separate path: reshape each matmul output, sigmoid after the split
    ggml_tensor * beta_i = ggml_reshape_4d(ctx, tb, 1, H, Ts, Ns);
    ggml_tensor * beta_i_s = ggml_sigmoid(ctx, beta_i);
    ggml_tensor * alpha_i = ggml_reshape_3d(ctx, ta, H, Ts, Ns);
    ggml_tensor * alpha_i_c = ggml_cont(ctx, alpha_i);

    // the op input the model feeds downstream must be contiguous
    check(ggml_is_contiguous(beta_m_s), "sigmoid(beta) must be contiguous for ggml_gated_delta_net");

    // end-to-end: the merged beta must pass ggml_gated_delta_net's asserts
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, Ts, Ns);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, Ts, Ns);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, Ts, Ns);
    ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, Ts, Ns);
    ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, S_v, H, Ns);
    ggml_tensor * gdn = ggml_gated_delta_net(ctx, q, k, v, g, beta_m_s, state, /*K=*/ 1, /*emit_mode=*/ 0);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, beta_m_s);
    ggml_build_forward_expand(gf, beta_i_s);
    ggml_build_forward_expand(gf, alpha_m_c);
    ggml_build_forward_expand(gf, alpha_i_c);
    ggml_build_forward_expand(gf, gdn);

    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(
            ctx, ggml_backend_get_default_buffer_type(backend));
    ggml_backend_tensor_set(ba, ba_data.data(), 0, ba_data.size() * sizeof(float));
    ggml_backend_tensor_set(tb, tb_data.data(), 0, tb_data.size() * sizeof(float));
    ggml_backend_tensor_set(ta, ta_data.data(), 0, ta_data.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        printf("FAIL: graph compute failed\n");
        n_fails++;
    }

    std::vector<float> beta_m_s_out(ggml_nelements(beta_m_s));
    std::vector<float> beta_i_s_out(ggml_nelements(beta_i_s));
    std::vector<float> alpha_m_out(ggml_nelements(alpha_m_c));
    std::vector<float> alpha_i_out(ggml_nelements(alpha_i_c));
    ggml_backend_tensor_get(beta_m_s, beta_m_s_out.data(), 0, beta_m_s_out.size() * sizeof(float));
    ggml_backend_tensor_get(beta_i_s, beta_i_s_out.data(), 0, beta_i_s_out.size() * sizeof(float));
    ggml_backend_tensor_get(alpha_m_c, alpha_m_out.data(), 0, alpha_m_out.size() * sizeof(float));
    ggml_backend_tensor_get(alpha_i_c, alpha_i_out.data(), 0, alpha_i_out.size() * sizeof(float));

    // merged and separate paths must agree, and match the host-side mapping:
    // element (h, t, s) reads ba row h (beta) or H + h (alpha), column t + s * Ts
    bool paths_agree = true;
    bool host_match = true;
    for (int64_t s = 0; s < Ns; s++) {
        for (int64_t t = 0; t < Ts; t++) {
            for (int64_t h = 0; h < H; h++) {
                const int64_t i = ((s * Ts + t) * H + h); // contiguous [1, H, Ts, Ns]
                const float expect_beta = 1.0f / (1.0f + std::exp(-(ba_data[(t + s * Ts) * 2 * H + h])));
                const float expect_alpha = ba_data[(t + s * Ts) * 2 * H + H + h];
                if (beta_m_s_out[i] != beta_i_s_out[i] || alpha_m_out[i] != alpha_i_out[i]) {
                    paths_agree = false;
                }
                if (std::fabs(beta_m_s_out[i] - expect_beta) > 1e-6f ||
                    std::fabs(alpha_m_out[i] - expect_alpha) > 1e-6f) {
                    host_match = false;
                }
            }
        }
    }
    check(paths_agree, "merged and separate beta/alpha paths must produce identical values");
    check(host_match, "merged split values must match the host-side row/column mapping");

    ggml_backend_free(backend);
    ggml_free(ctx);

    if (n_fails == 0) {
        printf("test-qwen4exp-merged-ba-split: OK\n");
    }
    return n_fails == 0 ? 0 : 1;
}