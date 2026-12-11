// MonoKernelShaders.metal
// Standalone Native Apple Metal Persistent Megakernel (MonoKernel-2L-Turbo-V17)
// Zero Python, zero MLX — compiles directly with Apple's native MTLDevice / xcrun metal.

#include <metal_stdlib>
using namespace metal;

struct MonoKernelParams {
    uint n_tg;            // Total cooperative threadgroups = 4 (Attn) + d_ff/128 (FlashFFN)
    uint n_blocks;        // vocab_size / 32
    uint s_max;           // max_seq_len (KV cache stride)
    uint n_prompt;        // Prompt token count (>= 1)
    uint max_toks;        // Maximum decode steps
    uint max_chars;       // Maximum decoded character budget
    uint eot_id;          // End-of-text token ID
    float rope_log2_step; // -log2(rope_theta) / 32.0f (-0.41524101186f for theta=10000)
};

inline void mk_grid_barrier(
    uint tid,
    uint n_tgs,
    device atomic_uint* bar_cnt,
    device atomic_uint* bar_gen
) {
#if __METAL_VERSION__ >= 320
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        uint cg = atomic_load_explicit(bar_gen, memory_order_relaxed);
        uint ar = atomic_fetch_add_explicit(bar_cnt, 1u, memory_order_relaxed) + 1u;
        if (ar == n_tgs) {
            atomic_store_explicit(bar_cnt, 0u, memory_order_relaxed);
            atomic_store_explicit(bar_gen, cg + 1u, memory_order_relaxed);
        } else {
            uint sp = 0u;
            while (atomic_load_explicit(bar_gen, memory_order_relaxed) == cg) {
                if (++sp > 4000000u) break;
            }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint cg = atomic_load_explicit(bar_gen, memory_order_relaxed);
        uint ar = atomic_fetch_add_explicit(bar_cnt, 1u, memory_order_relaxed) + 1u;
        if (ar == n_tgs) {
            atomic_store_explicit(bar_cnt, 0u, memory_order_relaxed);
            atomic_store_explicit(bar_gen, cg + 1u, memory_order_relaxed);
        } else {
            uint sp = 0u;
            while (atomic_load_explicit(bar_gen, memory_order_relaxed) == cg) {
                if (++sp > 4000000u) break;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
#endif
}

kernel void monokernel_2l_turbo_v17_generate(
    constant MonoKernelParams& params [[buffer(0)]],
    device const int* prompt_ids      [[buffer(1)]],
    device const uint* tok_lens       [[buffer(2)]],
    device uint* state_buf            [[buffer(3)]],
    device const uint* emb_w          [[buffer(4)]],
    device const half* emb_s          [[buffer(5)]],
    device const half* emb_b          [[buffer(6)]],
    device const half* conv_w         [[buffer(7)]],
    device const half* rn_w           [[buffer(8)]],
    device const uint* w_qkv          [[buffer(9)]],
    device const half* s_qkv          [[buffer(10)]],
    device const uint* w_gu           [[buffer(11)]],
    device const half* s_gu           [[buffer(12)]],
    device half* k_cache              [[buffer(13)]],
    device half* v_cache              [[buffer(14)]],
    device const half* ao_subln_w     [[buffer(15)]],
    device const half* ff_subln_w     [[buffer(16)]],
    device const uint* w_o_c          [[buffer(17)]],
    device const half* s_o            [[buffer(18)]],
    device const uint* w_d_c          [[buffer(19)]],
    device const half* s_d            [[buffer(20)]],
    device const half* nf_w           [[buffer(21)]],
    device int* out_buf               [[buffer(22)]],
    uint3 tptg [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup half tg_emb[128];
    threadgroup half tg_x[128];
    threadgroup half tg_h[128];
    threadgroup float tg_inv_rms;
    threadgroup float tg_hsum[2];
    threadgroup float sg_sq[8];
    threadgroup float sg_mv[8];
    threadgroup uint sg_mi[8];
    threadgroup half tg_ws[256];      // Attn: Q(64)+K(64)+V(64); FFN: Gate(128)+Up(128) -> SubLN(128); L1-Prefill: K(128)+V(128)
    threadgroup half tg_ao[64];
    threadgroup float tg_dp[256];     // 2-way Split-K O_proj / Down_proj partial sums (2 x 128 floats)
    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    threadgroup float sg_o0[8 * 32];
    threadgroup float sg_o1[8 * 32];
    threadgroup half4 lut2[256];
    threadgroup half tg_cbuf[8 * 128];
    threadgroup half tg_cw[8 * 128];
    threadgroup half tg_rn0[128];
    threadgroup half tg_rn1[128];
    threadgroup half tg_nfw[128];

    const uint lane = tptg.x;
    const uint sg_id = tptg.y;
    const uint tid = sg_id * 32u + lane;
    const uint tg_id = tgid.x;

    const uint n_tgs = params.n_tg;
    const uint n_ff_tg = n_tgs - 4u;
    const uint DFF = n_ff_tg * 128u;
    const uint NB_FF = n_ff_tg * 4u;
    const uint S_max = params.s_max;
    const uint n_blocks = params.n_blocks;
    const float rope_step = params.rope_log2_step;
    const float inv_freq_lane = metal::exp2(float(lane) * rope_step);

    device atomic_uint* bar_cnt = (device atomic_uint*)state_buf;
    device atomic_uint* bar_gen = (device atomic_uint*)(state_buf + 1u);
    device uint* cur_tok_ptr    = (device uint*)(state_buf + 2u);
    device uint* n_gen_ptr      = (device uint*)(state_buf + 3u);
    device uint* char_cnt_ptr   = (device uint*)(state_buf + 4u);
    device uint* stop_ptr       = (device uint*)(state_buf + 5u);
    device float* s1_v          = (device float*)(state_buf + 64u);
    device uint* s1_i           = (device uint*)(state_buf + 128u);
    device half* partials       = (device half*)(state_buf + 256u); // 4 slots x n_tgs x 128 halves

    const uint n_prompt  = params.n_prompt;
    const uint max_toks  = params.max_toks;
    const uint max_chars = params.max_chars;
    const uint eot_id    = params.eot_id;
    const threadgroup half4* h4 = (const threadgroup half4*)tg_h;

    // Persistent once-per-generation SRAM init
    lut2[tid] = half4(
        float(tid & 3u) - 1.0f,
        float((tid >> 2) & 3u) - 1.0f,
        float((tid >> 4) & 3u) - 1.0f,
        float((tid >> 6) & 3u) - 1.0f
    );
    for (uint i = tid; i < 1024u; i += 256u) {
        tg_cw[i] = conv_w[i];
        tg_cbuf[i] = half(0.0h);
    }
    if (tid < 128u) {
        tg_rn0[tid] = rn_w[tid];
        tg_rn1[tid] = rn_w[128u + tid];
        tg_nfw[tid] = nf_w[tid];
    }
    if (tg_id == 0u && tid == 0u) {
        cur_tok_ptr[0]  = uint(prompt_ids[n_prompt - 1u]);
        n_gen_ptr[0]    = 0u;
        char_cnt_ptr[0] = 0u;
        stop_ptr[0]     = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ============== STEP 0: 1-BARRIER-PER-TOKEN 2-LAYER PREFILL ==============
    for (uint pos = 0u; pos + 1u < n_prompt; pos++) {
        uint tok_id = uint(prompt_ids[pos]);
        device half* p_pre = partials + (2u + (pos & 1u)) * (n_tgs * 128u);

        if (tid < 16u) {
            uint blk = tok_id >> 5;
            uint sub = tok_id & 31u;
            uint p = emb_w[blk * (16u * 32u) + tid * 32u + sub];
            uint gi = tid >> 3;
            uint sb = blk * (2u * 32u) + gi * 32u + sub;
            float sc = float(emb_s[sb]);
            float bi = float(emb_b[sb]);
            uint b = tid * 8u;
            tg_emb[b + 0u] = half(float(p & 15u) * sc + bi);
            tg_emb[b + 1u] = half(float((p >> 4) & 15u) * sc + bi);
            tg_emb[b + 2u] = half(float((p >> 8) & 15u) * sc + bi);
            tg_emb[b + 3u] = half(float((p >> 12) & 15u) * sc + bi);
            tg_emb[b + 4u] = half(float((p >> 16) & 15u) * sc + bi);
            tg_emb[b + 5u] = half(float((p >> 20) & 15u) * sc + bi);
            tg_emb[b + 6u] = half(float((p >> 24) & 15u) * sc + bi);
            tg_emb[b + 7u] = half(float((p >> 28) & 15u) * sc + bi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            float x0 = float(tg_emb[tid]);
            float xc = x0 + x0 * float(tg_cw[tid]);
            for (uint j = 1u; j < 8u; j++) {
                if (pos >= j) {
                    xc += float(tg_cbuf[((pos - j) & 7u) * 128u + tid]) * float(tg_cw[j * 128u + tid]);
                }
            }
            tg_x[tid] = half(xc);
            tg_cbuf[(pos & 7u) * 128u + tid] = half(x0);
            float sq = simd_sum(xc * xc);
            if (lane == 0u) sg_sq[sg_id] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            tg_inv_rms = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + 1e-5f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            tg_h[tid] = half(float(tg_x[tid]) * tg_inv_rms * float(tg_rn0[tid]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tg_id < 4u) {
            uint h = tg_id;
            uint kv_h = h >> 1;
            if (sg_id < 6u) {
                uint i = sg_id;
                uint blk = (i < 2u) ? (h * 2u + i) : ((i < 4u) ? (8u + kv_h * 2u + (i - 2u)) : (12u + kv_h * 2u + (i - 4u)));
                uint row = blk * 32u + lane;
                const device uint* wp = w_qkv + blk * (8u * 32u) + lane;
                float acc = 0.0f;
                for (uint k = 0u; k < 8u; k++) {
                    uchar4 b = as_type<uchar4>(wp[k * 32u]);
                    uint xb = k * 4u;
                    acc += float(
                        dot(h4[xb], lut2[b.x])
                        + dot(h4[xb + 1u], lut2[b.y])
                        + dot(h4[xb + 2u], lut2[b.z])
                        + dot(h4[xb + 3u], lut2[b.w])
                    );
                }
                tg_ws[i * 32u + lane] = half(acc * float(s_qkv[row]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float c;
            float s = metal::sincos(float(pos) * inv_freq_lane, c);
            float q0 = float(tg_ws[lane]), q1 = float(tg_ws[lane + 32u]);
            float rq0 = q0 * c - q1 * s, rq1 = q0 * s + q1 * c;
            float k0 = float(tg_ws[64u + lane]), k1 = float(tg_ws[64u + lane + 32u]);
            float rk0 = k0 * c - k1 * s, rk1 = k0 * s + k1 * c;
            float v0 = float(tg_ws[128u + lane]), v1 = float(tg_ws[128u + lane + 32u]);
            if (sg_id == 0u && (h & 1u) == 0u) {
                uint off = (kv_h * S_max + pos) * 64u;
                k_cache[off + lane] = half(rk0);
                k_cache[off + lane + 32u] = half(rk1);
                v_cache[off + lane] = half(v0);
                v_cache[off + lane + 32u] = half(v1);
            }
            const device half* kc_h = k_cache + kv_h * S_max * 64u;
            const device half* vc_h = v_cache + kv_h * S_max * 64u;
            const float SL2 = 0.125f * 1.44269504089f;
            float m_max = -1e30f, l_sum = 0.0f, o0 = 0.0f, o1 = 0.0f;
            for (uint t = sg_id; t < pos; t += 8u) {
                uint off = t * 64u;
                float sc = simd_sum(rq0 * float(kc_h[off + lane]) + rq1 * float(kc_h[off + lane + 32u])) * SL2;
                float nm = metal::max(m_max, sc);
                float a = metal::exp2(m_max - nm), b = metal::exp2(sc - nm);
                l_sum = l_sum * a + b;
                o0 = o0 * a + b * float(vc_h[off + lane]);
                o1 = o1 * a + b * float(vc_h[off + lane + 32u]);
                m_max = nm;
            }
            if (sg_id == 0u) {
                float sc = simd_sum(rq0 * rk0 + rq1 * rk1) * SL2;
                float nm = metal::max(m_max, sc);
                float a = metal::exp2(m_max - nm), b = metal::exp2(sc - nm);
                l_sum = l_sum * a + b;
                o0 = o0 * a + b * v0;
                o1 = o1 * a + b * v1;
                m_max = nm;
            }
            if (lane == 0u) {
                sg_m[sg_id] = m_max;
                sg_l[sg_id] = l_sum;
            }
            sg_o0[sg_id * 32u + lane] = o0;
            sg_o1[sg_id * 32u + lane] = o1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0u) {
                float gm = sg_m[0];
                for (uint si = 1u; si < 8u; si++) gm = metal::max(gm, sg_m[si]);
                float ltot = 0.0f, vo0 = 0.0f, vo1 = 0.0f;
                for (uint si = 0u; si < 8u; si++) {
                    float w = metal::exp2(sg_m[si] - gm);
                    ltot += sg_l[si] * w;
                    vo0 += sg_o0[si * 32u + lane] * w;
                    vo1 += sg_o1[si * 32u + lane] * w;
                }
                float inv_l = 1.0f / ltot;
                vo0 *= inv_l;
                vo1 *= inv_l;
                float irh = metal::rsqrt(simd_sum(vo0 * vo0 + vo1 * vo1) * (1.0f / 64.0f) + 1e-5f);
                tg_ao[lane] = half(vo0 * irh * float(ao_subln_w[h * 64u + lane]));
                tg_ao[lane + 32u] = half(vo1 * irh * float(ao_subln_w[h * 64u + lane + 32u]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint gk = tid >> 7;
            uint col = tid & 127u;
            const threadgroup half4* a4 = (const threadgroup half4*)tg_ao;
            const device uint* wo = w_o_c + h * (4u * 128u) + col;
            float acc = 0.0f;
            uint ko0 = gk * 2u;
            for (uint k = ko0; k < ko0 + 2u; k++) {
                uchar4 b = as_type<uchar4>(wo[k * 128u]);
                uint bo = k * 4u;
                acc += float(
                    dot(a4[bo], lut2[b.x])
                    + dot(a4[bo + 1u], lut2[b.y])
                    + dot(a4[bo + 2u], lut2[b.z])
                    + dot(a4[bo + 3u], lut2[b.w])
                );
            }
            tg_dp[tid] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                float ov = (tg_dp[tid] + tg_dp[128u + tid]) * float(s_o[tid]);
                if (h == 0u) ov += float(tg_x[tid]);
                p_pre[tg_id * 128u + tid] = half(ov);
            }
        } else {
            uint tile = tg_id - 4u;
            uint is_up = sg_id >> 2;
            uint local_sg = sg_id & 3u;
            uint fblk = tile * 4u + local_sg;
            uint row = fblk * 32u + lane;
            const device uint* wp = w_gu + fblk * (16u * 32u) + is_up * (8u * 32u) + lane;
            float acc = 0.0f;
            for (uint k = 0u; k < 8u; k++) {
                uchar4 b = as_type<uchar4>(wp[k * 32u]);
                uint xb = k * 4u;
                acc += float(
                    dot(h4[xb], lut2[b.x])
                    + dot(h4[xb + 1u], lut2[b.y])
                    + dot(h4[xb + 2u], lut2[b.z])
                    + dot(h4[xb + 3u], lut2[b.w])
                );
            }
            tg_ws[tid] = half(acc * float(s_gu[is_up * DFF + row]));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 128u) {
                float g = float(tg_ws[tid]), u = float(tg_ws[128u + tid]);
                float fv = (g / (1.0f + metal::exp2(-g * 1.44269504f))) * u;
                tg_dp[tid] = fv;
                float sqf = simd_sum(fv * fv);
                if (lane == 0u) sg_sq[sg_id] = sqf;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                tg_inv_rms = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + 1e-5f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                tg_ws[tid] = half(tg_dp[tid] * tg_inv_rms * float(ff_subln_w[tile * 128u + tid]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint gk = tid >> 7;
            uint col = tid & 127u;
            const threadgroup half4* f4 = (const threadgroup half4*)tg_ws;
            const device uint* wd = w_d_c + tile * (8u * 128u) + col;
            float dacc = 0.0f;
            uint kd0 = gk * 4u;
            for (uint k = kd0; k < kd0 + 4u; k++) {
                uchar4 b = as_type<uchar4>(wd[k * 128u]);
                uint bf = k * 4u;
                dacc += float(
                    dot(f4[bf], lut2[b.x])
                    + dot(f4[bf + 1u], lut2[b.y])
                    + dot(f4[bf + 2u], lut2[b.z])
                    + dot(f4[bf + 3u], lut2[b.w])
                );
            }
            tg_dp[tid] = dacc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                p_pre[tg_id * 128u + tid] = half((tg_dp[tid] + tg_dp[128u + tid]) * float(s_d[tid]));
            }
        }

        // Single Prefill Barrier per token!
        mk_grid_barrier(tid, n_tgs, bar_cnt, bar_gen);

        // TG 0 writes L1 K/V in 1 wave (all 8 sgs!) while TGs 1..N_TG-1 advance!
        if (tg_id == 0u) {
            if (tid < 128u) {
                float x1 = 0.0f;
                for (uint g = 0u; g < n_tgs; g++) x1 += float(p_pre[g * 128u + tid]);
                tg_x[tid] = half(x1);
                float sq1 = simd_sum(x1 * x1);
                if (lane == 0u) sg_sq[sg_id] = sq1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                tg_inv_rms = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + 1e-5f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                tg_h[tid] = half(float(tg_x[tid]) * tg_inv_rms * float(tg_rn1[tid]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const device uint* w_qkv1 = w_qkv + (16u * 8u * 32u);
            const device half* s_qkv1 = s_qkv + 512u;
            uint blk = 8u + sg_id;
            const device uint* wp = w_qkv1 + blk * (8u * 32u) + lane;
            float acc = 0.0f;
            for (uint k = 0u; k < 8u; k++) {
                uchar4 b = as_type<uchar4>(wp[k * 32u]);
                uint xb = k * 4u;
                acc += float(
                    dot(h4[xb], lut2[b.x])
                    + dot(h4[xb + 1u], lut2[b.y])
                    + dot(h4[xb + 2u], lut2[b.z])
                    + dot(h4[xb + 3u], lut2[b.w])
                );
            }
            tg_ws[tid] = half(acc * float(s_qkv1[256u + tid]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                uint kv_h = tid >> 5;
                uint l = tid & 31u;
                float inv_f = metal::exp2(float(l) * rope_step);
                float c;
                float s = metal::sincos(float(pos) * inv_f, c);
                uint base = kv_h * 64u;
                float k0 = float(tg_ws[base + l]), k1 = float(tg_ws[base + l + 32u]);
                uint off = ((2u + kv_h) * S_max + pos) * 64u;
                k_cache[off + l] = half(k0 * c - k1 * s);
                k_cache[off + l + 32u] = half(k0 * s + k1 * c);
                v_cache[off + l] = tg_ws[128u + base + l];
                v_cache[off + l + 32u] = tg_ws[128u + base + l + 32u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (n_prompt <= 1u) {
        mk_grid_barrier(tid, n_tgs, bar_cnt, bar_gen);
    }

    // ============== PERSISTENT 2-LAYER AUTOREGRESSIVE DECODE LOOP ==============
    for (uint step = 0u; step < max_toks; step++) {
        if (stop_ptr[0] != 0u) break;
        uint pos = (n_prompt - 1u) + step;
        if (pos >= S_max) break;
        uint tok_id = cur_tok_ptr[0];

        if (tid < 16u) {
            uint blk = tok_id >> 5;
            uint sub = tok_id & 31u;
            uint p = emb_w[blk * (16u * 32u) + tid * 32u + sub];
            uint gi = tid >> 3;
            uint sb = blk * (2u * 32u) + gi * 32u + sub;
            float sc = float(emb_s[sb]);
            float bi = float(emb_b[sb]);
            uint b = tid * 8u;
            tg_emb[b + 0u] = half(float(p & 15u) * sc + bi);
            tg_emb[b + 1u] = half(float((p >> 4) & 15u) * sc + bi);
            tg_emb[b + 2u] = half(float((p >> 8) & 15u) * sc + bi);
            tg_emb[b + 3u] = half(float((p >> 12) & 15u) * sc + bi);
            tg_emb[b + 4u] = half(float((p >> 16) & 15u) * sc + bi);
            tg_emb[b + 5u] = half(float((p >> 20) & 15u) * sc + bi);
            tg_emb[b + 6u] = half(float((p >> 24) & 15u) * sc + bi);
            tg_emb[b + 7u] = half(float((p >> 28) & 15u) * sc + bi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            float x_cur = float(tg_emb[tid]);
            float xc = x_cur + x_cur * float(tg_cw[tid]);
            for (uint j = 1u; j < 8u; j++) {
                if (pos >= j) {
                    xc += float(tg_cbuf[((pos - j) & 7u) * 128u + tid]) * float(tg_cw[j * 128u + tid]);
                }
            }
            tg_x[tid] = half(xc);
            tg_cbuf[(pos & 7u) * 128u + tid] = half(x_cur);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint layer = 0u; layer < 2u; layer++) {
            device half* partials_l = partials + layer * (n_tgs * 128u);
            if (tid < 128u) {
                float xl = float(tg_x[tid]);
                float sq = simd_sum(xl * xl);
                if (lane == 0u) sg_sq[sg_id] = sq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                tg_inv_rms = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + 1e-5f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                tg_h[tid] = half(float(tg_x[tid]) * tg_inv_rms * float((layer == 0u) ? tg_rn0[tid] : tg_rn1[tid]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tg_id < 4u) {
                uint h = tg_id;
                uint kv_h = h >> 1;
                const device uint* w_qkv_l = w_qkv + layer * (16u * 8u * 32u);
                const device half* s_qkv_l = s_qkv + layer * 512u;
                if (sg_id < 6u) {
                    uint i = sg_id;
                    uint blk = (i < 2u) ? (h * 2u + i) : ((i < 4u) ? (8u + kv_h * 2u + (i - 2u)) : (12u + kv_h * 2u + (i - 4u)));
                    uint row = blk * 32u + lane;
                    const device uint* wp = w_qkv_l + blk * (8u * 32u) + lane;
                    float acc = 0.0f;
                    for (uint k = 0u; k < 8u; k++) {
                        uchar4 b = as_type<uchar4>(wp[k * 32u]);
                        uint xb = k * 4u;
                        acc += float(
                            dot(h4[xb], lut2[b.x])
                            + dot(h4[xb + 1u], lut2[b.y])
                            + dot(h4[xb + 2u], lut2[b.z])
                            + dot(h4[xb + 3u], lut2[b.w])
                        );
                    }
                    tg_ws[i * 32u + lane] = half(acc * float(s_qkv_l[row]));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float c;
                float s = metal::sincos(float(pos) * inv_freq_lane, c);
                float q0 = float(tg_ws[lane]), q1 = float(tg_ws[lane + 32u]);
                float rq0 = q0 * c - q1 * s, rq1 = q0 * s + q1 * c;
                float k0 = float(tg_ws[64u + lane]), k1 = float(tg_ws[64u + lane + 32u]);
                float rk0 = k0 * c - k1 * s, rk1 = k0 * s + k1 * c;
                float v0 = float(tg_ws[128u + lane]), v1 = float(tg_ws[128u + lane + 32u]);
                uint kv_slot = layer * 2u + kv_h;
                if (sg_id == 0u && (h & 1u) == 0u) {
                    uint off = (kv_slot * S_max + pos) * 64u;
                    k_cache[off + lane] = half(rk0);
                    k_cache[off + lane + 32u] = half(rk1);
                    v_cache[off + lane] = half(v0);
                    v_cache[off + lane + 32u] = half(v1);
                }
                const device half* kc_h = k_cache + kv_slot * S_max * 64u;
                const device half* vc_h = v_cache + kv_slot * S_max * 64u;
                const float SL2 = 0.125f * 1.44269504089f;
                float m_max = -1e30f, l_sum = 0.0f, o0 = 0.0f, o1 = 0.0f;
                for (uint t = sg_id; t < pos; t += 8u) {
                    uint off = t * 64u;
                    float sc = simd_sum(rq0 * float(kc_h[off + lane]) + rq1 * float(kc_h[off + lane + 32u])) * SL2;
                    float nm = metal::max(m_max, sc);
                    float a = metal::exp2(m_max - nm), b = metal::exp2(sc - nm);
                    l_sum = l_sum * a + b;
                    o0 = o0 * a + b * float(vc_h[off + lane]);
                    o1 = o1 * a + b * float(vc_h[off + lane + 32u]);
                    m_max = nm;
                }
                if (sg_id == 0u) {
                    float sc = simd_sum(rq0 * rk0 + rq1 * rk1) * SL2;
                    float nm = metal::max(m_max, sc);
                    float a = metal::exp2(m_max - nm), b = metal::exp2(sc - nm);
                    l_sum = l_sum * a + b;
                    o0 = o0 * a + b * v0;
                    o1 = o1 * a + b * v1;
                    m_max = nm;
                }
                if (lane == 0u) {
                    sg_m[sg_id] = m_max;
                    sg_l[sg_id] = l_sum;
                }
                sg_o0[sg_id * 32u + lane] = o0;
                sg_o1[sg_id * 32u + lane] = o1;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg_id == 0u) {
                    float gm = sg_m[0];
                    for (uint si = 1u; si < 8u; si++) gm = metal::max(gm, sg_m[si]);
                    float ltot = 0.0f, vo0 = 0.0f, vo1 = 0.0f;
                    for (uint si = 0u; si < 8u; si++) {
                        float w = metal::exp2(sg_m[si] - gm);
                        ltot += sg_l[si] * w;
                        vo0 += sg_o0[si * 32u + lane] * w;
                        vo1 += sg_o1[si * 32u + lane] * w;
                    }
                    float inv_l = 1.0f / ltot;
                    vo0 *= inv_l;
                    vo1 *= inv_l;
                    float irh = metal::rsqrt(simd_sum(vo0 * vo0 + vo1 * vo1) * (1.0f / 64.0f) + 1e-5f);
                    const device half* aos_l = ao_subln_w + layer * 256u + h * 64u;
                    tg_ao[lane] = half(vo0 * irh * float(aos_l[lane]));
                    tg_ao[lane + 32u] = half(vo1 * irh * float(aos_l[lane + 32u]));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint gk = tid >> 7;
                uint col = tid & 127u;
                const threadgroup half4* a4 = (const threadgroup half4*)tg_ao;
                const device uint* wo = w_o_c + layer * (4u * 4u * 128u) + h * (4u * 128u) + col;
                const device half* so_l = s_o + layer * 128u;
                float acc = 0.0f;
                uint ko0 = gk * 2u;
                for (uint k = ko0; k < ko0 + 2u; k++) {
                    uchar4 b = as_type<uchar4>(wo[k * 128u]);
                    uint bo = k * 4u;
                    acc += float(
                        dot(a4[bo], lut2[b.x])
                        + dot(a4[bo + 1u], lut2[b.y])
                        + dot(a4[bo + 2u], lut2[b.z])
                        + dot(a4[bo + 3u], lut2[b.w])
                    );
                }
                tg_dp[tid] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128u) {
                    float ov = (tg_dp[tid] + tg_dp[128u + tid]) * float(so_l[tid]);
                    if (h == 0u) ov += float(tg_x[tid]);
                    partials_l[tg_id * 128u + tid] = half(ov);
                }
            } else {
                uint tile = tg_id - 4u;
                uint is_up = sg_id >> 2;
                uint local_sg = sg_id & 3u;
                uint fblk = tile * 4u + local_sg;
                uint row = fblk * 32u + lane;
                const device uint* w_gu_l = w_gu + layer * (NB_FF * 16u * 32u);
                const device half* s_gu_l = s_gu + layer * (2u * DFF);
                const device uint* wp = w_gu_l + fblk * (16u * 32u) + is_up * (8u * 32u) + lane;
                float acc = 0.0f;
                for (uint k = 0u; k < 8u; k++) {
                    uchar4 b = as_type<uchar4>(wp[k * 32u]);
                    uint xb = k * 4u;
                    acc += float(
                        dot(h4[xb], lut2[b.x])
                        + dot(h4[xb + 1u], lut2[b.y])
                        + dot(h4[xb + 2u], lut2[b.z])
                        + dot(h4[xb + 3u], lut2[b.w])
                    );
                }
                tg_ws[tid] = half(acc * float(s_gu_l[is_up * DFF + row]));
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid < 128u) {
                    float g = float(tg_ws[tid]), u = float(tg_ws[128u + tid]);
                    float fv = (g / (1.0f + metal::exp2(-g * 1.44269504f))) * u;
                    tg_dp[tid] = fv;
                    float sqf = simd_sum(fv * fv);
                    if (lane == 0u) sg_sq[sg_id] = sqf;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    tg_inv_rms = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + 1e-5f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128u) {
                    tg_ws[tid] = half(tg_dp[tid] * tg_inv_rms * float(ff_subln_w[layer * DFF + tile * 128u + tid]));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint gk = tid >> 7;
                uint col = tid & 127u;
                const threadgroup half4* f4 = (const threadgroup half4*)tg_ws;
                const device uint* wd = w_d_c + layer * (n_ff_tg * 8u * 128u) + tile * (8u * 128u) + col;
                const device half* sd_l = s_d + layer * 128u;
                float dacc = 0.0f;
                uint kd0 = gk * 4u;
                for (uint k = kd0; k < kd0 + 4u; k++) {
                    uchar4 b = as_type<uchar4>(wd[k * 128u]);
                    uint bf = k * 4u;
                    dacc += float(
                        dot(f4[bf], lut2[b.x])
                        + dot(f4[bf + 1u], lut2[b.y])
                        + dot(f4[bf + 2u], lut2[b.z])
                        + dot(f4[bf + 3u], lut2[b.w])
                    );
                }
                tg_dp[tid] = dacc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128u) {
                    partials_l[tg_id * 128u + tid] = half((tg_dp[tid] + tg_dp[128u + tid]) * float(sd_l[tid]));
                }
            }

            // Layer Barrier (1a after L0, 1b after L1)
            mk_grid_barrier(tid, n_tgs, bar_cnt, bar_gen);

            if (tid < 128u) {
                float x_sum = 0.0f;
                for (uint g = 0u; g < n_tgs; g++) x_sum += float(partials_l[g * 128u + tid]);
                tg_x[tid] = half(x_sum);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // ============== PHASE 2: Final RMSNorm -> Coalesced 4b Tied LM Head -> ArgmaxS1 ==============
        if (tid < 128u) {
            float x_fin = float(tg_x[tid]);
            float sq2 = simd_sum(x_fin * x_fin);
            if (lane == 0u) sg_sq[sg_id] = sq2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            tg_inv_rms = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + 1e-5f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            float hv = float(tg_x[tid]) * tg_inv_rms * float(tg_nfw[tid]);
            tg_h[tid] = half(hv);
            float hs = simd_sum(hv);
            if (lane == 0u) sg_sq[sg_id] = hs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            tg_hsum[0] = sg_sq[0] + sg_sq[1];
            tg_hsum[1] = sg_sq[2] + sg_sq[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float hs0 = tg_hsum[0], hs1 = tg_hsum[1];
        float bv = -1e30f;
        uint bi = 0u;
        for (uint blk = tg_id * 8u + sg_id; blk < n_blocks; blk += n_tgs * 8u) {
            uint row = blk * 32u + lane;
            const device uint* wp = emb_w + blk * (16u * 32u) + lane;
            float a0 = 0.0f, a1 = 0.0f;
            for (uint k = 0u; k < 8u; k++) {
                uint p = wp[k * 32u];
                uint hb = k * 2u;
                a0 += float(
                    dot(h4[hb], half4(ushort4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u)))
                    + dot(h4[hb + 1u], half4(ushort4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, (p >> 28) & 15u)))
                );
            }
            for (uint k = 8u; k < 16u; k++) {
                uint p = wp[k * 32u];
                uint hb = k * 2u;
                a1 += float(
                    dot(h4[hb], half4(ushort4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u)))
                    + dot(h4[hb + 1u], half4(ushort4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, (p >> 28) & 15u)))
                );
            }
            uint sb0 = blk * (2u * 32u) + lane;
            uint sb1 = sb0 + 32u;
            float v = a0 * float(emb_s[sb0]) + hs0 * float(emb_b[sb0])
                    + a1 * float(emb_s[sb1]) + hs1 * float(emb_b[sb1]);
            if (v > bv) {
                bv = v;
                bi = row;
            }
        }
        for (ushort off = 16; off >= 1; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            uint oi = simd_shuffle_xor(bi, off);
            if (ov > bv) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            sg_mv[sg_id] = bv;
            sg_mi[sg_id] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if __METAL_VERSION__ < 320
        threadgroup_barrier(mem_flags::mem_device);
#endif
        if (tid == 0u) {
            float mv = sg_mv[0];
            uint mi = sg_mi[0];
            for (uint s = 1u; s < 8u; s++) {
                if (sg_mv[s] > mv) {
                    mv = sg_mv[s];
                    mi = sg_mi[s];
                }
            }
            s1_v[tg_id] = mv;
            s1_i[tg_id] = mi;

            // ============== BARRIER 2 + FUSED STAGE-2 ARGMAX + EXACT STOP ==============
#if __METAL_VERSION__ >= 320
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
            uint cg = atomic_load_explicit(bar_gen, memory_order_relaxed);
            uint ar = atomic_fetch_add_explicit(bar_cnt, 1u, memory_order_relaxed) + 1u;
            if (ar == n_tgs) {
                float fv = s1_v[0];
                uint fi = s1_i[0];
                for (uint g = 1u; g < n_tgs; g++) {
                    float gv = s1_v[g];
                    if (gv > fv) {
                        fv = gv;
                        fi = s1_i[g];
                    }
                }
                cur_tok_ptr[0] = fi;
                if (fi == eot_id) {
                    stop_ptr[0] = 1u;
                } else {
                    uint ng = n_gen_ptr[0];
                    out_buf[1u + ng] = int(fi);
                    n_gen_ptr[0] = ng + 1u;
                    uint cc = char_cnt_ptr[0] + tok_lens[fi];
                    char_cnt_ptr[0] = cc;
                    if (cc >= max_chars) stop_ptr[0] = 1u;
                }
                atomic_store_explicit(bar_cnt, 0u, memory_order_relaxed);
                atomic_store_explicit(bar_gen, cg + 1u, memory_order_relaxed);
            } else {
                uint sp = 0u;
                while (atomic_load_explicit(bar_gen, memory_order_relaxed) == cg) {
                    if (++sp > 4000000u) break;
                }
            }
#if __METAL_VERSION__ >= 320
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
        }
#if __METAL_VERSION__ >= 320
        threadgroup_barrier(mem_flags::mem_threadgroup);
#else
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
#endif
    }

    if (tg_id == 0u && tid == 0u) {
        out_buf[0] = int(n_gen_ptr[0]);
    }
}

// ============================================================================
// iOS / App Clip / Extension Watchdog-Safe Kernels (ExecutionMode.chunkedSafe)
// ============================================================================
// ZERO inter-threadgroup spinlocks (no device-memory LOBE assumptions).
// Every phase transition is a native Metal dispatch / ICB barrier boundary,
// while preserving 100% bit-exact arithmetic parity with V17 persistent mode.
//
// state_buf layout (uint32 words):
//   [2]  cur_tok    [3] n_gen     [4] char_cnt   [5] stop     [6] pos
//   [64..127]  s1_v (float)       [128..191] s1_i (uint)
//   [192..255] x_buf (half[128])
//   [256 .. 256 + 4*n_tgs*64 - 1]        partials (half[4 * n_tgs * 128])
//   [256 + 4*n_tgs*64 .. +511]           conv_ring (half[8 * 128])
//   [256 + 4*n_tgs*64 + 512 .. +575]     h_buf (half[128])

constant uint MK_SAFE_LAYER [[function_constant(0)]];
constant bool MK_SAFE_IS_PREFILL [[function_constant(1)]];

kernel void mk_safe_embed_conv_prefill(
    constant MonoKernelParams& params [[buffer(0)]],
    device const int* prompt_ids      [[buffer(1)]],
    device uint* state_buf            [[buffer(3)]],
    device const uint* emb_w          [[buffer(4)]],
    device const half* emb_s          [[buffer(5)]],
    device const half* emb_b          [[buffer(6)]],
    device const half* conv_w         [[buffer(7)]],
    device const half* rn_w           [[buffer(8)]],
    uint3 tptg [[thread_position_in_threadgroup]]
) {
    threadgroup half tg_emb[128];
    threadgroup half tg_x[128];
    threadgroup float sg_sq[4];
    threadgroup float tg_inv_rms[1];

    const uint pos = state_buf[6u];
    if (pos + 1u >= params.n_prompt) return;

    const uint lane = tptg.x;
    const uint sg_id = tptg.y;
    const uint tid = sg_id * 32u + lane;
    const uint n_tgs = params.n_tg;

    device half* x_buf     = (device half*)(state_buf + 192u);
    device half* conv_ring = (device half*)(state_buf + 256u + 4u * n_tgs * 64u);
    device half* h_buf     = (device half*)(state_buf + 256u + 4u * n_tgs * 64u + 512u);

    const uint tok_id = uint(prompt_ids[pos]);
    if (tid < 16u) {
        uint blk = tok_id >> 5;
        uint sub = tok_id & 31u;
        uint p = emb_w[blk * (16u * 32u) + tid * 32u + sub];
        uint gi = tid >> 3;
        uint sb = blk * (2u * 32u) + gi * 32u + sub;
        float sc = float(emb_s[sb]);
        float bi = float(emb_b[sb]);
        uint b = tid * 8u;
        tg_emb[b + 0u] = half(float(p & 15u) * sc + bi);
        tg_emb[b + 1u] = half(float((p >> 4) & 15u) * sc + bi);
        tg_emb[b + 2u] = half(float((p >> 8) & 15u) * sc + bi);
        tg_emb[b + 3u] = half(float((p >> 12) & 15u) * sc + bi);
        tg_emb[b + 4u] = half(float((p >> 16) & 15u) * sc + bi);
        tg_emb[b + 5u] = half(float((p >> 20) & 15u) * sc + bi);
        tg_emb[b + 6u] = half(float((p >> 24) & 15u) * sc + bi);
        tg_emb[b + 7u] = half(float((p >> 28) & 15u) * sc + bi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float x0 = float(tg_emb[tid]);
    float xc = x0 + x0 * float(conv_w[tid]);
    for (uint j = 1u; j < 8u; j++) {
        if (pos >= j) {
            xc += float(conv_ring[((pos - j) & 7u) * 128u + tid]) * float(conv_w[j * 128u + tid]);
        }
    }
    tg_x[tid] = half(xc);
    x_buf[tid] = tg_x[tid];
    conv_ring[(pos & 7u) * 128u + tid] = half(x0);

    float sq = simd_sum(xc * xc);
    if (lane == 0u) sg_sq[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        tg_inv_rms[0] = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    h_buf[tid] = half(float(tg_x[tid]) * tg_inv_rms[0] * float(rn_w[tid]));
}

kernel void mk_safe_prefill_l1_kv(
    constant MonoKernelParams& params [[buffer(0)]],
    device uint* state_buf            [[buffer(3)]],
    device const half* rn_w           [[buffer(8)]],
    device const uint* w_qkv          [[buffer(9)]],
    device const half* s_qkv          [[buffer(10)]],
    device half* k_cache              [[buffer(13)]],
    device half* v_cache              [[buffer(14)]],
    uint3 tptg [[thread_position_in_threadgroup]]
) {
    threadgroup half tg_x[128];
    threadgroup half tg_h[128];
    threadgroup float tg_inv_rms;
    threadgroup float sg_sq[4];
    threadgroup half tg_ws[256];
    threadgroup half4 lut2[256];

    const uint pos = state_buf[6u];
    if (pos + 1u >= params.n_prompt) return;

    const uint lane = tptg.x;
    const uint sg_id = tptg.y;
    const uint tid = sg_id * 32u + lane;
    const uint n_tgs = params.n_tg;
    const uint S_max = params.s_max;
    const float rope_step = params.rope_log2_step;

    device half* partials = (device half*)(state_buf + 256u);
    const threadgroup half4* h4 = (const threadgroup half4*)tg_h;

    lut2[tid] = half4(
        float(tid & 3u) - 1.0f,
        float((tid >> 2) & 3u) - 1.0f,
        float((tid >> 4) & 3u) - 1.0f,
        float((tid >> 6) & 3u) - 1.0f
    );
    if (tid < 128u) {
        float x1 = 0.0f;
        for (uint g = 0u; g < n_tgs; g++) x1 += float(partials[g * 128u + tid]);
        tg_x[tid] = half(x1);
        float sq1 = simd_sum(x1 * x1);
        if (lane == 0u) sg_sq[sg_id] = sq1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        tg_inv_rms = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        tg_h[tid] = half(float(tg_x[tid]) * tg_inv_rms * float(rn_w[128u + tid]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint* w_qkv1 = w_qkv + (16u * 8u * 32u);
    const device half* s_qkv1 = s_qkv + 512u;
    uint blk = 8u + sg_id;
    const device uint* wp = w_qkv1 + blk * (8u * 32u) + lane;
    float acc = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
        uchar4 b = as_type<uchar4>(wp[k * 32u]);
        uint xb = k * 4u;
        acc += float(
            dot(h4[xb], lut2[b.x])
            + dot(h4[xb + 1u], lut2[b.y])
            + dot(h4[xb + 2u], lut2[b.z])
            + dot(h4[xb + 3u], lut2[b.w])
        );
    }
    tg_ws[tid] = half(acc * float(s_qkv1[256u + tid]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint kv_h = tid >> 5;
        uint l = tid & 31u;
        float inv_f = metal::exp2(float(l) * rope_step);
        float c;
        float s = metal::sincos(float(pos) * inv_f, c);
        uint base = kv_h * 64u;
        float k0 = float(tg_ws[base + l]), k1 = float(tg_ws[base + l + 32u]);
        uint off = ((2u + kv_h) * S_max + pos) * 64u;
        k_cache[off + l] = half(k0 * c - k1 * s);
        k_cache[off + l + 32u] = half(k0 * s + k1 * c);
        v_cache[off + l] = tg_ws[128u + base + l];
        v_cache[off + l + 32u] = tg_ws[128u + base + l + 32u];
    }
    if (tid == 0u) {
        state_buf[6u] = pos + 1u;
    }
}

kernel void mk_safe_embed_conv_decode(
    constant MonoKernelParams& params [[buffer(0)]],
    device uint* state_buf            [[buffer(3)]],
    device const uint* emb_w          [[buffer(4)]],
    device const half* emb_s          [[buffer(5)]],
    device const half* emb_b          [[buffer(6)]],
    device const half* conv_w         [[buffer(7)]],
    uint3 tptg [[thread_position_in_threadgroup]]
) {
    threadgroup half tg_emb[128];

    if (state_buf[5u] != 0u) return;
    const uint pos = state_buf[6u];
    if (pos >= params.s_max) {
        if (tptg.x == 0u && tptg.y == 0u) state_buf[5u] = 1u;
        return;
    }

    const uint tid = tptg.y * 32u + tptg.x;
    const uint n_tgs = params.n_tg;
    const uint tok_id = state_buf[2u];

    device half* x_buf     = (device half*)(state_buf + 192u);
    device half* conv_ring = (device half*)(state_buf + 256u + 4u * n_tgs * 64u);

    if (tid < 16u) {
        uint blk = tok_id >> 5;
        uint sub = tok_id & 31u;
        uint p = emb_w[blk * (16u * 32u) + tid * 32u + sub];
        uint gi = tid >> 3;
        uint sb = blk * (2u * 32u) + gi * 32u + sub;
        float sc = float(emb_s[sb]);
        float bi = float(emb_b[sb]);
        uint b = tid * 8u;
        tg_emb[b + 0u] = half(float(p & 15u) * sc + bi);
        tg_emb[b + 1u] = half(float((p >> 4) & 15u) * sc + bi);
        tg_emb[b + 2u] = half(float((p >> 8) & 15u) * sc + bi);
        tg_emb[b + 3u] = half(float((p >> 12) & 15u) * sc + bi);
        tg_emb[b + 4u] = half(float((p >> 16) & 15u) * sc + bi);
        tg_emb[b + 5u] = half(float((p >> 20) & 15u) * sc + bi);
        tg_emb[b + 6u] = half(float((p >> 24) & 15u) * sc + bi);
        tg_emb[b + 7u] = half(float((p >> 28) & 15u) * sc + bi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float x_cur = float(tg_emb[tid]);
    float xc = x_cur + x_cur * float(conv_w[tid]);
    for (uint j = 1u; j < 8u; j++) {
        if (pos >= j) {
            xc += float(conv_ring[((pos - j) & 7u) * 128u + tid]) * float(conv_w[j * 128u + tid]);
        }
    }
    x_buf[tid] = half(xc);
    conv_ring[(pos & 7u) * 128u + tid] = half(x_cur);
}

kernel void mk_safe_layer_step(
    constant MonoKernelParams& params [[buffer(0)]],
    device uint* state_buf            [[buffer(3)]],
    device const half* rn_w           [[buffer(8)]],
    device const uint* w_qkv          [[buffer(9)]],
    device const half* s_qkv          [[buffer(10)]],
    device const uint* w_gu           [[buffer(11)]],
    device const half* s_gu           [[buffer(12)]],
    device half* k_cache              [[buffer(13)]],
    device half* v_cache              [[buffer(14)]],
    device const half* ao_subln_w     [[buffer(15)]],
    device const half* ff_subln_w     [[buffer(16)]],
    device const uint* w_o_c          [[buffer(17)]],
    device const half* s_o            [[buffer(18)]],
    device const uint* w_d_c          [[buffer(19)]],
    device const half* s_d            [[buffer(20)]],
    uint3 tptg [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup half tg_x[128];
    threadgroup half tg_h[128];
    threadgroup float tg_inv_rms;
    threadgroup float sg_sq[8];
    threadgroup half tg_ws[256];
    threadgroup half tg_ao[64];
    threadgroup float tg_dp[256];
    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    threadgroup float sg_o0[8 * 32];
    threadgroup float sg_o1[8 * 32];
    threadgroup half4 lut2[256];

    const uint pos = state_buf[6u];
    if (MK_SAFE_IS_PREFILL) {
        if (pos + 1u >= params.n_prompt) return;
    } else {
        if (state_buf[5u] != 0u) return;
    }

    const uint layer = MK_SAFE_LAYER;
    const uint lane = tptg.x;
    const uint sg_id = tptg.y;
    const uint tid = sg_id * 32u + lane;
    const uint tg_id = tgid.x;
    const uint n_tgs = params.n_tg;
    const uint n_ff_tg = n_tgs - 4u;
    const uint DFF = n_ff_tg * 128u;
    const uint NB_FF = n_ff_tg * 4u;
    const uint S_max = params.s_max;
    const float inv_freq_lane = metal::exp2(float(lane) * params.rope_log2_step);

    device half* x_buf    = (device half*)(state_buf + 192u);
    device half* partials = (device half*)(state_buf + 256u);
    device half* h_buf    = (device half*)(state_buf + 256u + 4u * n_tgs * 64u + 512u);
    const threadgroup half4* h4 = (const threadgroup half4*)tg_h;

    lut2[tid] = half4(
        float(tid & 3u) - 1.0f,
        float((tid >> 2) & 3u) - 1.0f,
        float((tid >> 4) & 3u) - 1.0f,
        float((tid >> 6) & 3u) - 1.0f
    );
    if (MK_SAFE_IS_PREFILL) {
        if (tid < 128u) {
            tg_x[tid] = x_buf[tid];
            tg_h[tid] = h_buf[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid < 128u) {
            half xv = x_buf[tid];
            tg_x[tid] = xv;
            float xl = float(xv);
            float sq = simd_sum(xl * xl);
            if (lane == 0u) sg_sq[sg_id] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            tg_inv_rms = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + 1e-5f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            tg_h[tid] = half(float(tg_x[tid]) * tg_inv_rms * float(rn_w[layer * 128u + tid]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tg_id < 4u) {
        uint h = tg_id;
        uint kv_h = h >> 1;
        const device uint* w_qkv_l = w_qkv + layer * (16u * 8u * 32u);
        const device half* s_qkv_l = s_qkv + layer * 512u;
        if (sg_id < 6u) {
            uint i = sg_id;
            uint blk = (i < 2u) ? (h * 2u + i) : ((i < 4u) ? (8u + kv_h * 2u + (i - 2u)) : (12u + kv_h * 2u + (i - 4u)));
            uint row = blk * 32u + lane;
            const device uint* wp = w_qkv_l + blk * (8u * 32u) + lane;
            float acc = 0.0f;
            for (uint k = 0u; k < 8u; k++) {
                uchar4 b = as_type<uchar4>(wp[k * 32u]);
                uint xb = k * 4u;
                acc += float(
                    dot(h4[xb], lut2[b.x])
                    + dot(h4[xb + 1u], lut2[b.y])
                    + dot(h4[xb + 2u], lut2[b.z])
                    + dot(h4[xb + 3u], lut2[b.w])
                );
            }
            tg_ws[i * 32u + lane] = half(acc * float(s_qkv_l[row]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float c;
        float s = metal::sincos(float(pos) * inv_freq_lane, c);
        float q0 = float(tg_ws[lane]), q1 = float(tg_ws[lane + 32u]);
        float rq0 = q0 * c - q1 * s, rq1 = q0 * s + q1 * c;
        float k0 = float(tg_ws[64u + lane]), k1 = float(tg_ws[64u + lane + 32u]);
        float rk0 = k0 * c - k1 * s, rk1 = k0 * s + k1 * c;
        float v0 = float(tg_ws[128u + lane]), v1 = float(tg_ws[128u + lane + 32u]);
        uint kv_slot = layer * 2u + kv_h;
        if (sg_id == 0u && (h & 1u) == 0u) {
            uint off = (kv_slot * S_max + pos) * 64u;
            k_cache[off + lane] = half(rk0);
            k_cache[off + lane + 32u] = half(rk1);
            v_cache[off + lane] = half(v0);
            v_cache[off + lane + 32u] = half(v1);
        }
        const device half* kc_h = k_cache + kv_slot * S_max * 64u;
        const device half* vc_h = v_cache + kv_slot * S_max * 64u;
        const float SL2 = 0.125f * 1.44269504089f;
        float m_max = -1e30f, l_sum = 0.0f, o0 = 0.0f, o1 = 0.0f;
        for (uint t = sg_id; t < pos; t += 8u) {
            uint off = t * 64u;
            float sc = simd_sum(rq0 * float(kc_h[off + lane]) + rq1 * float(kc_h[off + lane + 32u])) * SL2;
            float nm = metal::max(m_max, sc);
            float a = metal::exp2(m_max - nm), b = metal::exp2(sc - nm);
            l_sum = l_sum * a + b;
            o0 = o0 * a + b * float(vc_h[off + lane]);
            o1 = o1 * a + b * float(vc_h[off + lane + 32u]);
            m_max = nm;
        }
        if (sg_id == 0u) {
            float sc = simd_sum(rq0 * rk0 + rq1 * rk1) * SL2;
            float nm = metal::max(m_max, sc);
            float a = metal::exp2(m_max - nm), b = metal::exp2(sc - nm);
            l_sum = l_sum * a + b;
            o0 = o0 * a + b * v0;
            o1 = o1 * a + b * v1;
            m_max = nm;
        }
        if (lane == 0u) {
            sg_m[sg_id] = m_max;
            sg_l[sg_id] = l_sum;
        }
        sg_o0[sg_id * 32u + lane] = o0;
        sg_o1[sg_id * 32u + lane] = o1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float gm = sg_m[0];
            for (uint si = 1u; si < 8u; si++) gm = metal::max(gm, sg_m[si]);
            float ltot = 0.0f, vo0 = 0.0f, vo1 = 0.0f;
            for (uint si = 0u; si < 8u; si++) {
                float w = metal::exp2(sg_m[si] - gm);
                ltot += sg_l[si] * w;
                vo0 += sg_o0[si * 32u + lane] * w;
                vo1 += sg_o1[si * 32u + lane] * w;
            }
            float inv_l = 1.0f / ltot;
            vo0 *= inv_l;
            vo1 *= inv_l;
            float irh = metal::rsqrt(simd_sum(vo0 * vo0 + vo1 * vo1) * (1.0f / 64.0f) + 1e-5f);
            const device half* aos_l = ao_subln_w + layer * 256u + h * 64u;
            tg_ao[lane] = half(vo0 * irh * float(aos_l[lane]));
            tg_ao[lane + 32u] = half(vo1 * irh * float(aos_l[lane + 32u]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gk = tid >> 7;
        uint col = tid & 127u;
        const threadgroup half4* a4 = (const threadgroup half4*)tg_ao;
        const device uint* wo = w_o_c + layer * (4u * 4u * 128u) + h * (4u * 128u) + col;
        const device half* so_l = s_o + layer * 128u;
        float acc = 0.0f;
        uint ko0 = gk * 2u;
        for (uint k = ko0; k < ko0 + 2u; k++) {
            uchar4 b = as_type<uchar4>(wo[k * 128u]);
            uint bo = k * 4u;
            acc += float(
                dot(a4[bo], lut2[b.x])
                + dot(a4[bo + 1u], lut2[b.y])
                + dot(a4[bo + 2u], lut2[b.z])
                + dot(a4[bo + 3u], lut2[b.w])
            );
        }
        tg_dp[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            float ov = (tg_dp[tid] + tg_dp[128u + tid]) * float(so_l[tid]);
            if (h == 0u) ov += float(tg_x[tid]);
            partials[tg_id * 128u + tid] = half(ov);
        }
    } else {
        uint tile = tg_id - 4u;
        uint is_up = sg_id >> 2;
        uint local_sg = sg_id & 3u;
        uint fblk = tile * 4u + local_sg;
        uint row = fblk * 32u + lane;
        const device uint* w_gu_l = w_gu + layer * (NB_FF * 16u * 32u);
        const device half* s_gu_l = s_gu + layer * (2u * DFF);
        const device uint* wp = w_gu_l + fblk * (16u * 32u) + is_up * (8u * 32u) + lane;
        float acc = 0.0f;
        for (uint k = 0u; k < 8u; k++) {
            uchar4 b = as_type<uchar4>(wp[k * 32u]);
            uint xb = k * 4u;
            acc += float(
                dot(h4[xb], lut2[b.x])
                + dot(h4[xb + 1u], lut2[b.y])
                + dot(h4[xb + 2u], lut2[b.z])
                + dot(h4[xb + 3u], lut2[b.w])
            );
        }
        tg_ws[tid] = half(acc * float(s_gu_l[is_up * DFF + row]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            float g = float(tg_ws[tid]), u = float(tg_ws[128u + tid]);
            float fv = (g / (1.0f + metal::exp2(-g * 1.44269504f))) * u;
            tg_dp[tid] = fv;
            float sqf = simd_sum(fv * fv);
            if (lane == 0u) sg_sq[sg_id] = sqf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            tg_inv_rms = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + 1e-5f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            tg_ws[tid] = half(tg_dp[tid] * tg_inv_rms * float(ff_subln_w[layer * DFF + tile * 128u + tid]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gk = tid >> 7;
        uint col = tid & 127u;
        const threadgroup half4* f4 = (const threadgroup half4*)tg_ws;
        const device uint* wd = w_d_c + layer * (n_ff_tg * 8u * 128u) + tile * (8u * 128u) + col;
        const device half* sd_l = s_d + layer * 128u;
        float dacc = 0.0f;
        uint kd0 = gk * 4u;
        for (uint k = kd0; k < kd0 + 4u; k++) {
            uchar4 b = as_type<uchar4>(wd[k * 128u]);
            uint bf = k * 4u;
            dacc += float(
                dot(f4[bf], lut2[b.x])
                + dot(f4[bf + 1u], lut2[b.y])
                + dot(f4[bf + 2u], lut2[b.z])
                + dot(f4[bf + 3u], lut2[b.w])
            );
        }
        tg_dp[tid] = dacc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            partials[tg_id * 128u + tid] = half((tg_dp[tid] + tg_dp[128u + tid]) * float(sd_l[tid]));
        }
    }
}

kernel void mk_safe_reduce_x(
    constant MonoKernelParams& params [[buffer(0)]],
    device uint* state_buf            [[buffer(3)]],
    uint3 tptg [[thread_position_in_threadgroup]]
) {
    if (state_buf[5u] != 0u) return;
    const uint tid = tptg.y * 32u + tptg.x;
    const uint n_tgs = params.n_tg;
    device half* x_buf    = (device half*)(state_buf + 192u);
    device half* partials = (device half*)(state_buf + 256u);

    float x_sum = 0.0f;
    for (uint g = 0u; g < n_tgs; g++) x_sum += float(partials[g * 128u + tid]);
    x_buf[tid] = half(x_sum);
}

kernel void mk_safe_lm_head_s1(
    constant MonoKernelParams& params [[buffer(0)]],
    device uint* state_buf            [[buffer(3)]],
    device const uint* emb_w          [[buffer(4)]],
    device const half* emb_s          [[buffer(5)]],
    device const half* emb_b          [[buffer(6)]],
    device const half* nf_w           [[buffer(21)]],
    uint3 tptg [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup half tg_x[128];
    threadgroup half tg_h[128];
    threadgroup float tg_inv_rms;
    threadgroup float tg_hsum[2];
    threadgroup float sg_sq[4];
    threadgroup float sg_mv[8];
    threadgroup uint sg_mi[8];

    if (state_buf[5u] != 0u) return;

    const uint lane = tptg.x;
    const uint sg_id = tptg.y;
    const uint tid = sg_id * 32u + lane;
    const uint tg_id = tgid.x;
    const uint n_tgs = params.n_tg;
    const uint n_blocks = params.n_blocks;

    device float* s1_v    = (device float*)(state_buf + 64u);
    device uint* s1_i     = (device uint*)(state_buf + 128u);
    device half* partials = (device half*)(state_buf + 256u);
    const threadgroup half4* h4 = (const threadgroup half4*)tg_h;

    if (tid < 128u) {
        float x_sum = 0.0f;
        for (uint g = 0u; g < n_tgs; g++) x_sum += float(partials[g * 128u + tid]);
        half xh = half(x_sum);
        tg_x[tid] = xh;
        float x_fin = float(xh);
        float sq2 = simd_sum(x_fin * x_fin);
        if (lane == 0u) sg_sq[sg_id] = sq2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        tg_inv_rms = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        float hv = float(tg_x[tid]) * tg_inv_rms * float(nf_w[tid]);
        tg_h[tid] = half(hv);
        float hs = simd_sum(hv);
        if (lane == 0u) sg_sq[sg_id] = hs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        tg_hsum[0] = sg_sq[0] + sg_sq[1];
        tg_hsum[1] = sg_sq[2] + sg_sq[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float hs0 = tg_hsum[0], hs1 = tg_hsum[1];
    float bv = -1e30f;
    uint bi = 0u;
    for (uint blk = tg_id * 8u + sg_id; blk < n_blocks; blk += n_tgs * 8u) {
        uint row = blk * 32u + lane;
        const device uint* wp = emb_w + blk * (16u * 32u) + lane;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint k = 0u; k < 8u; k++) {
            uint p = wp[k * 32u];
            uint hb = k * 2u;
            a0 += float(
                dot(h4[hb], half4(ushort4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u)))
                + dot(h4[hb + 1u], half4(ushort4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, (p >> 28) & 15u)))
            );
        }
        for (uint k = 8u; k < 16u; k++) {
            uint p = wp[k * 32u];
            uint hb = k * 2u;
            a1 += float(
                dot(h4[hb], half4(ushort4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u)))
                + dot(h4[hb + 1u], half4(ushort4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, (p >> 28) & 15u)))
            );
        }
        uint sb0 = blk * (2u * 32u) + lane;
        uint sb1 = sb0 + 32u;
        float v = a0 * float(emb_s[sb0]) + hs0 * float(emb_b[sb0])
                + a1 * float(emb_s[sb1]) + hs1 * float(emb_b[sb1]);
        if (v > bv) {
            bv = v;
            bi = row;
        }
    }
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        uint oi = simd_shuffle_xor(bi, off);
        if (ov > bv) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0u) {
        sg_mv[sg_id] = bv;
        sg_mi[sg_id] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mv = sg_mv[0];
        uint mi = sg_mi[0];
        for (uint s = 1u; s < 8u; s++) {
            if (sg_mv[s] > mv) {
                mv = sg_mv[s];
                mi = sg_mi[s];
            }
        }
        s1_v[tg_id] = mv;
        s1_i[tg_id] = mi;
    }
}

kernel void mk_safe_argmax_s2(
    constant MonoKernelParams& params [[buffer(0)]],
    device const uint* tok_lens       [[buffer(2)]],
    device uint* state_buf            [[buffer(3)]],
    device int* out_buf               [[buffer(22)]],
    uint3 tptg [[thread_position_in_threadgroup]]
) {
    if (tptg.x != 0u || state_buf[5u] != 0u) return;

    const uint n_tgs = params.n_tg;
    device float* s1_v = (device float*)(state_buf + 64u);
    device uint* s1_i  = (device uint*)(state_buf + 128u);

    float fv = s1_v[0];
    uint fi = s1_i[0];
    for (uint g = 1u; g < n_tgs; g++) {
        float gv = s1_v[g];
        if (gv > fv) {
            fv = gv;
            fi = s1_i[g];
        }
    }
    state_buf[2u] = fi;
    if (fi == params.eot_id) {
        state_buf[5u] = 1u;
    } else {
        uint ng = state_buf[3u];
        out_buf[1u + ng] = int(fi);
        ng += 1u;
        state_buf[3u] = ng;
        out_buf[0] = int(ng);
        uint cc = state_buf[4u] + tok_lens[fi];
        state_buf[4u] = cc;
        if (cc >= params.max_chars) state_buf[5u] = 1u;
    }
    state_buf[6u] = state_buf[6u] + 1u;
}

