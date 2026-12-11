#!/usr/bin/env python3
"""Generate a cross-language numerical parity fixture for MonoKernel-2L-Turbo-V17.

Exports a deterministic `.mkbin` model using the exact `exp_11`/`exp_13` quantization and
packing layout (`tools/export_mkbin.py`) and computes ground-truth autoregressive token IDs
using an independent pure-NumPy reference implementation of the exact `exp_13` model math.

Usage:
    python3 tools/gen_parity_fixture.py --out-dir Tests/Fixtures
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Allow importing sibling export_mkbin.py regardless of CWD
sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_mkbin as mk  # noqa: E402


# ---------------------------------------------------------------------------
# Independent Pure-NumPy Reference Implementation of MonoKernel-2L-Turbo-V17
# (Matches exp_13_monokernel_2l_turbo_m4/model.py::forward_packed_eval math)
# ---------------------------------------------------------------------------

def unpack_ternary_2bit(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Unpack (N, K//16) uint32 ternary codes {0:-1, 1:0, 2:+1} + fp16 scales -> (N, K) fp32."""
    N, nw = packed.shape
    out = np.empty((N, nw * 16), dtype=np.float32)
    for i in range(16):
        codes = ((packed >> np.uint32(2 * i)) & np.uint32(3)).astype(np.float32) - 1.0
        out[:, i::16] = codes
    return out * scale.astype(np.float32)[:, None]


def dequantize_emb4(emb_w_q: np.ndarray, emb_s: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
    """Dequantize group-64 4-bit affine embeddings -> (V, 128) float16 (then fp32)."""
    V, nw = emb_w_q.shape
    assert nw == 16
    q = np.empty((V, 128), dtype=np.float32)
    for i in range(8):
        q[:, i::8] = ((emb_w_q >> np.uint32(4 * i)) & np.uint32(15)).astype(np.float32)
    q = q.reshape(V, 2, 64)
    w = q * emb_s.astype(np.float32)[:, :, None] + emb_b.astype(np.float32)[:, :, None]
    return w.reshape(V, 128).astype(np.float16)


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    xf = x.astype(np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(eps))
    return (xf * inv_rms * weight.astype(np.float32)).astype(np.float16)


def apply_rope_half_split(x: np.ndarray, pos: int, rope_theta: float = 10000.0) -> np.ndarray:
    """Apply non-traditional half-split RoPE (dims [0..31] paired with [32..63]) at position `pos`."""
    # x shape: (..., 64)
    lanes = np.arange(32, dtype=np.float32)
    inv_freq = np.exp2(lanes * (-np.log2(np.float32(rope_theta)) / np.float32(32.0)))
    angles = np.float32(pos) * inv_freq
    c = np.cos(angles)
    s = np.sin(angles)
    x0 = x[..., :32].astype(np.float32)
    x1 = x[..., 32:].astype(np.float32)
    out = np.empty_like(x, dtype=np.float32)
    out[..., :32] = x0 * c - x1 * s
    out[..., 32:] = x0 * s + x1 * c
    return out


class MonoKernel2LNumpyReference:
    """Exact pure-NumPy reference of quantized MonoKernel-2L-Turbo-V17."""

    def __init__(self, raw: Dict[str, np.ndarray], cfg: dict, tok_lens: np.ndarray):
        self.cfg = cfg
        self.d_ff = int(cfg["d_ff"])
        self.tile_n = int(cfg["tile_n"])
        self.n_ff_tg = self.d_ff // self.tile_n
        self.rope_theta = float(cfg["rope_theta"])
        self.max_seq_len = int(cfg["max_seq_len"])
        self.tok_lens = tok_lens.astype(np.uint32)

        emb_q, emb_s, emb_b = mk.quantize_emb4_affine(raw["tok_emb.weight"].astype(np.float16), group_size=64)
        self.emb_table = dequantize_emb4(emb_q, emb_s, emb_b)  # [V, 128] float16
        self.emb_q = emb_q
        self.emb_s = emb_s.astype(np.float16)
        self.emb_b = emb_b.astype(np.float16)

        self.conv_w = raw["blocks.0.conv.weight"].astype(np.float16)  # [8, 128]
        self.nf_w = raw["norm_f.weight"].astype(np.float16)

        self.layers = []
        for l in range(2):
            p = f"blocks.{l}"
            layer_w = {
                "rn_w": raw[f"{p}.norm.weight"].astype(np.float16),
                "ao_subln_w": raw[f"{p}.attn_subln.weight"].astype(np.float16),
                "ff_subln_w": raw[f"{p}.ffn_subln.weight"].astype(np.float16),
            }
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                packed, scale = mk.pack_ternary_2bit_u32(raw[f"{p}.{name}.weight"])
                layer_w[name] = unpack_ternary_2bit(packed, scale)  # exact unpacked ternary * fp16 scale
            self.layers.append(layer_w)

    def generate(
        self,
        prompt_ids: List[int],
        max_tokens: int,
        max_chars: int,
        eot_id: int,
    ) -> Tuple[List[int], float]:
        """Autoregressive greedy decode returning (generated_token_ids, min_top1_top2_margin)."""
        s_max = self.max_seq_len
        k_cache = np.zeros((2, 2, s_max, 64), dtype=np.float16)
        v_cache = np.zeros((2, 2, s_max, 64), dtype=np.float16)
        conv_hist = np.zeros((s_max, 128), dtype=np.float16)

        def step_token(pos: int, tok_id: int, need_logits: bool) -> np.ndarray | None:
            x0 = self.emb_table[tok_id].astype(np.float32)
            conv_hist[pos] = x0.astype(np.float16)
            xc = x0 + x0 * self.conv_w[0].astype(np.float32)
            for j in range(1, 8):
                if pos >= j:
                    xc = xc + conv_hist[pos - j].astype(np.float32) * self.conv_w[j].astype(np.float32)
            x = xc.astype(np.float16)

            for l in range(2):
                lw = self.layers[l]
                h = rms_norm(x, lw["rn_w"]).astype(np.float32)

                # Attention (4 Q heads, 2 KV heads)
                q = (h @ lw["q_proj"].T).astype(np.float16).astype(np.float32).reshape(4, 64)
                k = (h @ lw["k_proj"].T).astype(np.float16).astype(np.float32).reshape(2, 64)
                v = (h @ lw["v_proj"].T).astype(np.float16).astype(np.float32).reshape(2, 64)

                rq = apply_rope_half_split(q, pos, self.rope_theta)
                rk = apply_rope_half_split(k, pos, self.rope_theta)

                k_cache[l, :, pos, :] = rk.astype(np.float16)
                v_cache[l, :, pos, :] = v.astype(np.float16)

                if not need_logits and l == 1:
                    return None

                ao_heads = np.empty((4, 64), dtype=np.float16)
                for head in range(4):
                    kv_h = head >> 1
                    # Past positions read fp16 KV cache; current pos uses rk/v in fp32
                    ks = k_cache[l, kv_h, : pos + 1, :].astype(np.float32)
                    vs = v_cache[l, kv_h, : pos + 1, :].astype(np.float32)
                    ks[pos] = rk[kv_h]
                    vs[pos] = v[kv_h]
                    scores = (ks @ rq[head]) * np.float32(0.125)
                    scores = scores - np.max(scores)
                    probs = np.exp(scores)
                    probs = probs / np.sum(probs)
                    vo = probs @ vs  # (64,)
                    inv_rms_h = 1.0 / np.sqrt(np.mean(vo * vo) + np.float32(1e-5))
                    subln_w = lw["ao_subln_w"][head * 64 : (head + 1) * 64].astype(np.float32)
                    ao_heads[head] = (vo * inv_rms_h * subln_w).astype(np.float16)

                ao = (ao_heads.reshape(256).astype(np.float32) @ lw["o_proj"].T).astype(np.float16)

                # Parallel FlashFFN (per-128-tile SubLN)
                g = (h @ lw["gate_proj"].T).astype(np.float16).astype(np.float32)
                u = (h @ lw["up_proj"].T).astype(np.float16).astype(np.float32)
                fv = (g / (1.0 + np.exp(-g))) * u
                fv_tiles = fv.reshape(self.n_ff_tg, self.tile_n)
                inv_rms_ff = 1.0 / np.sqrt(np.mean(fv_tiles * fv_tiles, axis=-1, keepdims=True) + np.float32(1e-5))
                ff_norm = (fv_tiles * inv_rms_ff * lw["ff_subln_w"].reshape(self.n_ff_tg, self.tile_n).astype(np.float32)).reshape(self.d_ff).astype(np.float16)
                ff = (ff_norm.astype(np.float32) @ lw["down_proj"].T).astype(np.float16)

                x = (x.astype(np.float32) + ao.astype(np.float32) + ff.astype(np.float32)).astype(np.float16)

            hf = rms_norm(x, self.nf_w).astype(np.float32)
            logits = hf @ self.emb_table.astype(np.float32).T
            return logits

        # Prefill prompt[0 .. n_prompt - 2]
        for pos in range(len(prompt_ids) - 1):
            step_token(pos, int(prompt_ids[pos]), need_logits=False)

        generated: List[int] = []
        min_margin = float("inf")
        cur_tok = int(prompt_ids[-1])
        char_cnt = 0

        for step in range(max_tokens):
            pos = (len(prompt_ids) - 1) + step
            if pos >= s_max:
                break
            logits = step_token(pos, cur_tok, need_logits=True)
            assert logits is not None
            top2_idx = np.argpartition(logits, -2)[-2:]
            top2_vals = np.sort(logits[top2_idx])
            margin = float(top2_vals[1] - top2_vals[0])
            if margin < min_margin:
                min_margin = margin
            next_tok = int(np.argmax(logits))
            if next_tok == eot_id:
                break
            generated.append(next_tok)
            cur_tok = next_tok
            char_cnt += int(self.tok_lens[next_tok])
            if char_cnt >= max_chars:
                break

        return generated, (0.0 if min_margin == float("inf") else min_margin)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate cross-language parity fixture (.mkbin + expected JSON)")
    ap.add_argument("--out-dir", type=Path, default=Path("Tests/Fixtures"), help="Output directory")
    ap.add_argument("--vocab-size", type=int, default=512)
    ap.add_argument("--d-ff", type=int, default=512)
    ap.add_argument("--max-seq-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    cfg = {
        "vocab_size": args.vocab_size,
        "d_res": 128,
        "d_attn": 256,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": args.d_ff,
        "tile_n": 128,
        "conv_kernel_size": 8,
        "max_seq_len": args.max_seq_len,
        "emb_bits": 4,
        "emb_group_size": 64,
        "eot_id": 0,
        "rope_theta": 10000.0,
    }

    raw = mk.generate_synthetic_raw_weights(args.vocab_size, args.d_ff, seed=args.seed)
    # Deterministic varied token lengths (2..6 chars; EOT=0 has len 0) to exercise max_chars stop.
    tok_lens = np.array([0 if i == 0 else (2 + (i % 5)) for i in range(args.vocab_size)], dtype=np.uint32)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    mkbin_name = f"parity_v{args.vocab_size}_ff{args.d_ff}.mkbin"
    json_name = f"parity_v{args.vocab_size}_ff{args.d_ff}_expected.json"
    mkbin_path = out_dir / mkbin_name
    json_path = out_dir / json_name

    packed = mk.pack_from_raw_weights(raw, cfg, tok_lens)
    total_bytes = mk.write_mkbin(
        mkbin_path,
        vocab_size=args.vocab_size,
        n_layers=2,
        d_res=128,
        d_attn=256,
        n_heads=4,
        n_kv_heads=2,
        d_ff=args.d_ff,
        tile_n=128,
        conv_kernel_size=8,
        max_seq_len=args.max_seq_len,
        emb_bits=4,
        emb_group_size=64,
        eot_id=0,
        rope_theta=10000.0,
        tensors_in_order=packed,
    )

    ref = MonoKernel2LNumpyReference(raw, cfg, tok_lens)

    raw_cases = [
        {
            "name": "single_token_prompt",
            "prompt_ids": [42],
            "max_tokens": 24,
            "max_chars": 500,
            "eot_id": 0,
        },
        {
            "name": "multi_token_prompt",
            "prompt_ids": [7, 19, 103, 255, 401],
            "max_tokens": 24,
            "max_chars": 500,
            "eot_id": 0,
        },
        {
            "name": "conv8_ring_wraparound_13tok_prompt",
            "prompt_ids": [11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 222, 333, 444],
            "max_tokens": 32,
            "max_chars": 500,
            "eot_id": 0,
        },
        {
            "name": "max_chars_early_stop",
            "prompt_ids": [5, 17, 63, 129],
            "max_tokens": 32,
            "max_chars": 18,
            "eot_id": 0,
        },
    ]

    cases = []
    for c in raw_cases:
        gen_ids, min_margin = ref.generate(
            prompt_ids=c["prompt_ids"],
            max_tokens=c["max_tokens"],
            max_chars=c["max_chars"],
            eot_id=c["eot_id"],
        )
        cases.append({
            **c,
            "expected_token_ids": gen_ids,
            "min_logit_margin": round(min_margin, 6),
        })

    # Add an exact EOT early-stop test using the 7th generated token from multi_token_prompt!
    multi_gen = cases[1]["expected_token_ids"]
    if len(multi_gen) >= 8:
        synthetic_eot = int(multi_gen[6])
        eot_gen, eot_margin = ref.generate(
            prompt_ids=cases[1]["prompt_ids"],
            max_tokens=24,
            max_chars=500,
            eot_id=synthetic_eot,
        )
        cases.append({
            "name": "eot_exact_early_stop",
            "prompt_ids": cases[1]["prompt_ids"],
            "max_tokens": 24,
            "max_chars": 500,
            "eot_id": synthetic_eot,
            "expected_token_ids": eot_gen,
            "min_logit_margin": round(eot_margin, 6),
        })

    payload = {
        "model_file": mkbin_name,
        "model_bytes": total_bytes,
        "seed": args.seed,
        "config": cfg,
        "cases": cases,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"Generated {mkbin_path} ({total_bytes / 1024:.1f} KB)")
    print(f"Generated {json_path} with {len(cases)} parity test cases:")
    for c in cases:
        print(
            f"  - {c['name']}: prompt={len(c['prompt_ids'])} tok -> "
            f"gen={len(c['expected_token_ids'])} tok "
            f"(min_margin={c['min_logit_margin']:.4f}, head={c['expected_token_ids'][:6]})"
        )


if __name__ == "__main__":
    main()
