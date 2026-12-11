#!/usr/bin/env python3
"""Export MonoKernel-2L weights into the zero-copy mmap-able `.mkbin` binary format.

Supports two modes (pure Python + NumPy — zero MLX / PyTorch required!):
  1. Synthetic fixture generation (for standalone SwiftPM tests & benchmarks):
       python3 tools/export_mkbin.py --synthetic -o Tests/Fixtures/tiny.mkbin --vocab-size 512 --d-ff 512
       python3 tools/export_mkbin.py --synthetic -o /tmp/full_16k.mkbin --vocab-size 16384 --d-ff 2048
  2. Real trained `exp_11` / `exp_13` checkpoint export (config.json + weights.safetensors):
       python3 tools/export_mkbin.py --from-checkpoint /path/to/ckpt -o model.mkbin
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

MAGIC = b"MKBIN001"
FORMAT_VERSION = 1
HEADER_SIZE = 512
TENSOR_ALIGN = 64
PAGE_ALIGN = 16384  # Apple Silicon arm64 vm_page_size (16 KB) for zero-copy mmap -> MTLBuffer


# ---------------------------------------------------------------------------
# Bit-exact quantization & coalesced packing (matches exp_01 / exp_10 / exp_13)
# ---------------------------------------------------------------------------

def quantize_ternary_absmean(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    w_f32 = w.astype(np.float32)
    scale = np.maximum(np.mean(np.abs(w_f32), axis=-1), np.float32(1e-5))
    q = np.rint(np.clip(w_f32 / scale[:, None], -1.0, 1.0)).astype(np.int8)
    return q, scale.astype(np.float16)


def pack_ternary_2bit_u32(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack (N, K) ternary weights into (N, K // 16) uint32 (codes 0=-1, 1=0, 2=+1)."""
    q, scale = quantize_ternary_absmean(w)
    N, K = q.shape
    assert K % 16 == 0, f"K={K} must be divisible by 16"
    q_u32 = (q.astype(np.int16) + 1).reshape(N, K // 16, 16).astype(np.uint32)
    packed = np.zeros((N, K // 16), dtype=np.uint32)
    for i in range(16):
        packed |= q_u32[:, :, i] << np.uint32(2 * i)
    return packed, scale


def quantize_emb4_affine(w_f16: np.ndarray, group_size: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group-64 4-bit affine quantization matching MLX nn.QuantizedEmbedding(bits=4, group_size=64)."""
    V, D = w_f16.shape
    assert D == 128 and group_size == 64
    ng = D // group_size
    w = w_f16.astype(np.float32).reshape(V, ng, group_size)
    w_min = np.min(w, axis=-1)
    w_max = np.max(w, axis=-1)
    span = w_max - w_min
    scales = np.where(span > 1e-6, span / 15.0, 1.0 / 15.0).astype(np.float32)
    biases = w_min.astype(np.float32)
    q = np.rint(np.clip((w - biases[:, :, None]) / scales[:, :, None], 0.0, 15.0)).astype(np.uint32)
    q = q.reshape(V, D // 8, 8)
    packed = np.zeros((V, D // 8), dtype=np.uint32)
    for i in range(8):
        packed |= q[:, :, i] << np.uint32(4 * i)
    return packed, scales.astype(np.float16), biases.astype(np.float16)


def pack_emb4_coalesced(
    emb_w_q: np.ndarray, emb_s: np.ndarray, emb_b: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    V, NW = emb_w_q.shape
    NG = emb_s.shape[1]
    assert V % 32 == 0 and NW == 16 and NG == 2
    nb = V // 32
    wc = np.ascontiguousarray(emb_w_q.reshape(nb, 32, NW).transpose(0, 2, 1), dtype=np.uint32)
    sc = np.ascontiguousarray(emb_s.astype(np.float16).reshape(nb, 32, NG).transpose(0, 2, 1), dtype=np.float16)
    bc = np.ascontiguousarray(emb_b.astype(np.float16).reshape(nb, 32, NG).transpose(0, 2, 1), dtype=np.float16)
    return wc, sc, bc


def pack_qkv_coalesced(q_p: np.ndarray, k_p: np.ndarray, v_p: np.ndarray) -> np.ndarray:
    qkv = np.concatenate([q_p, k_p, v_p], axis=0)  # [512, 8]
    return np.ascontiguousarray(qkv.reshape(16, 32, 8).transpose(0, 2, 1), dtype=np.uint32)


def pack_gate_up_coalesced(g_p: np.ndarray, u_p: np.ndarray) -> np.ndarray:
    d_ff = g_p.shape[0]
    assert d_ff % 32 == 0 and g_p.shape[1] == 8 and u_p.shape == g_p.shape
    nb = d_ff // 32
    gc = g_p.reshape(nb, 32, 8).transpose(0, 2, 1)
    uc = u_p.reshape(nb, 32, 8).transpose(0, 2, 1)
    return np.ascontiguousarray(np.concatenate([gc, uc], axis=1), dtype=np.uint32)


def pack_o_proj_split4(o_p: np.ndarray) -> np.ndarray:
    assert o_p.shape == (128, 16)
    return np.ascontiguousarray(o_p.reshape(128, 4, 4).transpose(1, 2, 0), dtype=np.uint32)


def pack_down_proj_flash(d_p: np.ndarray, tile_n: int = 128) -> np.ndarray:
    d_out, k_tot = d_p.shape
    kp = tile_n // 16
    assert d_out == 128 and k_tot % kp == 0
    n_tiles = k_tot // kp
    return np.ascontiguousarray(d_p.reshape(128, n_tiles, kp).transpose(1, 2, 0), dtype=np.uint32)


# ---------------------------------------------------------------------------
# Pure-Python safetensors reader (zero external dependencies)
# ---------------------------------------------------------------------------

_ST_DTYPES = {
    "F16": np.float16,
    "F32": np.float32,
    "I32": np.int32,
    "U32": np.uint32,
    "U8": np.uint8,
    "I8": np.int8,
}


def load_safetensors_numpy(path: Path) -> Dict[str, np.ndarray]:
    raw = path.read_bytes()
    header_len = struct.unpack_from("<Q", raw, 0)[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    base = 8 + header_len
    tensors: Dict[str, np.ndarray] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dt_str = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        chunk = raw[base + start : base + end]
        if dt_str == "BF16":
            u16 = np.frombuffer(chunk, dtype=np.uint16).astype(np.uint32)
            arr = (u16 << np.uint32(16)).view(np.float32).reshape(shape)
        else:
            arr = np.frombuffer(chunk, dtype=_ST_DTYPES[dt_str]).reshape(shape).copy()
        tensors[name] = arr
    return tensors


# ---------------------------------------------------------------------------
# `.mkbin` Writer
# ---------------------------------------------------------------------------

def align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def write_mkbin(
    out_path: Path,
    *,
    vocab_size: int,
    n_layers: int,
    d_res: int,
    d_attn: int,
    n_heads: int,
    n_kv_heads: int,
    d_ff: int,
    tile_n: int,
    conv_kernel_size: int,
    max_seq_len: int,
    emb_bits: int,
    emb_group_size: int,
    eot_id: int,
    rope_theta: float,
    tensors_in_order: list[np.ndarray],
) -> int:
    assert len(tensors_in_order) == 17, f"Expected 17 tensors, got {len(tensors_in_order)}"

    # Ensure little-endian contiguous raw bytes
    blobs = [np.ascontiguousarray(t).tobytes(order="C") for t in tensors_in_order]

    cursor = HEADER_SIZE
    spans: list[Tuple[int, int]] = []
    for blob in blobs:
        cursor = align_up(cursor, TENSOR_ALIGN)
        spans.append((cursor, len(blob)))
        cursor += len(blob)

    payload_end = cursor
    total_bytes = align_up(payload_end, PAGE_ALIGN)

    header = bytearray(HEADER_SIZE)
    header[0:8] = MAGIC
    rope_bits = struct.unpack("<I", struct.pack("<f", float(rope_theta)))[0]
    struct.pack_into(
        "<18IQQ",
        header,
        8,
        FORMAT_VERSION,
        0x3,  # flags: bit0=tok_lens present, bit1=exp_13 coalesced layout
        vocab_size,
        n_layers,
        d_res,
        d_attn,
        n_heads,
        n_kv_heads,
        d_ff,
        tile_n,
        conv_kernel_size,
        max_seq_len,
        emb_bits,
        emb_group_size,
        eot_id,
        rope_bits,
        len(blobs),
        0,  # reserved0
        payload_end,
        total_bytes,
    )
    for idx, (off, length) in enumerate(spans):
        struct.pack_into("<QQ", header, 96 + idx * 16, off, length)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        written = HEADER_SIZE
        for (off, _), blob in zip(spans, blobs):
            if off > written:
                f.write(b"\x00" * (off - written))
                written = off
            f.write(blob)
            written += len(blob)
        if total_bytes > written:
            f.write(b"\x00" * (total_bytes - written))

    return total_bytes


def pack_from_raw_weights(raw: Dict[str, np.ndarray], cfg: dict, tok_lens: np.ndarray) -> list[np.ndarray]:
    """Pack raw floating-point MonoKernel-2L tensors into the exact 17 `.mkbin` coalesced tensors."""
    d_ff = int(cfg["d_ff"])
    tile_n = int(cfg.get("tile_n", 128))

    emb_w_q, emb_s, emb_b = quantize_emb4_affine(raw["tok_emb.weight"].astype(np.float16), group_size=64)
    emb_wc, emb_sc, emb_bc = pack_emb4_coalesced(emb_w_q, emb_s, emb_b)

    conv_w = np.ascontiguousarray(raw["blocks.0.conv.weight"], dtype=np.float16)
    rn_w = np.ascontiguousarray(
        np.stack([raw["blocks.0.norm.weight"], raw["blocks.1.norm.weight"]], axis=0),
        dtype=np.float16,
    )
    ao_subln_w = np.ascontiguousarray(
        np.stack([raw["blocks.0.attn_subln.weight"], raw["blocks.1.attn_subln.weight"]], axis=0),
        dtype=np.float16,
    )
    ff_subln_w = np.ascontiguousarray(
        np.stack([raw["blocks.0.ffn_subln.weight"], raw["blocks.1.ffn_subln.weight"]], axis=0),
        dtype=np.float16,
    )
    nf_w = np.ascontiguousarray(raw["norm_f.weight"], dtype=np.float16)

    qkv_pcs, qkv_ss, gu_pcs, gu_ss = [], [], [], []
    o_pcs, o_ss, d_pcs, d_ss = [], [], [], []
    for l in range(2):
        p = f"blocks.{l}"
        q_p, q_s = pack_ternary_2bit_u32(raw[f"{p}.q_proj.weight"])
        k_p, k_s = pack_ternary_2bit_u32(raw[f"{p}.k_proj.weight"])
        v_p, v_s = pack_ternary_2bit_u32(raw[f"{p}.v_proj.weight"])
        g_p, g_s = pack_ternary_2bit_u32(raw[f"{p}.gate_proj.weight"])
        u_p, u_s = pack_ternary_2bit_u32(raw[f"{p}.up_proj.weight"])
        o_p, o_s = pack_ternary_2bit_u32(raw[f"{p}.o_proj.weight"])
        d_p, d_s = pack_ternary_2bit_u32(raw[f"{p}.down_proj.weight"])

        qkv_pcs.append(pack_qkv_coalesced(q_p, k_p, v_p))
        qkv_ss.append(np.concatenate([q_s, k_s, v_s], axis=0).astype(np.float16))
        gu_pcs.append(pack_gate_up_coalesced(g_p, u_p))
        gu_ss.append(np.concatenate([g_s, u_s], axis=0).astype(np.float16))
        o_pcs.append(pack_o_proj_split4(o_p))
        o_ss.append(o_s.astype(np.float16))
        d_pcs.append(pack_down_proj_flash(d_p, tile_n=tile_n))
        d_ss.append(d_s.astype(np.float16))

    return [
        emb_wc,
        emb_sc,
        emb_bc,
        conv_w,
        rn_w,
        np.ascontiguousarray(np.stack(qkv_pcs, axis=0), dtype=np.uint32),
        np.ascontiguousarray(np.stack(qkv_ss, axis=0), dtype=np.float16),
        np.ascontiguousarray(np.stack(gu_pcs, axis=0), dtype=np.uint32),
        np.ascontiguousarray(np.stack(gu_ss, axis=0), dtype=np.float16),
        ao_subln_w,
        ff_subln_w,
        np.ascontiguousarray(np.stack(o_pcs, axis=0), dtype=np.uint32),
        np.ascontiguousarray(np.stack(o_ss, axis=0), dtype=np.float16),
        np.ascontiguousarray(np.stack(d_pcs, axis=0), dtype=np.uint32),
        np.ascontiguousarray(np.stack(d_ss, axis=0), dtype=np.float16),
        nf_w,
        np.ascontiguousarray(tok_lens, dtype=np.uint32),
    ]


def generate_synthetic_raw_weights(
    vocab_size: int, d_ff: int, seed: int = 42
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def randn(*shape: int, std: float = 0.08) -> np.ndarray:
        return (rng.standard_normal(shape) * std).astype(np.float32)

    raw: Dict[str, np.ndarray] = {
        "tok_emb.weight": randn(vocab_size, 128, std=0.25),
        "blocks.0.conv.weight": randn(8, 128, std=0.15),
        "norm_f.weight": (1.0 + randn(128, std=0.05)).astype(np.float32),
    }
    for l in range(2):
        p = f"blocks.{l}"
        raw[f"{p}.norm.weight"] = (1.0 + randn(128, std=0.05)).astype(np.float32)
        raw[f"{p}.attn_subln.weight"] = (1.0 + randn(256, std=0.05)).astype(np.float32)
        raw[f"{p}.ffn_subln.weight"] = (1.0 + randn(d_ff, std=0.05)).astype(np.float32)
        raw[f"{p}.q_proj.weight"] = randn(256, 128, std=0.12)
        raw[f"{p}.k_proj.weight"] = randn(128, 128, std=0.12)
        raw[f"{p}.v_proj.weight"] = randn(128, 128, std=0.12)
        raw[f"{p}.o_proj.weight"] = randn(128, 256, std=0.08)
        raw[f"{p}.gate_proj.weight"] = randn(d_ff, 128, std=0.10)
        raw[f"{p}.up_proj.weight"] = randn(d_ff, 128, std=0.10)
        raw[f"{p}.down_proj.weight"] = randn(128, d_ff, std=0.06)
    return raw


def main() -> None:
    ap = argparse.ArgumentParser(description="Export MonoKernel-2L weights to .mkbin")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="Generate deterministic synthetic .mkbin fixture")
    mode.add_argument("--from-checkpoint", type=Path, help="Export from exp_11/exp_13 checkpoint directory")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .mkbin path")
    ap.add_argument("--vocab-size", type=int, default=16384, help="Vocab size (multiple of 32, synthetic mode)")
    ap.add_argument("--d-ff", type=int, default=2048, help="FFN width (multiple of 128, synthetic mode)")
    ap.add_argument("--max-seq-len", type=int, default=512, help="Max sequence length")
    ap.add_argument("--rope-theta", type=float, default=10000.0, help="RoPE theta base")
    ap.add_argument("--eot-id", type=int, default=0, help="EOT token ID")
    ap.add_argument("--seed", type=int, default=42, help="PRNG seed for synthetic mode")
    args = ap.parse_args()

    if args.synthetic:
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
            "eot_id": args.eot_id,
            "rope_theta": args.rope_theta,
        }
        raw = generate_synthetic_raw_weights(args.vocab_size, args.d_ff, seed=args.seed)
        tok_lens = np.full((args.vocab_size,), 4, dtype=np.uint32)
        tok_lens[args.eot_id] = 0
    else:
        ckpt = args.from_checkpoint
        cfg = json.loads((ckpt / "config.json").read_text())
        raw = load_safetensors_numpy(ckpt / "weights.safetensors")
        v = int(cfg["vocab_size"])
        tok_lens = np.full((v,), 4, dtype=np.uint32)
        eot = int(cfg.get("eot_id", args.eot_id))
        tok_lens[eot] = 0
        cfg["eot_id"] = eot

    packed = pack_from_raw_weights(raw, cfg, tok_lens)
    active_bytes = sum(t.nbytes for t in packed[:-1])
    total_bytes = write_mkbin(
        args.output,
        vocab_size=int(cfg["vocab_size"]),
        n_layers=2,
        d_res=128,
        d_attn=256,
        n_heads=4,
        n_kv_heads=2,
        d_ff=int(cfg["d_ff"]),
        tile_n=int(cfg.get("tile_n", 128)),
        conv_kernel_size=8,
        max_seq_len=int(cfg.get("max_seq_len", 512)),
        emb_bits=4,
        emb_group_size=64,
        eot_id=int(cfg.get("eot_id", 0)),
        rope_theta=float(cfg.get("rope_theta", 10000.0)),
        tensors_in_order=packed,
    )
    print(
        f"Wrote {args.output} ({total_bytes / 1024:.1f} KB page-aligned; "
        f"{active_bytes / 1024:.1f} KB active weights; "
        f"V={cfg['vocab_size']}, d_ff={cfg['d_ff']}, n_tg={4 + int(cfg['d_ff']) // 128})"
    )


if __name__ == "__main__":
    main()
