#!/usr/bin/env python3
"""Whittle WTG GGUF -> a GGUF whose ternary linears are Q2_0 with a prism.hadamard rotation.

The same weights, laid out as Ternary Bonsai 2 lays its out: each linear's ternary weights as Q2_0 codes
(-1, 0, +1 -> 00, 01, 10) with an fp16 scale per 64 inputs, and the input rotation that Whittle was
trained with (signs, then a normalized 512-block Walsh-Hadamard transform) written as prism.hadamard
metadata, which the fork's graph applies to each listed weight's input before a stock Q2_0 matmul.

A WTG block holds, per 512 inputs of a row: the row scale g, a level L per 128, and (P, N) masks per 32
(bit j of P where T = +1, of N where T = -1). So W = g * L * T, and each 64-input Q2_0 block takes
d = fp16(L * g): exact up to fp16's rounding of the product (relative 2^-11 at most).

Not converted (they stay WTG / WTG_E, on the fork's own paths): the head's plane, the MTP layer (it
loads only with the MTP head, and its eh_proj input is a concat) and the embedding.

The activations reach the Q2_0 matmul in float: Whittle's 8-bit code of the rotated input is not applied
here (see --help: this is the float-activation variant).

  whittle_wtg_to_q2_0.py whittle-9b-WTG.gguf whittle-9b-Q2_0.gguf
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))
import gguf  # noqa: E402

# The trainer's 512 signs: torch.randint(0, 2, (512,), generator=manual_seed(2)) * 2 - 1, bit j of word i
# set where sign 32 i + j is -1 (ggml_wtg_signs in ggml/src/ggml-quants.c).
WTG_SIGNS = [0x8e3c0559, 0x707f878d, 0x7febc391, 0x9d5c26dd, 0x99428781, 0x71cc4337, 0x500d2165, 0xbc5887e1,
             0x1eae4c07, 0x2fe2a364, 0x94287e90, 0xa4e664f9, 0x563e00db, 0xde78c38b, 0xe2af2d64, 0x519da441]
BLOCK = 512
KEEP = ("output_plane.weight",)  # read through the WTG input path in build_whittle_head
WTG_DT = np.dtype([("g", "<f4"), ("l", "u1", (4,)), ("pn", "<u4", (32,))])
Q2_DT = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])


def signs512() -> np.ndarray:
    w = np.array(WTG_SIGNS, dtype=np.uint32)
    bits = (w[:, None] >> np.arange(32, dtype=np.uint32)) & 1
    return np.where(bits.reshape(-1) == 1, -1, 1).astype(np.int32)


def foldable(name: str) -> bool:
    if name == "output.weight":
        return True
    kinds = ("attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output", "ffn_gate", "ffn_up",
             "ffn_down", "ssm_out")
    parts = name.split(".")
    return len(parts) == 4 and parts[0] == "blk" and parts[1].isdigit() and parts[2] in kinds and parts[3] == "weight"


def wtg_to_q2_0(raw: np.ndarray, n_rows: int, k: int, chunk: int = 4096) -> np.ndarray:
    nb = k // BLOCK
    blocks = raw.view(WTG_DT).reshape(n_rows, nb)
    out = np.empty((n_rows, k // 64), dtype=Q2_DT)
    shifts = np.arange(32, dtype=np.uint32)
    for r0 in range(0, n_rows, chunk):
        b = blocks[r0:r0 + chunk]
        rows = b.shape[0]
        p = b["pn"][..., 0::2]  # [rows, nb, 16]: +1 masks per 32 inputs
        n = b["pn"][..., 1::2]  # -1 masks
        pb = ((p[..., None] >> shifts) & 1).astype(np.int8)
        nbits = ((n[..., None] >> shifts) & 1).astype(np.int8)
        t = (pb - nbits).reshape(rows, nb, BLOCK)  # ternary, input order within the block
        codes = (t + 1).astype(np.uint8).reshape(rows, k // 64, 16, 4)  # 4 codes a byte, low bits first
        qs = codes[..., 0] | (codes[..., 1] << 2) | (codes[..., 2] << 4) | (codes[..., 3] << 6)
        # d per 64 inputs: the 128-group's level times the row scale
        lvl = b["l"].astype(np.float32).reshape(rows, nb * 4)          # per 128 inputs
        d = np.repeat(lvl, 2, axis=1) * b["g"][:, :1]                   # per 64 inputs
        o = out[r0:r0 + rows]
        o["d"] = d.astype(np.float16)
        o["qs"] = qs
    return out.view(np.uint8).reshape(n_rows, (k // 64) * Q2_DT.itemsize)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--only", help="convert only the linears whose name matches this regex (a debugging aid)")
    a = ap.parse_args()
    r = gguf.GGUFReader(a.src)
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    w = gguf.GGUFWriter(a.dst, arch)

    # the trunk's layers only: the MTP layer's tensors (blk.{block_count}.*) load with the MTP head, not
    # always, and a prism.hadamard name must always resolve; the MTP layer stays WTG
    mtp_layers = {t.name.split(".")[1] for t in r.tensors if ".nextn." in t.name}
    trunk = lambda n: n == "output.weight" or n.split(".")[1] not in mtp_layers
    conv = [t for t in r.tensors if t.tensor_type == gguf.GGMLQuantizationType.WTG and t.name not in KEEP
            and foldable(t.name) and trunk(t.name) and (not a.only or re.search(a.only, t.name))]
    names = [t.name for t in conv]
    widths = sorted({int(t.shape[0]) for t in conv})
    s = signs512()
    sign_values = np.concatenate([np.tile(s, wd // BLOCK) for wd in widths]).tolist()

    for field in r.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        val = field.contents()
        if field.name == "general.file_type":
            val = int(gguf.LlamaFileType.MOSTLY_Q2_0)
        w.add_key_value(field.name, val, vt, sub_type=st)
    T = gguf.GGUFValueType
    w.add_key_value("prism.hadamard.version", 1, T.UINT32)
    w.add_key_value("prism.hadamard.tied_output", False, T.BOOL)
    w.add_key_value("prism.hadamard.block_size", BLOCK, T.UINT32)
    w.add_key_value("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard", T.STRING)
    w.add_key_value("prism.hadamard.axis", "input-last-dimension", T.STRING)
    w.add_key_value("prism.hadamard.sign_mode", "explicit", T.STRING)
    w.add_key_value("prism.hadamard.sign_widths", widths, T.ARRAY, sub_type=T.INT32)
    w.add_key_value("prism.hadamard.sign_values", sign_values, T.ARRAY, sub_type=T.INT32)
    w.add_key_value("prism.hadamard.weight_names", names, T.ARRAY, sub_type=T.STRING)
    # ssm_out's input (the DeltaNet's value heads) is in llama.cpp's tiled head order; the rotation was
    # trained on the model's grouped order, so the graph regroups it before rotating (as for Bonsai 2)
    w.add_key_value("prism.hadamard.gdn_v_grouped", True, T.BOOL)

    datas = {}
    for t in r.tensors:
        if t.name in names:
            k, n_rows = int(t.shape[0]), int(t.shape[1])
            q = wtg_to_q2_0(np.asarray(t.data), n_rows, k)
            datas[t.name] = q
            w.add_tensor_info(t.name, q.shape, q.dtype, q.nbytes, gguf.GGMLQuantizationType.Q2_0)
        else:
            w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in r.tensors:
        w.write_tensor_data(datas.pop(t.name) if t.name in datas else t.data, tensor_endianess=r.endianess)
    w.close()
    print(f"converted {len(names)} linears to Q2_0 (input widths {widths}); kept WTG: "
          f"{[t.name for t in r.tensors if t.tensor_type.name.startswith('WTG') and t.name not in names]}")


if __name__ == "__main__":
    main()
