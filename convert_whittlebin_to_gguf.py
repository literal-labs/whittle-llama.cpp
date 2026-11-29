#!/usr/bin/env python3
"""Convert a Whittle ternary-grouped ``.whittlebin`` (a ternary Qwen3.5) into a GGUF this fork runs.

    python convert_whittlebin_to_gguf.py model.whittlebin --hf-dir <Qwen3.5 dir> --outfile whittle-9b-WTG2_0.gguf

``--hf-dir`` holds the model's ``config.json``, ``tokenizer.json`` and ``tokenizer_config.json``: the
checkpoint's own, or the base model's (Qwen/Qwen3.5-9B for a 9B), whose tokenizer it shares. The
hyperparameters and vocabulary are written exactly as ``convert_hf_to_gguf.py`` writes them for
Qwen3.5; the weights come from the whittlebin, bit for bit:

- each ternary-grouped linear (``<name>.pn`` (P, N) masks, ``.levels``, ``.wscale``) becomes a ``WTG2_0``
  tensor: blocks of 512 inputs, each ``[row scale f32][4 levels u8][16 (P, N) u32 pairs]``;
- the head's plane becomes ``output_plane.weight`` (WTG2_0) and ``output_plane_rows`` (I64);
- the ternary embedding (``token_embd.pn``, ``.gscale``) becomes a ``WTG_E`` table (a lookup rotates it
  back), or a dense ``token_embd.weight`` stays BF16;
- the norms are already ``1 + w`` in the whittlebin, as llama.cpp's Qwen3.5 expects;
- the linear-attention V heads are reordered from grouped to tiled, as for any Qwen3.5, except the
  input columns of ``ssm_out``: its 512-blocks are rotated in the grouped order, so the graph puts the
  activation back in that order instead.

The block rotation (signs and scale) is fixed by the format; the converter checks the whittlebin's.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import struct
import sys
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

if 'NO_LOCAL_GGUF' not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent / 'gguf-py'))
import gguf

from conversion.qwen import Qwen3_5TextModel

logger = logging.getLogger("whittlebin-to-gguf")

MAGIC = b"WHITLBIN"
BLOCK = 512
# the block rotation's signs (bit j of word i set where sign 32 i + j is -1), as ggml_wtg_signs
SIGNS = (0x8e3c0559, 0x707f878d, 0x7febc391, 0x9d5c26dd, 0x99428781, 0x71cc4337, 0x500d2165, 0xbc5887e1,
         0x1eae4c07, 0x2fe2a364, 0x94287e90, 0xa4e664f9, 0x563e00db, 0xde78c38b, 0xe2af2d64, 0x519da441)
SCALE = 0.044189453125  # bf16(1/sqrt(512))
# Qwen3.5's model card, thinking mode (what every Whittle eval samples with), as general.sampling.*
# metadata. Its presence penalty (1.5) has no GGUF key: the README says to pass it.
CARD_SAMPLING = {"sampling_temp": 1.0, "sampling_top_p": 0.95, "sampling_top_k": 20, "sampling_min_p": 0.0}


class Whittlebin:
    def __init__(self, path: Path) -> None:
        self.path = path
        with open(path, "rb") as f:
            if f.read(8) != MAGIC:
                raise SystemExit(f"{path}: not a whittlebin")
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        self.config: dict[str, Any] = hdr["config"]
        self.tensors = {t["name"]: t for t in hdr["tensors"]}
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def has(self, name: str) -> bool:
        return name in self.tensors

    def get(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        dt = {"f32": np.float32, "u8": np.uint8, "bf16": np.uint16, "f16": np.float16}[t["dtype"]]
        return self.mm[t["offset"]: t["offset"] + t["nbytes"]].view(dt).reshape(t["shape"])


def wtg_rows(wb: Whittlebin, prefix: str) -> np.ndarray:
    """A ternary-grouped linear as WTG2_0 rows: u8 [N, K/512 * 136]."""
    pn, lv, g = wb.get(f"{prefix}.pn"), wb.get(f"{prefix}.levels"), wb.get(f"{prefix}.wscale")
    n, k = pn.shape[0], pn.shape[1] * 4
    if k % BLOCK or lv.shape != (n, k // 128) or g.shape != (n,):
        raise SystemExit(f"{prefix}: unexpected shapes {pn.shape} {lv.shape} {g.shape}")
    if lv.size and int(lv.max()) > 127:  # the M5 prefill kernel packs the levels as int8
        raise SystemExit(f"{prefix}: level {int(lv.max())} above 127, which WTG2_0's int8 prefill path cannot hold")
    nb = k // BLOCK
    out = np.empty((n, nb, 136), dtype=np.uint8)
    out[:, :, 0:4] = np.ascontiguousarray(g, dtype=np.float32).view(np.uint8).reshape(n, 1, 4)
    out[:, :, 4:8] = lv.reshape(n, nb, 4)
    out[:, :, 8:] = pn.reshape(n, nb, 128)
    return out.reshape(n, nb * 136)


def wtg_e_rows(wb: Whittlebin) -> np.ndarray:
    """The ternary embedding as WTG_E rows: u8 [V, d/512 * 144]."""
    pn, gs = wb.get("token_embd.pn"), wb.get("token_embd.gscale")
    v, d = pn.shape[0], pn.shape[1] * 4
    nb = d // BLOCK
    out = np.empty((v, nb, 144), dtype=np.uint8)
    out[:, :, 0:16] = np.ascontiguousarray(gs, dtype=np.float32).view(np.uint8).reshape(v, nb, 16)
    out[:, :, 16:] = pn.reshape(v, nb, 128)
    return out.reshape(v, nb * 144)


class WhittleQwen35(Qwen3_5TextModel):
    """Qwen3.5's metadata and vocabulary from --hf-dir; the tensors from the whittlebin."""

    model_arch = gguf.MODEL_ARCH.QWEN35
    wb: Whittlebin

    def set_type(self) -> None:
        """Also the moment the metadata is loaded and not yet written: the GGUF keeps its name, size and
        sampling, and nothing else --hf-dir's folder suggests. Where --hf-dir has no
        generation_config.json (an MLX folder, a base model's), the sampling defaults are the
        model card's thinking-mode ones, so llama.cpp does not fall back to its own (temperature 0.8,
        top-k 40) for a model that loops when sampled that way. A generation_config.json that names
        a field still wins."""
        super().set_type()
        # Only the name, the size and the sampling: gguf.Metadata.load also guesses a basename, finetune,
        # version, tags, licence and base models from --hf-dir's README and folder name, which for the MLX
        # folder the README names wrote general.finetune "mlx" and a size label of the folder's "9B".
        loaded = self.metadata
        total, shared, expert, count = self.gguf_writer.get_total_parameter_count()
        self.metadata = gguf.Metadata(name=self.model_name or loaded.name,
                                      size_label=gguf.size_label(total, shared, expert, count) if total > 0 else None)
        for field, value in CARD_SAMPLING.items():
            got = getattr(loaded, field)
            setattr(self.metadata, field, value if got is None else got)

    def index_tensors(self, remote_hf_model_id: str | None = None) -> dict[str, Callable[[], Any]]:
        hparams = {**self.hparams, **self.hparams.get("text_config", {})}
        type(self)._original_block_count = hparams["num_hidden_layers"]
        type(self).opt_num_mtp_layers = 0
        return {}

    def get_tensors(self) -> Iterator[tuple[str, Any]]:
        return iter(())

    def _v_perm(self, head_dim: int) -> np.ndarray:
        """Row order that takes V heads from grouped (by K head) to tiled, as _reorder_v_heads."""
        nk, nv = self.hparams["linear_num_key_heads"], self.hparams["linear_num_value_heads"]
        return np.arange(nv * head_dim).reshape(nk, nv // nk, head_dim).transpose(1, 0, 2).reshape(-1)

    def prepare_tensors(self) -> None:
        wb, h = self.wb, self.hparams
        cfg = wb.config
        if cfg.get("quant") != "ternary-grouped":
            raise SystemExit(f"{wb.path}: quant {cfg.get('quant')!r}, expected 'ternary-grouped'")
        for a, b in (("n_layer", "num_hidden_layers"), ("n_embd", "hidden_size"), ("n_vocab", "vocab_size"),
                     ("n_ff", "intermediate_size"), ("head_dim", "head_dim"),
                     ("linear_num_key_heads", "linear_num_key_heads"), ("linear_num_value_heads", "linear_num_value_heads")):
            if cfg[a] != h[b]:
                raise SystemExit(f"--hf-dir does not describe this model: whittlebin {a} = {cfg[a]}, config {b} = {h[b]}")
        signs = wb.get("rot.signs")
        want = np.array([-1.0 if (SIGNS[i >> 5] >> (i & 31)) & 1 else 1.0 for i in range(BLOCK)], dtype=np.float32)
        if not np.array_equal(signs, want) or float(wb.get("rot.scale")[0]) != SCALE:
            raise SystemExit("the whittlebin's block rotation is not the one WTG2_0 is defined with")

        W = gguf.GGMLQuantizationType
        names = gguf.TENSOR_NAMES
        T = gguf.MODEL_TENSOR
        nk, nv = h["linear_num_key_heads"], h["linear_num_value_heads"]
        hk, hv = h["linear_key_head_dim"], h["linear_value_head_dim"]
        reorder = nk != nv

        def add(name: str, arr: np.ndarray, qtype: gguf.GGMLQuantizationType) -> None:
            self.gguf_writer.add_tensor(name, np.ascontiguousarray(arr), raw_dtype=qtype)

        def add_f32(name: str, arr: np.ndarray) -> None:
            add(name, np.asarray(arr, dtype=np.float32), W.F32)

        def lin(name: str, prefix: str, rows: np.ndarray | None = None) -> None:
            r = wtg_rows(wb, prefix)
            add(name, r if rows is None else r[rows], W.WTG2_0)

        def tn(t: gguf.MODEL_TENSOR, bid: int | None = None, suffix: str = ".weight") -> str:
            return names[t].format(bid=bid) + suffix

        def block(bid: int, src: str, kind: str) -> None:
            add_f32(tn(T.ATTN_NORM, bid), wb.get(f"{src}.attn_norm.weight"))
            add_f32(tn(T.ATTN_POST_NORM, bid), wb.get(f"{src}.ffn_norm.weight"))
            if kind == "full_attention":
                for t, s in ((T.ATTN_Q, "attn_q"), (T.ATTN_K, "attn_k"), (T.ATTN_V, "attn_v"), (T.ATTN_OUT, "attn_output")):
                    lin(tn(t, bid), f"{src}.{s}")
                add_f32(tn(T.ATTN_Q_NORM, bid), wb.get(f"{src}.attn_q_norm.weight"))
                add_f32(tn(T.ATTN_K_NORM, bid), wb.get(f"{src}.attn_k_norm.weight"))
            else:
                qk = 2 * nk * hk
                vperm = self._v_perm(hv) if reorder else np.arange(nv * hv)
                hperm = self._v_perm(1) if reorder else np.arange(nv)
                lin(tn(T.ATTN_QKV, bid), f"{src}.la_in_qkv", np.concatenate([np.arange(qk), qk + vperm]))
                lin(tn(T.ATTN_GATE, bid), f"{src}.la_in_z", vperm)
                lin(tn(T.SSM_OUT, bid), f"{src}.la_out")  # input columns stay grouped: see the docstring
                add_f32(tn(T.SSM_ALPHA, bid), wb.get(f"{src}.la_in_a.weight")[hperm])
                add_f32(tn(T.SSM_BETA, bid), wb.get(f"{src}.la_in_b.weight")[hperm])
                conv = wb.get(f"{src}.la_conv.weight")  # [conv_dim, kernel]
                add_f32(tn(T.SSM_CONV1D, bid), np.concatenate([conv[:qk], conv[qk:][vperm]]))
                add_f32(tn(T.SSM_A, bid, ""), -np.exp(wb.get(f"{src}.la_A_log").astype(np.float32))[hperm])
                add_f32(tn(T.SSM_DT, bid, ".bias"), wb.get(f"{src}.la_dt_bias")[hperm])
                add_f32(tn(T.SSM_NORM, bid), wb.get(f"{src}.la_norm.weight"))
            for t, s in ((T.FFN_GATE, "ffn_gate"), (T.FFN_UP, "ffn_up"), (T.FFN_DOWN, "ffn_down")):
                lin(tn(t, bid), f"{src}.{s}")

        if wb.has("token_embd.pn"):
            add(tn(T.TOKEN_EMBD), wtg_e_rows(wb), W.WTG_E)
        else:
            add(tn(T.TOKEN_EMBD), wb.get("token_embd.weight"), W.BF16)
        add_f32(tn(T.OUTPUT_NORM), wb.get("output_norm.weight"))
        lin(tn(T.OUTPUT), "output")
        lin(tn(T.OUTPUT_PLANE), "output_plane")
        rows = wb.get("output_plane.rows")
        if rows.min() < 0 or rows.max() >= h["vocab_size"] or not np.all(rows == np.floor(rows)):
            raise SystemExit("output_plane.rows: not vocabulary ids")
        add(tn(T.OUTPUT_PLANE_ROWS, None, ""), rows.astype(np.int64), W.I64)

        for i, kind in enumerate(cfg["layer_types"]):
            block(i, f"blk.{i}", kind)

        n_layer = h["num_hidden_layers"]
        if not self.no_mtp and wb.has("mtp.fc.pn"):
            lin(tn(T.NEXTN_EH_PROJ, n_layer), "mtp.fc")
            add_f32(tn(T.NEXTN_ENORM, n_layer), wb.get("mtp.pre_fc_norm_embedding.weight"))
            add_f32(tn(T.NEXTN_HNORM, n_layer), wb.get("mtp.pre_fc_norm_hidden.weight"))
            add_f32(tn(T.NEXTN_SHARED_HEAD_NORM, n_layer), wb.get("mtp.norm.weight"))
            block(n_layer, "mtp.blk.0", "full_attention")
        elif not self.no_mtp:
            raise SystemExit("the config has an MTP block and the whittlebin has none: pass --no-mtp")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("whittlebin", type=Path)
    ap.add_argument("--hf-dir", type=Path, required=True, help="config.json, tokenizer.json, tokenizer_config.json")
    ap.add_argument("--outfile", type=Path, required=True)
    ap.add_argument("--no-mtp", action="store_true", help="leave out the MTP block")
    ap.add_argument("--name", default="Whittle 9B",
                    help="general.name in the GGUF (default: %(default)s; otherwise it would come from --hf-dir's folder name)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    WhittleQwen35.wb = Whittlebin(args.whittlebin)
    if args.no_mtp:
        WhittleQwen35.no_mtp = True
    model = WhittleQwen35(args.hf_dir, gguf.LlamaFileType.MOSTLY_WTG2_0, args.outfile, eager=True,
                          model_name=args.name)
    model.write()
    logger.info(f"wrote {args.outfile} ({args.outfile.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
