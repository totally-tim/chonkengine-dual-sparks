#!/usr/bin/env python3
"""Weight-space model soup builder and verifier for Mistral 5 Nano MTP overlays.

Blends multiple safetensors MTP overlays (all fine-tuned from the same stock Mistral 5 Nano
initialization) in FP32 with explicit weights, preserves embedded `mtp_id_map` from an
FR-Spec binary or source overlay, and verifies finite values and exact tensor schema.

Usage:
  python3 scripts/soup_mtp_overlays.py \
    --inputs 0.5:exp2.safetensors 0.5:exp4.safetensors \
    --frspec-id-map frspec_32k_v2.bin \
    --out run_j_32k_v3.safetensors
"""

import argparse
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def load_overlay(path: Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.dtype]]:
    tensors: Dict[str, torch.Tensor] = {}
    dtypes: Dict[str, torch.dtype] = {}
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            t = sf.get_tensor(k)
            tensors[k] = t
            dtypes[k] = t.dtype
    return tensors, dtypes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--inputs",
        type=str,
        nargs="+",
        required=True,
        help="weight:path pairs (e.g. 0.5:a.safetensors 0.5:b.safetensors)",
    )
    ap.add_argument("--frspec-id-map", type=str, default="", help="Optional .bin int32 FR-Spec map to embed as mtp_id_map")
    ap.add_argument("--mtp-norm-scale", type=float, default=1.0, help="Optional scalar calibration multiplier on mtp_norm.weight")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    weighted: List[Tuple[float, Path]] = []
    for item in args.inputs:
        w_s, p_s = item.split(":", 1)
        weighted.append((float(w_s), Path(p_s)))

    w_sum = sum(w for w, _ in weighted)
    if abs(w_sum - 1.0) > 1e-4:
        weighted = [(w / w_sum, p) for w, p in weighted]

    loaded = [(w, p, *load_overlay(p)) for w, p in weighted]
    ref_keys = sorted(k for k in loaded[0][2].keys() if k != "mtp_id_map")
    ref_dtypes = loaded[0][3]

    for _, p, td, dt in loaded[1:]:
        keys = sorted(k for k in td.keys() if k != "mtp_id_map")
        if keys != ref_keys:
            raise ValueError(f"Overlay key mismatch in {p}: {set(keys) ^ set(ref_keys)}")
        for k in ref_keys:
            if td[k].shape != loaded[0][2][k].shape:
                raise ValueError(
                    f"Overlay shape mismatch for {k} in {p}: {td[k].shape} vs {loaded[0][2][k].shape}"
                )
            if dt[k] != ref_dtypes[k]:
                raise ValueError(
                    f"Overlay dtype mismatch for {k} in {p}: {dt[k]} vs {ref_dtypes[k]}"
                )

    out_sd: Dict[str, torch.Tensor] = {}
    for k in ref_keys:
        acc = torch.zeros_like(loaded[0][2][k], dtype=torch.float32)
        for w, _, td, _ in loaded:
            acc.add_(td[k].float(), alpha=w)
        if k == "mtp_norm.weight" and abs(args.mtp_norm_scale - 1.0) > 1e-6:
            acc.mul_(args.mtp_norm_scale)
        if not torch.isfinite(acc).all():
            raise ValueError(f"Non-finite values produced for {k}")
        casted = acc.to(ref_dtypes[k]).contiguous()
        if not torch.isfinite(casted).all():
            raise ValueError(f"Non-finite values produced after cast to {ref_dtypes[k]} for {k}")
        out_sd[k] = casted

    if args.frspec_id_map:
        raw = Path(args.frspec_id_map).read_bytes()
        if len(raw) == 0 or (len(raw) % 4) != 0:
            raise ValueError(f"Invalid FR-Spec map size: {len(raw)}")
        ids = struct.unpack(f"<{len(raw) // 4}i", raw)
        out_sd["mtp_id_map"] = torch.tensor(ids, dtype=torch.int32)
    elif "mtp_id_map" in loaded[0][2]:
        out_sd["mtp_id_map"] = loaded[0][2]["mtp_id_map"].to(torch.int32).contiguous()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(out_path))
    print(
        f"[soup_mtp_overlays] Wrote {out_path} ({len(out_sd)} tensors, "
        f"{out_path.stat().st_size / 1e6:.1f} MB) from "
        + ", ".join(f"{w:.3f}*{p.name}" for w, p in weighted)
    )


if __name__ == "__main__":
    main()
