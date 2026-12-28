#!/usr/bin/env python3
"""Head-to-head offline evaluator for Mistral 5 Nano MTP overlays.

Measures exact runtime metrics matching chonkengine-dual-sparks:
  - TP=2 K-sharded NVFP4 QAT on mtp_layers.0 dense weights + NVFP4 FR-Spec 32K draft head.
  - Greedy T=0.0 chain acceptance (d=0..D-1, E_tok_d2/d3/d4) + sharp=1.0 top1/top2 calibration.
  - Exact runtime T=1.0 Top-32 + min_p=0.005 Leviathan acceptance across draft_sharp sweep
    (1.0, 1.15, 1.3, 1.5, 1.75) against BOTH exact runtime min_p=0.005 target p_t AND raw top64 p_t.
  - Exact Leviathan loss decomposition at runtime default draft_sharp=1.5:
      (1) outside FR-Spec shortlist (ceiling),
      (2) in shortlist but rank > 32,
      (3) in Top-32 but pruned by min_p=0.005,
      (4) surviving Top-32 mismatch (over-confident top1 vs rank/calibration error).
"""

import argparse
import json
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_eagle3_mtp import (
    CLS_NAMES,
    Mistral5Eagle3Mtp,
    apply_overlay_into_model,
    build_prompt_aware_chunks,
    dequant_mxfp8_block32,
    load_checkpoint_into_model,
    load_eag_file,
    nvfp4_ste_weight,
)

SHARP_GRID = (1.0, 1.15, 1.3, 1.5, 1.75)
BENCH_M5_DOMAINS = ("prose", "codegen", "edit", "review", "infra", "math", "tool")
CONCM_B8_DOMAINS = ("prose", "german", "french", "math", "codegen", "infra", "review")


def _load_id_map(path: Path, vocab_size: int, device: torch.device) -> torch.Tensor:
    raw = path.read_bytes()
    ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
    if len(ids) == 0 or max(ids) >= vocab_size or min(ids) < 0:
        raise ValueError(f"Invalid id map {path}")
    return torch.tensor(ids, dtype=torch.long, device=device)


def _expected_lev(rates: Sequence[float], d_cap: int) -> float:
    acc = 1.0
    prod = 1.0
    for r in rates[:d_cap]:
        prod *= r
        acc += prod
    return round(acc, 4)


@torch.no_grad()
def evaluate_overlay_detailed(
    model: Mistral5Eagle3Mtp,
    eval_samples,
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    frspec_ids: torch.Tensor,
    device: torch.device,
    max_depth: int = 4,
    t_chunk: int = 1024,
    ctx_prefix: int = 512,
    tp2_qat: bool = True,
    nvfp4_draft_head: bool = True,
    no_eagle3: bool = True,
    min_p: float = 0.005,
    sharp_grid: Sequence[float] = SHARP_GRID,
    *,
    use_46: bool = True,
) -> Dict[str, object]:
    model.eval()
    model.cache_qat_weights(use_46=use_46, tp2_shard=tp2_qat)

    fr_head = lm_head_w.index_select(0, frspec_ids)
    if nvfp4_draft_head:
        fr_head = nvfp4_ste_weight(fr_head, use_46=use_46).detach()
    fr_inv = torch.full((lm_head_w.shape[0],), -1, dtype=torch.long, device=device)
    fr_inv[frspec_ids] = torch.arange(frspec_ids.shape[0], dtype=torch.long, device=device)

    eval_chunks = build_prompt_aware_chunks(
        eval_samples, t_chunk=t_chunk, ctx_prefix=ctx_prefix, ttt_steps=max_depth
    )

    # Per-domain accumulators
    by_cls: Dict[str, dict] = {}

    def _get_cls(cname: str) -> dict:
        if cname not in by_cls:
            by_cls[cname] = {
                "greedy_hits": [0] * max_depth,
                "positions": [0] * max_depth,
                "kl_fr": [0.0] * max_depth,
                "top1_prob_s10": [0.0] * max_depth,
                "tree4_trig_s10": [0.0] * max_depth,
                "lev_raw": {s: [0.0] * max_depth for s in sharp_grid},
                "lev_minp": {s: [0.0] * max_depth for s in sharp_grid},
                # Loss decomposition at sharp=1.5 against exact runtime min_p target
                "loss_oob_fr": [0.0] * max_depth,
                "loss_oob_top32": [0.0] * max_depth,
                "loss_pruned_minp": [0.0] * max_depth,
                "loss_surv_mismatch": [0.0] * max_depth,
                "q0_gt_p0_frac": [0.0] * max_depth,
                "q0_minus_p0": [0.0] * max_depth,
            }
        return by_cls[cname]

    try:
        for si, w0, w1, score_rel in eval_chunks:
            smp = eval_samples[si]
            cname = CLS_NAMES.get(smp.cls_id, f"cls{smp.cls_id}")
            st = _get_cls(cname)

            L = w1 - w0
            n_pos = L - score_rel - max_depth - 1
            if n_pos <= 0:
                continue

            taps = [
                dequant_mxfp8_block32(smp.taps_codes[i][w0:w1].to(device), smp.taps_scales[i][w0:w1].to(device))
                for i in range(3)
            ]
            h_fin = dequant_mxfp8_block32(smp.taps_codes[3][w0:w1].to(device), smp.taps_scales[3][w0:w1].to(device))
            ntoks = smp.next_tokens[w0:w1].to(device)
            t_top0 = smp.top_ids[w0:w1, 0].to(device)
            t_ids = smp.top_ids[w0:w1].to(device)
            t_p16 = smp.top_p16[w0:w1].to(device)

            h_fused = h_fin if no_eagle3 else model.fuse_taps(taps, h_fin, qat=True, use_46=use_46)
            T0 = L - 1
            h_out0, kv0 = model.forward_step_hass(
                F.embedding(ntoks[:T0].clamp(min=0), embed_w),
                h_fused[:T0],
                qat=True,
                use_46=use_46,
                tp2_qat=tp2_qat,
            )

            alive = torch.ones(n_pos, dtype=torch.bool, device=device)
            chain_kvs_g = []
            chain_kvs_t = []
            cur_h_g = h_out0[score_rel:T0]
            cur_h_t = h_out0[score_rel:T0]

            for k in range(max_depth):
                if k == 0:
                    h_eval_g = cur_h_g[:n_pos]
                    h_eval_t = cur_h_t[:n_pos]
                else:
                    Q_k = L - score_rel - k - 1
                    inp_g = F.embedding(t_top0[score_rel + k : score_rel + k + Q_k].clamp(min=0), embed_w)
                    h_out_g, kv_g = model.forward_step_hass(
                        inp_g, cur_h_g[:Q_k], prefix_kv=kv0, chain_kvs=chain_kvs_g,
                        q_offset=score_rel, qat=True, use_46=use_46, tp2_qat=tp2_qat,
                    )
                    chain_kvs_g.append(kv_g)
                    cur_h_g = h_out_g
                    h_eval_g = h_out_g[:n_pos]

                    inp_t = F.embedding(ntoks[score_rel + k : score_rel + k + Q_k].clamp(min=0), embed_w)
                    h_out_t, kv_t = model.forward_step_hass(
                        inp_t, cur_h_t[:Q_k], prefix_kv=kv0, chain_kvs=chain_kvs_t,
                        q_offset=score_rel, qat=True, use_46=use_46, tp2_qat=tp2_qat,
                    )
                    chain_kvs_t.append(kv_t)
                    cur_h_t = h_out_t
                    h_eval_t = h_out_t[:n_pos]

                tgt_top0 = t_top0[score_rel + k + 1 : score_rel + k + 1 + n_pos]
                tgt_ids_k = t_ids[score_rel + k + 1 : score_rel + k + 1 + n_pos]
                tgt_p16_k = t_p16[score_rel + k + 1 : score_rel + k + 1 + n_pos]

                # Greedy chain
                lg_g = F.linear(h_eval_g, fr_head).float()
                tk_g_v, tk_g_i = torch.topk(lg_g, 32, dim=-1)
                preds = frspec_ids[tk_g_i[:, 0]]
                hit = (preds == tgt_top0) & alive
                st["greedy_hits"][k] += int(hit.sum().item())
                st["positions"][k] += n_pos
                alive = hit

                # Greedy sharp=1.0 top1/top2 calibration stats (drives Tree-4 / early-exit!)
                p_g10 = torch.softmax(tk_g_v, dim=-1)
                st["top1_prob_s10"][k] += float(p_g10[:, 0].sum().item())
                st["tree4_trig_s10"][k] += float(((p_g10[:, 1] >= 0.16) & (p_g10[:, 0] < 0.80)).float().sum().item())

                # Stochastic T=1.0 evaluation
                lg_t = lg_g if k == 0 else F.linear(h_eval_t, fr_head).float()
                pt_raw = tgt_p16_k.float().clamp(min=0.0)
                pt_raw = pt_raw / pt_raw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                # Exact runtime target distribution with min_p=0.005
                pt_mp = torch.where(pt_raw >= min_p * pt_raw[:, :1], pt_raw, torch.zeros_like(pt_raw))
                pt_mp = pt_mp / pt_mp.sum(dim=-1, keepdim=True).clamp(min=1e-12)

                # Shortlist KL (over 32K)
                mapped = fr_inv[tgt_ids_k]
                in_fr = mapped >= 0
                safe_m = mapped.clamp(min=0)
                pt_in = torch.where(in_fr, pt_raw, torch.zeros_like(pt_raw))
                pt_in_s = pt_in.sum(dim=-1, keepdim=True)
                pt_in_n = pt_in / pt_in_s.clamp(min=1e-12)
                log_p_fr = lg_t - torch.logsumexp(lg_t, dim=-1, keepdim=True)
                sel_lp = log_p_fr.gather(1, safe_m)
                kl_rows = (pt_in_n * (torch.log(pt_in_n.clamp(min=1e-12)) - sel_lp)).sum(dim=-1)
                st["kl_fr"][k] += float((kl_rows * (pt_in_s.squeeze(-1) > 1e-6).float()).sum().item())

                tk_v, tk_i = torch.topk(lg_t, 32, dim=-1)
                tk_gid = frspec_ids[tk_i]

                for r0 in range(0, n_pos, 128):
                    r1 = min(n_pos, r0 + 128)
                    eq = tk_gid[r0:r1].unsqueeze(2) == tgt_ids_k[r0:r1].unsqueeze(1)  # [B, 32, 64]
                    p_raw_on_d = (eq.float() * pt_raw[r0:r1].unsqueeze(1)).sum(dim=2)  # [B, 32]
                    p_mp_on_d = (eq.float() * pt_mp[r0:r1].unsqueeze(1)).sum(dim=2)    # [B, 32]
                    v_b = tk_v[r0:r1]

                    for s in sharp_grid:
                        q = torch.softmax((v_b - v_b[:, :1]) * s, dim=-1)
                        keep = q >= (min_p * q[:, :1])
                        keep[:, 0] = True
                        q = torch.where(keep, q, torch.zeros_like(q))
                        q = q / q.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                        st["lev_raw"][s][k] += float(torch.minimum(p_raw_on_d, q).sum().item())
                        st["lev_minp"][s][k] += float(torch.minimum(p_mp_on_d, q).sum().item())

                        if abs(s - 1.5) < 1e-6:
                            pt_mp_b = pt_mp[r0:r1]
                            in_fr_b = in_fr[r0:r1]
                            mass_in_fr = torch.where(in_fr_b, pt_mp_b, torch.zeros_like(pt_mp_b)).sum(dim=-1)
                            mass_in_top32 = p_mp_on_d.sum(dim=-1)
                            mass_in_surv = torch.where(keep, p_mp_on_d, torch.zeros_like(p_mp_on_d)).sum(dim=-1)
                            acc_surv = torch.minimum(p_mp_on_d, q).sum(dim=-1)
                            st["loss_oob_fr"][k] += float((1.0 - mass_in_fr).clamp(min=0.0).sum().item())
                            st["loss_oob_top32"][k] += float((mass_in_fr - mass_in_top32).clamp(min=0.0).sum().item())
                            st["loss_pruned_minp"][k] += float((mass_in_top32 - mass_in_surv).clamp(min=0.0).sum().item())
                            st["loss_surv_mismatch"][k] += float((mass_in_surv - acc_surv).clamp(min=0.0).sum().item())
                            # Over-confidence diagnostic on top-1 draft token
                            st["q0_gt_p0_frac"][k] += float((q[:, 0] > p_mp_on_d[:, 0]).float().sum().item())
                            st["q0_minus_p0"][k] += float((q[:, 0] - p_mp_on_d[:, 0]).sum().item())
    finally:
        model.clear_qat_cache()

    def _pack_cls(st: dict) -> dict:
        pos = [max(p, 1) for p in st["positions"]]
        g_rates = [round(st["greedy_hits"][d] / pos[d], 4) for d in range(max_depth)]
        out = {
            "positions": st["positions"][0],
            "greedy_p_ge_k": g_rates,
            "E_tok_d2": round(1.0 + sum(g_rates[:2]), 4),
            "E_tok_d3": round(1.0 + sum(g_rates[:3]), 4),
            "E_tok_d4": round(1.0 + sum(g_rates[:4]), 4),
            "kl_fr": [round(st["kl_fr"][d] / pos[d], 4) for d in range(max_depth)],
            "top1_prob_s10_d0": round(st["top1_prob_s10"][0] / pos[0], 4),
            "tree4_trig_s10_d0": round(st["tree4_trig_s10"][0] / pos[0], 4),
            "sharp_sweep_minp": {},
            "sharp_sweep_raw": {},
            "decomp_s15_d0_d1": {},
        }
        for s in sharp_grid:
            rm = [round(st["lev_minp"][s][d] / pos[d], 4) for d in range(max_depth)]
            rr = [round(st["lev_raw"][s][d] / pos[d], 4) for d in range(max_depth)]
            sk = f"{s:.2f}"
            out["sharp_sweep_minp"][sk] = {
                "by_d": rm,
                "E_d1": _expected_lev(rm, 1),
                "E_d2": _expected_lev(rm, 2),
                "E_d3": _expected_lev(rm, 3),
                "E_d4": _expected_lev(rm, 4),
            }
            out["sharp_sweep_raw"][sk] = {
                "by_d": rr,
                "E_d2": _expected_lev(rr, 2),
                "E_d3": _expected_lev(rr, 3),
            }
        for d in range(min(2, max_depth)):
            out["decomp_s15_d0_d1"][f"d{d}"] = {
                "oob_fr": round(st["loss_oob_fr"][d] / pos[d], 4),
                "oob_top32": round(st["loss_oob_top32"][d] / pos[d], 4),
                "pruned_minp": round(st["loss_pruned_minp"][d] / pos[d], 4),
                "surv_mismatch": round(st["loss_surv_mismatch"][d] / pos[d], 4),
                "q0_gt_p0_frac": round(st["q0_gt_p0_frac"][d] / pos[d], 4),
                "q0_minus_p0": round(st["q0_minus_p0"][d] / pos[d], 4),
            }
        return out

    # Overall micro aggregate
    tot = _get_cls("__tmp_tot__")
    del by_cls["__tmp_tot__"]
    for cname, st in by_cls.items():
        for d in range(max_depth):
            tot["greedy_hits"][d] += st["greedy_hits"][d]
            tot["positions"][d] += st["positions"][d]
            tot["kl_fr"][d] += st["kl_fr"][d]
            tot["top1_prob_s10"][d] += st["top1_prob_s10"][d]
            tot["tree4_trig_s10"][d] += st["tree4_trig_s10"][d]
            tot["loss_oob_fr"][d] += st["loss_oob_fr"][d]
            tot["loss_oob_top32"][d] += st["loss_oob_top32"][d]
            tot["loss_pruned_minp"][d] += st["loss_pruned_minp"][d]
            tot["loss_surv_mismatch"][d] += st["loss_surv_mismatch"][d]
            tot["q0_gt_p0_frac"][d] += st["q0_gt_p0_frac"][d]
            tot["q0_minus_p0"][d] += st["q0_minus_p0"][d]
            for s in sharp_grid:
                tot["lev_raw"][s][d] += st["lev_raw"][s][d]
                tot["lev_minp"][s][d] += st["lev_minp"][s][d]

    res = {cname: _pack_cls(st) for cname, st in sorted(by_cls.items())}
    if tot["positions"][0] <= 0:
        raise ValueError(
            "evaluate_overlay_detailed: zero scored positions (all eval samples filtered or too short)"
        )
    res["_overall"] = _pack_cls(tot)

    # Macro averages matching live benchmarks
    def _macro(domains: Sequence[str]) -> dict:
        avail = [res[d] for d in domains if d in res]
        if not avail:
            return {}
        out_m = {
            "domains": [d for d in domains if d in res],
            "E_tok_d3": round(sum(x["E_tok_d3"] for x in avail) / len(avail), 4),
            "E_tok_d4": round(sum(x["E_tok_d4"] for x in avail) / len(avail), 4),
            "sharp_sweep_minp": {},
        }
        for s in sharp_grid:
            sk = f"{s:.2f}"
            out_m["sharp_sweep_minp"][sk] = {
                "E_d1": round(sum(x["sharp_sweep_minp"][sk]["E_d1"] for x in avail) / len(avail), 4),
                "E_d2": round(sum(x["sharp_sweep_minp"][sk]["E_d2"] for x in avail) / len(avail), 4),
                "E_d3": round(sum(x["sharp_sweep_minp"][sk]["E_d3"] for x in avail) / len(avail), 4),
            }
        return out_m

    res["_macro_bench_m5"] = _macro(BENCH_M5_DOMAINS)
    res["_macro_concm_b8"] = _macro(CONCM_B8_DOMAINS)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--eval-eag", type=str, required=True)
    ap.add_argument("--frspec-id-map", type=str, required=True)
    ap.add_argument("--overlays", type=str, nargs="*", default=[], help="name=path pairs (use stock= for stock)")
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument(
        "--no-use-46",
        action="store_true",
        help="Disable FourOverSix NVFP4 QAT (runtime defaults to CHONKENGINE_NVFP4_46=1)",
    )
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Mistral5Eagle3Mtp().to(device)
    embed_w, lm_head_w = load_checkpoint_into_model(model, Path(args.model_dir), device)
    stock_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    frspec_ids = _load_id_map(Path(args.frspec_id_map), int(lm_head_w.shape[0]), device)
    eval_samples = load_eag_file(Path(args.eval_eag))

    targets = args.overlays if args.overlays else ["stock="]
    all_results = {}
    for spec in targets:
        if "=" in spec:
            name, path_s = spec.split("=", 1)
        else:
            name, path_s = Path(spec).stem, spec
        model.load_state_dict(stock_sd)
        if path_s:
            apply_overlay_into_model(model, Path(path_s), device)
        t0 = time.time()
        ev = evaluate_overlay_detailed(
            model, eval_samples, embed_w, lm_head_w, frspec_ids, device,
            max_depth=args.max_depth, tp2_qat=True, nvfp4_draft_head=True,
            use_46=not args.no_use_46, no_eagle3=True,
        )
        all_results[name] = ev
        ov = ev["_overall"]
        b8 = ev["_macro_concm_b8"]
        print(f"\n=== {name} ({time.time() - t0:.1f}s) ===", flush=True)
        print(
            f"  OVERALL: E_tok_d3={ov['E_tok_d3']:.4f} E_tok_d4={ov['E_tok_d4']:.4f} "
            f"top1_s10={ov['top1_prob_s10_d0']:.4f} tree4_s10={ov['tree4_trig_s10_d0']:.4f}",
            flush=True,
        )
        for s in SHARP_GRID:
            sk = f"{s:.2f}"
            sm = ov["sharp_sweep_minp"][sk]
            b8_str = ""
            if b8 and "sharp_sweep_minp" in b8 and sk in b8["sharp_sweep_minp"]:
                sb = b8["sharp_sweep_minp"][sk]
                b8_str = f" | B8_macro E_d2={sb['E_d2']:.4f} E_d3={sb['E_d3']:.4f}"
            print(
                f"  sharp={sk}: ALL(minp) d0..d3={sm['by_d']} E_d2={sm['E_d2']:.4f} E_d3={sm['E_d3']:.4f}"
                + b8_str,
                flush=True,
            )
        print(f"  DECOMP(s=1.5): {json.dumps(ov['decomp_s15_d0_d1'])}", flush=True)
        print(
            f"  DOMAINS(s=1.5 minp E_d2 / E_d3 / greedy E_tok_d3): "
            + ", ".join(
                f"{d}={ev[d]['sharp_sweep_minp']['1.50']['E_d2']:.3f}/{ev[d]['sharp_sweep_minp']['1.50']['E_d3']:.3f}/{ev[d]['E_tok_d3']:.3f}"
                for d in ("prose", "german", "french", "review", "infra", "math", "codegen", "edit", "tool")
                if d in ev
            ),
            flush=True,
        )

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(all_results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
