"""
SNOC v4 264차원(8 시공간 밀도 + 256 Conv3 의미 채널 발화율) 스파이킹 라우터 학습 및 오라클/라우팅 CER 정밀 검증기
- 이미 학습 완료된 4개 전문가(print.pt, table.pt, handwriting.pt, exam.pt)를 재학습 없이 그대로 활용
- 표준화(Z-score) 로지스틱 회귀 가중치를 원시 특징 공간(W, b)으로 무손실 폴딩하여 Rust 추가 연산 0 보장
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_spike_jamo import (
    greedy_ctc_decode,
    jamo_ids_to_text,
    levenshtein_distance,
    load_vocab,
)
from pack_snoc_v4 import DOMAINS
from train_snn_moe_domains import (
    ROUTER_FEATURES,
    TIME_STEPS,
    _apply_tail_leak,
    _batches,
    _load_crop,
    _model_config,
    _new_model,
    lif3_router_features,
    read_manifest,
)


def lif3_channel_router_features(spikes: torch.Tensor) -> torch.Tensor:
    """[4, B, C, H, W] -> [B, 8 + C] float32 (기존 8개 시공간 밀도 + C개 채널별 평균 발화율)"""
    base8 = lif3_router_features(spikes)
    _, batch, channels, height, width = spikes.shape
    denom = float(max(1, TIME_STEPS * height * width))
    ch_rates = spikes.sum(dim=(0, 3, 4), dtype=torch.int64).double().div_(denom).float()
    return torch.cat([base8, ch_rates], dim=1)


@torch.no_grad()
def extract_router_features_264(model, domains_split, batch_size: int, device: torch.device, cache: Dict):
    xs, ys, lines_flat = [], [], []
    model.eval()
    for dom_i, dom in enumerate(DOMAINS):
        for batch in _batches(domains_split[dom], batch_size):
            imgs = torch.stack([_load_crop(ln, cache) for ln in batch]).to(device)
            feats = lif3_channel_router_features(model.stem_spikes(imgs)).cpu()
            xs.append(feats)
            ys.extend([dom_i] * len(batch))
            lines_flat.extend((dom_i, ln) for ln in batch)
    return torch.cat(xs, dim=0), torch.tensor(ys, dtype=torch.long), lines_flat


def fit_standardized_channel_router(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    handwriting_margin_bias: float = -0.35,
) -> List[List[float]]:
    """클래스 균형 가중 + Z-score 표준화 다항 로지스틱 회귀 후 원시 공간(4 x (D+1))으로 무손실 폴딩"""
    x = x_train.double().cpu()
    y = y_train.long().cpu()
    n, feat_dim = x.shape

    mu = x.mean(dim=0)
    sigma = x.std(dim=0, unbiased=False).clamp_min(1e-5)
    x_norm = (x - mu) / sigma

    counts = torch.bincount(y, minlength=len(DOMAINS)).double().clamp_min(1.0)
    class_weights = (counts.sum() / (len(DOMAINS) * counts))

    linear = nn.Linear(feat_dim, len(DOMAINS), dtype=torch.double)
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)

    opt = torch.optim.LBFGS(linear.parameters(), lr=0.8, max_iter=250, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = linear(x_norm)
        loss = F.cross_entropy(logits, y, weight=class_weights) + 2e-3 * linear.weight.square().sum()
        loss.backward()
        return loss

    opt.step(closure)

    with torch.no_grad():
        w_folded = linear.weight / sigma.unsqueeze(0)
        b_folded = linear.bias - (w_folded * mu.unsqueeze(0)).sum(dim=1)
        # 인쇄/표/수능 라인이 필기 전문가로 오분류되어 손실되는 현상을 막기 위한 보수적 마진
        b_folded[2] += handwriting_margin_bias

    rows = torch.column_stack((w_folded, b_folded)).float().tolist()
    return rows


def route_with_rows(features: torch.Tensor, rows: List[List[float]]) -> torch.Tensor:
    coef = torch.tensor(rows, dtype=torch.float32, device=features.device).double()
    f64 = features.float().double()
    scores = f64 @ coef[:, :-1].T + coef[:, -1]
    return scores.argmax(dim=1)


@torch.no_grad()
def evaluate_experts_on_val(
    experts: List[nn.Module],
    base_v3: nn.Module,
    val_lines_flat,
    vocab: Dict,
    batch_size: int,
    device: torch.device,
    cache: Dict,
    routed_preds_264: torch.Tensor,
    routed_preds_8: torch.Tensor,
) -> Dict:
    n = len(val_lines_flat)
    edits_v3 = [0] * n
    edits_exp = [[0] * n for _ in range(len(DOMAINS))]
    char_lens = [1] * n

    # 폭 버킷 단위로 모든 검증 라인의 v3 및 4개 전문가 편집거리 측정
    by_width: Dict[int, List[int]] = {}
    for idx, (_, ln) in enumerate(val_lines_flat):
        by_width.setdefault(ln.width, []).append(idx)

    for _, idxs in by_width.items():
        for s in range(0, len(idxs), batch_size):
            sub_idxs = idxs[s : s + batch_size]
            imgs = torch.stack([_load_crop(val_lines_flat[i][1], cache) for i in sub_idxs]).to(device)

            v3_strs = greedy_ctc_decode(base_v3(imgs).float(), vocab)
            exp_strs = [greedy_ctc_decode(exp(imgs).float(), vocab) for exp in experts]

            for local_i, global_i in enumerate(sub_idxs):
                _, ln = val_lines_flat[global_i]
                gt = jamo_ids_to_text(list(ln.target), vocab)
                char_lens[global_i] = max(1, len(gt))
                edits_v3[global_i] = levenshtein_distance(v3_strs[local_i], gt)
                for e_id in range(len(DOMAINS)):
                    edits_exp[e_id][global_i] = levenshtein_distance(exp_strs[e_id][local_i], gt)

    def _agg(chosen_fn):
        per_dom = {d: {"chars": 0, "edits": 0} for d in DOMAINS}
        tot_c, tot_e = 0, 0
        for i, (dom_i, _) in enumerate(val_lines_flat):
            c = char_lens[i]
            e = chosen_fn(i)
            tot_c += c
            tot_e += e
            per_dom[DOMAINS[dom_i]]["chars"] += c
            per_dom[DOMAINS[dom_i]]["edits"] += e
        return {
            "overall_1_minus_cer": round(max(0.0, 1.0 - tot_e / max(1, tot_c)), 5),
            "by_domain": {
                d: round(max(0.0, 1.0 - v["edits"] / max(1, v["chars"])), 5)
                for d, v in per_dom.items()
            },
        }

    p264 = routed_preds_264.cpu().tolist()
    p8 = routed_preds_8.cpu().tolist()
    return {
        "snoc_v3_single": _agg(lambda i: edits_v3[i]),
        "snoc_v4_old_8d_router": _agg(lambda i: edits_exp[p8[i]][i]),
        "snoc_v4_new_264d_router": _agg(lambda i: edits_exp[p264[i]][i]),
        "snoc_v4_oracle_upper_bound": _agg(lambda i: min(edits_exp[e][i] for e in range(len(DOMAINS)))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ckpt", type=Path, default=Path("training/stage_b_snn_v3_20mb.pt"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/snoc-v4"))
    parser.add_argument("--manifest", type=Path, default=Path("runs/moe_dataset/domains.jsonl"))
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()

    vocab = load_vocab()
    splits = read_manifest(args.manifest, vocab)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_state = torch.load(args.base_ckpt, map_location="cpu", weights_only=True)
    cfg = _model_config(base_state, vocab, 10, 0.75, 1.0, 2.0)
    base_v3 = _new_model(base_state, cfg, device)

    cache: Dict = {}
    x_tr, y_tr, _ = extract_router_features_264(base_v3, splits["train"], args.batch_size, device, cache)
    x_va, y_va, val_lines_flat = extract_router_features_264(base_v3, splits["val"], args.batch_size, device, cache)

    rows_264 = fit_standardized_channel_router(x_tr, y_tr, handwriting_margin_bias=-0.25)
    preds_264 = route_with_rows(x_va, rows_264)

    old_rows_8 = json.loads((args.run_dir / "router.json").read_text(encoding="utf-8"))
    preds_8 = route_with_rows(x_va[:, :ROUTER_FEATURES], old_rows_8)

    router_acc_264 = float((preds_264 == y_va).float().mean())
    router_by_dom_264 = {
        dom: round(float((preds_264[y_va == i] == i).float().mean()), 4)
        for i, dom in enumerate(DOMAINS)
    }

    prev_report = json.loads((args.run_dir / "report.json").read_text(encoding="utf-8"))
    leaks = prev_report.get("expert_leaks", {d: 0.75 for d in DOMAINS})
    experts = []
    for dom in DOMAINS:
        st = torch.load(args.run_dir / f"{dom}.pt", map_location="cpu", weights_only=True)
        m = _new_model(st, cfg, device)
        _apply_tail_leak(m, 0.75, float(leaks.get(dom, 0.75)))
        experts.append(m.eval())

    cer_cmp = evaluate_experts_on_val(
        experts, base_v3, val_lines_flat, vocab, args.batch_size, device, cache, preds_264, preds_8
    )

    out_router_264 = args.run_dir / "router_264.json"
    out_router_264.write_text(json.dumps(rows_264, indent=2) + "\n", encoding="utf-8")

    summary = {
        "router_264_val_acc": round(router_acc_264, 4),
        "router_264_by_domain": router_by_dom_264,
        "cer_comparison": cer_cmp,
    }
    (args.run_dir / "router_264_eval.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
