"""Fine-tune four SNOC v3 expert tails and pack a SNOC v4 OCR model.

Each JSONL row describes a dark-on-light line crop, e.g.:
    {"image":"crops/page1-line3.png","text":"예시","domain":"print","split":"train","source_id":"book1/page1"}

Image paths are relative to the manifest unless absolute. Split is `train` or
`val`. Each split needs lines from all four domains. Use a globally unique
source ID for the original document (or grouping unit); all related crops
must share that ID and stay in one split, even across domains.

Example:
    python training/train_snn_moe_domains.py --checkpoint training/stage_b_snn_v3_20mb.pt \
        --manifest data/domains.jsonl --out-dir runs/moe --fit-router

Produces four v3 checkpoints and binary exports, router.json (all zeros when
not fitted), report.json and moe.snnbin. Start only from an SNN-stage v3
checkpoint. The native bare state dict cannot record stride, LIF scalars or
head count: defaults match the repository v3 stage B training profile. Set
--heads, --leak, --theta and --attn-scale if the base was trained differently.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import struct

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_USER_DB_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".miopen_cache"))
os.environ.setdefault("PYTORCH_ALLOC_CONF", "max_split_size_mb:256")

from PIL import Image
import torch
import torch.nn.functional as F

if __package__:
    from .model_spike_jamo import (
        SpikeJamoOcrNet,
        VOCAB_PATH,
        _safe_bn2d,
        export_snnbin,
        greedy_ctc_decode,
        jamo_ids_to_text,
        levenshtein_distance,
        load_vocab,
        text_to_jamo_ids,
    )
    from .pack_snoc_v4 import DOMAINS, ROUTER_FEATURES, pack_snoc_v4, router_bytes
else:
    from model_spike_jamo import (
        SpikeJamoOcrNet,
        VOCAB_PATH,
        _safe_bn2d,
        export_snnbin,
        greedy_ctc_decode,
        jamo_ids_to_text,
        levenshtein_distance,
        load_vocab,
        text_to_jamo_ids,
    )
    from pack_snoc_v4 import DOMAINS, ROUTER_FEATURES, pack_snoc_v4, router_bytes

TIME_STEPS = 4
HEIGHT = 32
MIN_WIDTH, MAX_WIDTH, WIDTH_ALIGN = 16, 1024, 4  # native-ocr/src/config.rs
STEM_NAMES = tuple(f"{kind}{i}" for i in range(1, 4) for kind in ("conv", "bn", "lif"))
STEM_PREFIXES = tuple(f"{name}." for name in STEM_NAMES)


@dataclass(frozen=True)
class Line:
    path: Path
    raw_width: int
    width: int
    target: tuple[int, ...]


def _require_field(row, key, location):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: {key} must be a nonempty string")
    return value


def _record_split(entries, key, split, location, label):
    prior_split, prior_location = entries.setdefault(key, (split, location))
    if prior_split != split:
        raise ValueError(f"{location}: {label} overlaps train/val (also {prior_location})")


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def _runtime_width(src_width, src_height):
    # Mirror the Rust f32 scaling and round positive ties up before alignment.
    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    scaled = math.floor(f32(f32(src_width) * f32(HEIGHT / f32(src_height))) + 0.5)
    raw = min(MAX_WIDTH, max(MIN_WIDTH, scaled))
    return raw, (raw + WIDTH_ALIGN - 1) // WIDTH_ALIGN * WIDTH_ALIGN


def read_manifest(path, vocab):
    """Validate source, canonical path and exact-file separation across both splits."""
    path = Path(path)
    splits = {split: {domain: [] for domain in DOMAINS} for split in ("train", "val")}
    seen_sources, seen_files, seen_hashes = {}, {}, {}
    known_chars = set(vocab["otherChars"]) | set(vocab["choseong"]) | set(vocab["jungseong"])
    vocab_size, blank = int(vocab["vocabSize"]), int(vocab["blankId"])
    with path.open(encoding="utf-8-sig") as handle:
        for number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            location = f"{path}:{number}"
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            split = _require_field(row, "split", location)
            domain = _require_field(row, "domain", location)
            source = _require_field(row, "source_id", location).strip()
            text = _require_field(row, "text", location)
            if split not in splits or domain not in DOMAINS:
                raise ValueError(f"{location}: split must be train/val; domain must be one of {DOMAINS}")
            _record_split(seen_sources, source, split, location, f"source_id {source!r}")
            image_path = (path.parent / _require_field(row, "image", location)).resolve()
            _record_split(seen_files, image_path, split, location, f"image path {image_path}")
            try:
                _record_split(seen_hashes, _file_digest(image_path), split, location, "exact image file content")
                with Image.open(image_path) as image:
                    raw_width, width = _runtime_width(*image.size)
                    image.verify()
            except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
                raise ValueError(f"{location}: cannot read crop {image_path}: {exc}") from exc
            unknown = next((ch for ch in text if ch not in known_chars and not 0xAC00 <= ord(ch) <= 0xD7A3), None)
            if unknown is not None:
                raise ValueError(f"{location}: character {unknown!r} is not in the OCR vocabulary")
            target = tuple(text_to_jamo_ids(text, vocab))
            if not target or any(t == blank or not 0 <= t < vocab_size for t in target):
                raise ValueError(f"{location}: invalid CTC target for this vocabulary")
            required = len(target) + sum(a == b for a, b in zip(target, target[1:]))
            if required > width // 2:
                raise ValueError(f"{location}: CTC target needs {required} steps but v3 crop provides {width // 2}")
            splits[split][domain].append(Line(image_path, raw_width, width, target))
    missing = [f"{split}/{domain}" for split, domains in splits.items() for domain, lines in domains.items() if not lines]
    if missing:
        raise ValueError(f"manifest has no lines for {', '.join(missing)}")
    return splits


def _load_crop(line, cache=None):
    if cache is not None:
        cached = cache.get(line.path)
        if cached is not None:
            return cached.float()
    with Image.open(line.path) as img:
        if "A" in img.getbands() or "transparency" in img.info:
            rgba = img.convert("RGBA")
            img = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        gray = img.convert("L")
        w, h = gray.size
        pixels = torch.frombuffer(bytearray(gray.tobytes()), dtype=torch.uint8).reshape(1, 1, h, w)
    value = F.interpolate(pixels.float(), size=(HEIGHT, line.raw_width), mode="bilinear", align_corners=False)
    ink = (1.0 - value / 255.0).clamp_(0.0, 1.0)
    padded = F.pad(ink[0], (0, line.width - line.raw_width))
    if cache is not None:
        cache[line.path] = padded.to(torch.float16)
    return padded


def _batches(lines, batch_size, rng=None):
    # Never widen a crop for batching: width controls attention and router density.
    buckets = defaultdict(list)
    for line in lines:
        buckets[line.width].append(line)
    batches = []
    for bucket in buckets.values():
        if rng is not None:
            rng.shuffle(bucket)
        batches.extend(bucket[i:i + batch_size] for i in range(0, len(bucket), batch_size))
    if rng is not None:
        rng.shuffle(batches)
    return batches


class FrozenStemOcrNet(SpikeJamoOcrNet):
    def freeze_stem(self):
        for name in STEM_NAMES:
            module = getattr(self, name)
            module.requires_grad_(False).eval()
        return self

    def train(self, mode=True):
        super().train(mode)
        return self.freeze_stem()

    @torch.no_grad()
    def stem_spikes(self, images):
        c1 = _safe_bn2d(self.bn1, self.conv1(images))
        s1 = self.lif1(c1.unsqueeze(0).expand(TIME_STEPS, -1, -1, -1, -1))
        s2 = self._conv_bn_seq(self.conv2, self.bn2, self.lif2, s1)
        return self._conv_bn_seq(self.conv3, self.bn3, self.lif3, s2)

    def forward(self, images):
        s3 = self.stem_spikes(images)
        s4 = self._conv_bn_seq(self.conv4, self.bn4, self.lif4, s3)
        x = s4.mean(dim=3).permute(0, 1, 3, 2).contiguous()
        for block in self.blocks:
            x = block(x)
        return self.ctc_head(self.head_lif(x).mean(dim=0))


def _model_config(state, vocab, heads, leak, theta, scale):
    try:
        c1, c2, c3, d = (int(state[f"conv{i}.weight"].shape[0]) for i in range(1, 5))
        vocab_size = int(state["ctc_head.weight"].shape[0])
    except (KeyError, IndexError, AttributeError) as exc:
        raise ValueError("expected a native v3 SpikeJamoOcrNet state_dict") from exc
    blocks = {int(m.group(1)) for key in state if (m := re.fullmatch(r"blocks\.(\d+)\.q_lin\.weight", key))}
    if not 1 <= len(blocks) <= 12 or blocks != set(range(len(blocks))):
        raise ValueError("checkpoint must have 1..12 contiguous v3 transformer blocks")
    if not all(1 <= n <= 1024 for n in (c1, c2, c3, d)) or heads < 1 or d % heads:
        raise ValueError("invalid checkpoint channel dimensions or --heads count")
    if not 1 <= vocab_size <= 4096 or vocab_size != int(vocab["vocabSize"]):
        raise ValueError("checkpoint CTC head does not match the OCR vocabulary")
    return dict(vocab_size=vocab_size, time_steps=TIME_STEPS, c1=c1, c2=c2, c3=c3, d_model=d,
                num_heads=heads, num_blocks=len(blocks), leak=leak, theta=theta, attn_scale=scale, conv2_stride_w=1)


def _new_model(state, config, device):
    model = FrozenStemOcrNet(**config)
    model.load_state_dict(state, strict=True)
    model.set_mode("snn")
    return model.eval().to(device)


def _ctc_epoch(model, lines, batch_size, device, blank, optimizer=None, rng=None, scheduler=None, cache=None, vocab=None):
    model.train(optimizer is not None)
    total = 0.0
    total_chars = 0
    total_edits = 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in _batches(lines, batch_size, rng):
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            images = torch.stack([_load_crop(line, cache) for line in batch]).to(device)
            logits = model(images)
            targets = torch.tensor([tok for line in batch for tok in line.target], device=device, dtype=torch.long)
            target_lengths = torch.tensor([len(line.target) for line in batch], dtype=torch.long)
            input_lengths = torch.full((len(batch),), logits.shape[1], dtype=torch.long)
            loss = F.ctc_loss(logits.float().log_softmax(dim=-1).transpose(0, 1), targets, input_lengths,
                              target_lengths, blank=blank, zero_infinity=True)
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value):
                if optimizer is not None:
                    if scheduler is not None:
                        scheduler.step()
                    continue
                raise RuntimeError("non-finite CTC loss; check crop labels and checkpoint")
            if optimizer is not None:
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad), 1.0
                ).item())
                if not math.isfinite(grad_norm):
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()
                    continue
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            elif vocab is not None:
                preds = greedy_ctc_decode(logits.float(), vocab)
                for pred, line in zip(preds, batch):
                    gt = jamo_ids_to_text(list(line.target), vocab)
                    total_chars += max(1, len(gt))
                    total_edits += levenshtein_distance(pred, gt)
            total += len(batch) * loss_value
    acc = max(0.0, 1.0 - (total_edits / max(1, total_chars))) if (optimizer is None and vocab is not None) else None
    return total / max(1, len(lines)), acc


def lif3_router_features(spikes):
    """[4,B,C,H,W] binary LIF3 spikes -> [B,8] float32 (Rust ordering)."""
    if spikes.ndim != 5 or spikes.shape[0] != TIME_STEPS:
        raise ValueError("expected LIF3 spikes with shape [4,B,C,H,W]")
    _, batch, channels, height, width = spikes.shape
    if not (channels and height and width):
        return spikes.new_zeros((batch, ROUTER_FEATURES), dtype=torch.float32)
    per_t = spikes.sum(dim=(2, 3, 4), dtype=torch.int64).T.double() / (channels * height * width)
    mid_y, mid_x = height // 2, width // 2
    quadrants = (spikes[..., :mid_y, :mid_x], spikes[..., :mid_y, mid_x:],
                 spikes[..., mid_y:, :mid_x], spikes[..., mid_y:, mid_x:])
    densities = []
    for region in quadrants:
        _, _, c, h, w = region.shape
        count = TIME_STEPS * c * h * w
        density = (region.sum(dim=(0, 2, 3, 4), dtype=torch.int64).double() / count
                   if count else spikes.new_zeros((batch,), dtype=torch.double))
        densities.append(density)
    return torch.column_stack((per_t, *densities)).float()


@torch.no_grad()
def _router_dataset(model, domains, batch_size, device, cache=None):
    x, labels = [], []
    model.eval()
    for i, domain in enumerate(DOMAINS):
        for batch in _batches(domains[domain], batch_size):
            images = torch.stack([_load_crop(line, cache) for line in batch]).to(device)
            x.append(lif3_router_features(model.stem_spikes(images)).cpu())
            labels.extend([i] * len(batch))
    return torch.cat(x), torch.tensor(labels, dtype=torch.long)


def route_top_one(features, coefficients):
    """Apply stored float32 coefficients with Rust's f64 score and first-maximum ties."""
    coefficients = torch.as_tensor(coefficients, dtype=torch.float32, device=features.device).double()
    features = features.float().double()
    scores = features.new_zeros((len(features), len(DOMAINS)))
    for j in range(ROUTER_FEATURES):
        scores += features[:, j:j + 1] * coefficients[:, j]
    return (scores + coefficients[:, -1]).argmax(dim=1)


def fit_linear_router(x, y):
    """Fit multinomial logistic regression on train features only; return four f32 rows."""
    x, y = x.double().cpu(), y.cpu()
    linear = torch.nn.Linear(ROUTER_FEATURES, len(DOMAINS), dtype=torch.double)
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.zero_()
    optimizer = torch.optim.LBFGS(linear.parameters(), max_iter=150, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(linear(x), y) + 1e-4 * linear.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    rows = torch.column_stack((linear.weight, linear.bias)).detach().float().tolist()
    router_bytes(rows)
    return rows


def _apply_tail_leak(model, stem_leak: float, tail_leak: float):
    model.leak = float(tail_leak)
    for name, module in model.named_modules():
        if hasattr(module, "leak") and hasattr(module, "theta"):
            if name in ("lif1", "lif2", "lif3"):
                module.leak = float(stem_leak)
            else:
                module.leak = float(tail_leak)


def _parse_expert_leaks(raw: str | None, default_leak: float) -> dict[str, float]:
    if not raw:
        return {d: float(default_leak) for d in DOMAINS}
    parts = [float(p.strip()) for p in raw.split(",") if p.strip()]
    if len(parts) != len(DOMAINS) or not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in parts):
        raise ValueError(f"--expert-leaks must have {len(DOMAINS)} values in [0,1]")
    if abs(parts[0] - float(default_leak)) > 1e-6:
        raise ValueError("print expert leak (index 0) must equal stem --leak in SNOC v4")
    return dict(zip(DOMAINS, parts))


def _verify_stem(model, base_stem, leak, theta):
    state = model.state_dict()
    for key, initial in base_stem.items():
        if not torch.equal(state[key].detach().cpu(), initial):
            raise RuntimeError(f"frozen stem tensor changed: {key}")
    for i in range(1, 4):
        lif = getattr(model, f"lif{i}")
        if (lif.leak, lif.theta, lif.mode) != (leak, theta, "snn"):
            raise RuntimeError(f"frozen LIF{i} parameters changed")


def _run(args):
    if args.out_dir.exists():
        raise ValueError(f"output directory already exists: {args.out_dir}")
    expert_leaks = _parse_expert_leaks(getattr(args, "expert_leaks", None), args.leak)
    vocab = load_vocab(args.vocab)
    splits = read_manifest(args.manifest, vocab)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(x, torch.Tensor) for x in state.values()):
        raise ValueError("expected a native v3 state_dict (not an optimizer/training bundle)")
    config = _model_config(state, vocab, args.heads, args.leak, args.theta, args.attn_scale)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    crop_cache = {}
    # CPU snapshot of the actual model tensors (load_state_dict can convert dtype).
    base = _new_model(state, config, "cpu")
    base_stem = {key: value.clone() for key, value in base.state_dict().items() if key.startswith(STEM_PREFIXES)}
    rows = [[0.0] * (ROUTER_FEATURES + 1) for _ in DOMAINS]
    report = {"config": config, "expert_leaks": expert_leaks, "seed": args.seed, "experts": {}, "router": {"fitted": args.fit_router}}
    if args.fit_router:
        base.to(device)
        train_x, train_y = _router_dataset(base, splits["train"], args.batch_size, device, cache=crop_cache)
        rows = fit_linear_router(train_x, train_y)
        val_x, val_y = _router_dataset(base, splits["val"], args.batch_size, device, cache=crop_cache)
        predictions = route_top_one(val_x, rows)
        report["router"]["val_accuracy"] = float((predictions == val_y).float().mean())
        report["router"]["val_accuracy_by_domain"] = {
            domain: float((predictions[val_y == i] == i).float().mean()) for i, domain in enumerate(DOMAINS)
        }
        print(
            f"[Router] val_acc={report['router']['val_accuracy']:.4f} | by_domain={report['router']['val_accuracy_by_domain']}",
            flush=True,
        )
    del base
    args.out_dir.mkdir(parents=True, exist_ok=False)
    blank = int(vocab["blankId"])
    exports = []
    for i, domain in enumerate(DOMAINS):
        model = _new_model(state, config, device)
        tail_leak = expert_leaks[domain]
        _apply_tail_leak(model, args.leak, tail_leak)
        train, val = splits["train"][domain], splits["val"][domain]
        init_val_loss, init_val_acc = _ctc_epoch(model, val, args.batch_size, device, blank, cache=crop_cache, vocab=vocab)
        steps_per_ep = max(1, len(_batches(train, args.batch_size)))
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs * steps_per_ep), eta_min=max(1e-6, args.lr * 0.08)
        )
        rng = random.Random(args.seed + i)
        best_score = (-1.0, -math.inf)
        checkpoint = args.out_dir / f"{domain}.pt"
        expert_report = {
            "train_lines": len(train),
            "val_lines": len(val),
            "tail_leak": tail_leak,
            "init_val_ctc": round(init_val_loss, 5),
            "init_val_acc": round(float(init_val_acc or 0.0), 5),
            "epochs": [],
        }
        print(f"[{domain}] init: val CTC={init_val_loss:.5f} | val(1-CER)={float(init_val_acc or 0.0):.4f} (leak={tail_leak})", flush=True)
        for epoch in range(1, args.epochs + 1):
            train_loss, _ = _ctc_epoch(model, train, args.batch_size, device, blank, optimizer, rng, scheduler=scheduler, cache=crop_cache)
            val_loss, val_acc = _ctc_epoch(model, val, args.batch_size, device, blank, cache=crop_cache, vocab=vocab)
            val_acc_f = float(val_acc or 0.0)
            expert_report["epochs"].append({"train_ctc": round(train_loss, 5), "val_ctc": round(val_loss, 5), "val_acc": round(val_acc_f, 5)})
            print(f"  [{domain}] epoch {epoch}/{args.epochs}: train CTC={train_loss:.5f} | val CTC={val_loss:.5f} | val(1-CER)={val_acc_f:.4f}", flush=True)
            cand_score = (round(val_acc_f, 5), -val_loss)
            if cand_score >= best_score:
                _verify_stem(model, base_stem, args.leak, args.theta)
                torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, checkpoint)
                expert_report["best_epoch"] = epoch
                expert_report["best_val_acc"] = round(val_acc_f, 5)
                best_score = cand_score
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        _apply_tail_leak(model, args.leak, tail_leak)
        _verify_stem(model, base_stem, args.leak, args.theta)
        expert_path = args.out_dir / f"{domain}.snnbin"
        export_snnbin(model.eval(), str(expert_path))
        exports.append(expert_path)
        report["experts"][domain] = expert_report
        del optimizer, scheduler, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report["snoc_v4_bytes"] = pack_snoc_v4(*exports, args.out_dir / "moe.snnbin", rows)
    for name, data in (("router.json", rows), ("report.json", report)):
        (args.out_dir / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote SNOC v4 and four experts to {args.out_dir}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path, help="new directory for the exports")
    parser.add_argument("--vocab", default=VOCAB_PATH, type=Path)
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--batch-size", default=4, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--heads", default=10, type=int)
    parser.add_argument("--leak", default=0.75, type=float)
    parser.add_argument("--expert-leaks", default=None, type=str, help="comma-separated print,table,handwriting,exam leaks")
    parser.add_argument("--theta", default=1.0, type=float)
    parser.add_argument("--attn-scale", default=2.0, type=float)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or a torch device string")
    parser.add_argument("--fit-router", action="store_true")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if not all(math.isfinite(n) and n > 0 for n in (args.lr, args.theta, args.attn_scale)) or not 0 <= args.leak <= 1:
        parser.error("expected positive finite lr, theta and attention scale, and leak in [0,1]")
    try:
        _run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
