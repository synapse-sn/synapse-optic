"""Run with: python -B -m unittest discover -s training -p test_train_snn_moe_domains.py"""

import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    from PIL import Image
    import torch
    from model_spike_jamo import SpikeJamoOcrNet, load_vocab
    from train_snn_moe_domains import (
        DOMAINS, STEM_NAMES, STEM_PREFIXES, _new_model, fit_linear_router,
        lif3_router_features, main, read_manifest, route_top_one,
    )


@unittest.skipUnless(HAS_TORCH, "requires PyTorch")
class TrainerTests(unittest.TestCase):
    def test_features_with_odd_regions_and_multiple_channels(self):
        s = torch.zeros((4, 2, 2, 3, 5))
        s[0, 0, 0, :1, :2] = 1
        s[1, 0, 1, :1, 2:] = 1
        s[2, 0, 0, 1:, :2] = 1
        s[3, 0, 1, 1:, 2:] = 1
        s[:, 1] = 1
        want = torch.tensor([[2 / 30, 3 / 30, 4 / 30, 6 / 30, 0.125, 0.125, 0.125, 0.125], [1] * 8])
        torch.testing.assert_close(lif3_router_features(s), want, rtol=0, atol=0)
        tiny = lif3_router_features(torch.ones(4, 1, 2, 1, 1))
        self.assertEqual(tiny.tolist(), [[1.0] * 4 + [0.0, 0.0, 0.0, 1.0]])
        empty = lif3_router_features(torch.empty(4, 2, 2, 0, 1))
        self.assertEqual(empty.tolist(), [[0.0] * 8] * 2)
        with self.assertRaisesRegex(ValueError, "shape"):
            lif3_router_features(s[:3])

    def test_linear_router_learns_order_and_uses_first_index_on_ties(self):
        x = torch.eye(8)[:4].repeat((3, 1))
        y = torch.arange(4).repeat(3)
        rows = fit_linear_router(x, y)
        self.assertEqual([len(row) for row in rows], [9] * 4)
        self.assertTrue(torch.equal(route_top_one(x, rows), y))
        self.assertEqual(route_top_one(x, [[0.0] * 9] * 4).tolist(), [0] * len(x))
        self.assertEqual(route_top_one(x[:1], [[0.0] * 9] + [[0.0] * 8 + [1.0]] * 3).tolist(), [1])

    def test_manifest_rejects_source_path_and_byte_copy_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            manifest = base / "lines.jsonl"
            Image.new("L", (20, 16), 190).save(base / "a.png")
            (base / "b.png").write_bytes((base / "a.png").read_bytes())
            Image.new("L", (20, 16), 180).save(base / "c.png")
            first = dict(text="가", image="a.png", split="train", domain="print", source_id="book1")
            for edit, error in ((dict(image="c.png"), "source_id"),
                                (dict(image="./a.png", source_id="book2"), "image path"),
                                (dict(image="b.png", source_id="book2"), "exact image file content")):
                second = {**first, "split": "val", "domain": "table", **edit}
                manifest.write_text("\n".join(json.dumps(row) for row in (first, second)), encoding="utf-8")
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error + ".*overlaps train/val"):
                    read_manifest(manifest, load_vocab())

    def test_frozen_forward_matches_base(self):
        config = dict(vocab_size=5, c1=2, c2=3, c3=2, d_model=2, num_heads=1, num_blocks=1, conv2_stride_w=1)
        native = SpikeJamoOcrNet(**config).eval()
        frozen = _new_model(native.state_dict(), config, "cpu")
        x = torch.rand(1, 1, 32, 20)
        with torch.no_grad():
            torch.testing.assert_close(native(x), frozen(x), rtol=0, atol=0)
        frozen.train()
        for name in STEM_NAMES:
            module = getattr(frozen, name)
            self.assertFalse(module.training)
            self.assertFalse(any(p.requires_grad for p in module.parameters()))
        self.assertTrue(frozen.bn4.training)
        self.assertTrue(frozen.ctc_head.weight.requires_grad)

    @unittest.skipUnless(importlib.util.find_spec("numpy") is not None, "existing exporter requires NumPy")
    def test_one_step_per_expert_on_generated_crops(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            manifest, checkpoint, output = base / "lines.jsonl", base / "native.pt", base / "out"
            rows = []
            for j, split in enumerate(("train", "val")):
                for i, domain in enumerate(DOMAINS):
                    name = f"{split}-{domain}"
                    crop = Image.new("L", (16, 32), 255)
                    for y in range(4 + 2 * i, 20 + j):
                        crop.putpixel((3 + j + i, y), 0)
                    crop.save(base / f"{name}.png")
                    rows.append(dict(image=f"{name}.png", text="가", split=split, domain=domain, source_id=name))
            manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            vocab = load_vocab()
            native = SpikeJamoOcrNet(vocab_size=int(vocab["vocabSize"]), c1=2, c2=2, c3=2, d_model=2,
                                     num_heads=1, num_blocks=1, conv2_stride_w=1)
            initial = native.state_dict()
            torch.save(initial, checkpoint)
            main(["--checkpoint", str(checkpoint), "--manifest", str(manifest), "--out-dir", str(output),
                  "--epochs", "1", "--device", "cpu", "--heads", "1", "--fit-router"])
            for domain in DOMAINS:
                expert = torch.load(output / f"{domain}.pt", weights_only=True)
                for key in initial:
                    if key.startswith(STEM_PREFIXES):
                        self.assertTrue(torch.equal(expert[key], initial[key]), f"{domain}/{key}")
                self.assertFalse(torch.equal(expert["ctc_head.bias"], initial["ctc_head.bias"]))
            data = (output / "moe.snnbin").read_bytes()
            self.assertEqual(struct.unpack_from("<4sI", data), (b"SNOC", 4))
            report = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(len(data), report["snoc_v4_bytes"])
            self.assertTrue(report["router"]["fitted"])


if __name__ == "__main__":
    unittest.main()
