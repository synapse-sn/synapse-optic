"""Run with: python -B -m unittest discover -s training -p test_pack_snoc_v4.py"""

import json
from pathlib import Path
import struct
import tempfile
import unittest

from pack_snoc_v4 import DOMAINS, main, pack_snoc_v4


def legacy_parts(leak, seed):
    # Independent byte fixture using v3 exporter records, d=4, two SDSA blocks.
    vocab, c1, c2, c3, d = 7, 2, 3, 4, 4
    header = struct.pack("<4s9I2f", b"SNOC", 3, vocab, 4, c1, c2, c3, d, 2, 2, leak, 2.0)

    def record(length, offset):
        return struct.pack(f"<{length}f", *(i + offset for i in range(length)))

    def conv(i, o, offset):
        return record(9 * i * o, offset) + record(o, offset + 50) + record(1, offset + 75)

    def linear(i, o, theta=False):
        return record(i * o, seed) + record(o, seed + 100) + (record(1, seed + 200) if theta else b"")

    stem = conv(1, c1, 1) + conv(c1, c2, 2) + conv(c2, c3, 3)
    block = (record(1, seed) + record(5 * d, seed) + record(d, seed) + record(1, seed)
             + 3 * linear(d, d, True) + record(1, seed) + linear(d, d)
             + record(1, seed) + linear(d, 2 * d, True) + linear(2 * d, d))
    tail = conv(c3, d, seed) + 2 * block + record(1, seed) + linear(d, vocab)
    return header, stem, tail


class PackerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        self.paths = [folder / f"{name}.snnbin" for name in DOMAINS]
        self.out = folder / "out.snnbin"
        self.leaks = [0.75, 0.5, 0.625, 0.875]
        self.parts = [legacy_parts(leak, i * 1000) for i, leak in enumerate(self.leaks)]
        for path, parts in zip(self.paths, self.parts):
            path.write_bytes(b"".join(parts))

    def test_exact_layout_and_order_via_cli(self):
        rows = [[(i * 9 + j - 18) / 2 for j in range(9)] for i in range(4)]
        router = self.out.with_suffix(".json")
        router.write_text(json.dumps(rows), encoding="utf-8")
        options = [value for name, path in zip(DOMAINS, self.paths) for value in (f"--{name}", str(path))]
        main(options + ["--out", str(self.out), "--router", str(router)])
        header, stem, _ = self.parts[0]
        self.assertEqual(len(header), 48)
        expected = b"SNOC\x04\x00\x00\x00" + header[8:] + stem
        expected += b"".join(struct.pack("<9f", *row) for row in rows)
        for leak, (_, _, tail) in zip(self.leaks, self.parts):
            expected += struct.pack("<f", leak) + tail
        data = self.out.read_bytes()
        self.assertEqual(data, expected)
        self.assertEqual(struct.unpack_from("<2f", data, 40), (self.leaks[0], 2.0))
        self.assertEqual(struct.unpack_from("<f", data, 48 + (9 * 2 + 2) * 4), (76.0,))

    def test_omitting_router_is_deterministic_print_fallback(self):
        count = pack_snoc_v4(*self.paths, self.out)
        data = self.out.read_bytes()
        offset = 48 + len(self.parts[0][1])
        self.assertEqual(len(data), count)
        self.assertEqual(data[offset:offset + 36 * 4], bytes(36 * 4))

    def test_rejects_invalid_router(self):
        for value in (float("nan"), float("inf"), 1e100, "0", True, 10 ** 1000):
            rows = [[0.0] * 9 for _ in range(4)]
            rows[-1][-1] = value
            with self.subTest(value=type(value).__name__), self.assertRaisesRegex(ValueError, "finite|f32"):
                pack_snoc_v4(*self.paths, self.out, rows)
        with self.assertRaisesRegex(ValueError, "eight weights"):
            pack_snoc_v4(*self.paths, self.out, [[0.0] * 8 for _ in range(4)])
        self.assertFalse(self.out.exists())

    def test_rejects_bad_legacy_inputs_without_touching_output(self):
        self.out.write_bytes(b"existing output")
        src = b"".join(self.parts[1])
        variants = [
            (b"ABCD" + src[4:], "magic and version"),
            (src[:4] + struct.pack("<I", 2) + src[8:], "magic and version"),
            (src[:12] + struct.pack("<I", 8) + src[16:], "requires T=4"),
            (src[:32] + struct.pack("<I", 4) + src[36:], "shape differs"),
            (src[:40] + struct.pack("<f", float("nan")) + src[44:], "leak"),
            (src[:44] + struct.pack("<f", 1.0) + src[48:], "attention scale differs"),
            (src[:48] + bytes([src[48] ^ 1]) + src[49:], "folded Conv1-3 stem differs"),
            (src[:44], "truncated v3 header"),
            (src[:-1], "file length"),
            (src + b"\x00", "file length"),
        ]
        for contents, error in variants:
            with self.subTest(error=error):
                self.paths[1].write_bytes(contents)
                with self.assertRaisesRegex(ValueError, error):
                    pack_snoc_v4(*self.paths, self.out)
                self.assertEqual(self.out.read_bytes(), b"existing output")

    def test_rejects_overwriting_source(self):
        with self.assertRaisesRegex(ValueError, "cannot overwrite"):
            pack_snoc_v4(*self.paths, self.paths[2])
        self.assertEqual(self.paths[2].read_bytes(), b"".join(self.parts[2]))


if __name__ == "__main__":
    unittest.main()
