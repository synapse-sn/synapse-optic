"""Pack four legacy SNOC v3 exports into the Rust SNOC v4 MoE format.

Example:
    python training/pack_snoc_v4.py --print print.snnbin --table table.snnbin \
        --handwriting handwriting.snnbin --exam exam.snnbin \
        --router router.json --out moe.snnbin

The router JSON is a 4x9 array (eight weights then bias), in print/table/
handwriting/exam order. Omit --router for an all-zero, print-first router.
The print export supplies the shared stem leak; the leak from each export
is also copied into that expert's tail. Conv1-3 folded bytes must match.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile

DOMAINS = ("print", "table", "handwriting", "exam")
ROUTER_FEATURES = 8
ROUTER_WIDTH = ROUTER_FEATURES + 1
HEADER = struct.Struct("<4s9I2f")
ROUTER = struct.Struct(f"<{len(DOMAINS) * ROUTER_WIDTH}f")
MAX_V4_BYTES = 256 * 1024 * 1024


def router_bytes(rows=None, allowed_widths=(ROUTER_WIDTH,)):
    """Validate and serialize the row-major router, including f32 representability."""
    if rows is None:
        return bytes(ROUTER.size)
    if not isinstance(rows, (list, tuple)) or len(rows) != len(DOMAINS):
        raise ValueError("router must have four rows: print, table, handwriting, exam")
    row_len = len(rows[0]) if isinstance(rows[0], (list, tuple)) else -1
    if row_len not in allowed_widths:
        raise ValueError("router row must have eight weights (or 8+c3 channel weights) and a bias")
    values = []
    for domain, row in zip(DOMAINS, rows):
        if not isinstance(row, (list, tuple)) or len(row) != row_len:
            raise ValueError(f"router {domain} row must have eight weights (or 8+c3 channel weights) and a bias")
        for value in row:
            if type(value) not in (int, float):
                raise ValueError(f"router {domain} row must contain only finite numbers")
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"router {domain} row must contain only finite numbers")
            values.append(value)
    try:
        return struct.pack(f"<{len(values)}f", *values)
    except (OverflowError, struct.error) as exc:
        raise ValueError("router coefficient is outside the finite f32 range") from exc


def _layout(header, path):
    if len(header) != HEADER.size:
        raise ValueError(f"{path}: truncated v3 header")
    magic, version, vocab, steps, c1, c2, c3, d, heads, blocks, leak, scale = HEADER.unpack(header)
    if magic != b"SNOC" or version != 3:
        raise ValueError(f"{path}: expected SNOC v3 magic and version")
    if steps != 4:
        raise ValueError(f"{path}: Rust SNOC v4 requires T=4; found T={steps}")
    if (not all(1 <= channels <= 1024 for channels in (c1, c2, c3, d))
            or heads == 0 or d % heads != 0
            or not 1 <= vocab <= 4096 or not 1 <= blocks <= 12):
        raise ValueError(f"{path}: model shape outside Rust SNOC v4 limits")
    if not (0.0 <= leak <= 1.0 and math.isfinite(scale) and scale > 0.0):
        raise ValueError(f"{path}: expected leak in [0,1] and finite positive attention scale")

    # model_spike_jamo.py: each folded conv writes kernel, bias, then theta.
    def conv(n_in, n_out):
        return 9 * n_in * n_out + n_out + 1

    stem = 4 * (conv(1, c1) + conv(c1, c2) + conv(c2, c3))
    # One SDSA block: pos 6*d+1; Q/K/V/out 4*d*d+4*d; FFN
    # 4*d*d+3*d; 7 additional thresholds. Head: theta + CTC linear.
    tail = 4 * (conv(c3, d) + blocks * (8 * d * d + 13 * d + 8) + 1 + vocab * (d + 1))
    return stem, tail, int(c3)


def _same_path(first, second):
    return first.resolve() == second.resolve() or (first.exists() and first.samefile(second))


def pack_snoc_v4(print_path, table_path, handwriting_path, exam_path, out_path, router=None):
    """Write a validated SNOC v4 file atomically and return its length in bytes."""
    paths = tuple(map(Path, (print_path, table_path, handwriting_path, exam_path)))
    output = Path(out_path)
    with ExitStack() as stack:
        inputs = []
        reference_header = reference_stem = None
        packed_router = None
        out_size = 0
        for domain, path in zip(DOMAINS, paths):
            source = stack.enter_context(path.open("rb"))
            if _same_path(output, path):
                raise ValueError(f"output cannot overwrite the {domain} input")
            header = source.read(HEADER.size)
            stem_size, tail_size, c3 = _layout(header, path)
            if packed_router is None:
                packed_router = router_bytes(router, allowed_widths=(ROUTER_WIDTH, ROUTER_FEATURES + c3 + 1))
            actual = os.fstat(source.fileno()).st_size
            expected = HEADER.size + stem_size + tail_size
            if actual != expected:
                raise ValueError(f"{domain} ({path}): v3 file length {actual}, expected {expected}")
            out_size = HEADER.size + stem_size + len(packed_router) + len(DOMAINS) * (4 + tail_size)
            if out_size > MAX_V4_BYTES:
                raise ValueError(f"v4 file would exceed the Rust {MAX_V4_BYTES}-byte limit")
            if reference_header is not None:
                if header[8:40] != reference_header[8:40]:
                    raise ValueError(f"{domain} ({path}): v3 header shape differs from print")
                if header[44:48] != reference_header[44:48]:
                    raise ValueError(f"{domain} ({path}): attention scale differs from print")
            stem = source.read(stem_size)
            if len(stem) != stem_size:
                raise ValueError(f"{domain} ({path}): truncated Conv1-3 stem")
            if reference_header is None:
                reference_header, reference_stem = header, stem
            elif stem != reference_stem:
                raise ValueError(f"{domain} ({path}): folded Conv1-3 stem differs from print")
            inputs.append((domain, source, header[40:44]))

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile("wb", dir=output.parent, delete=False) as dest:
                temp_path = Path(dest.name)
                dest.write(reference_header[:4] + struct.pack("<I", 4) + reference_header[8:])
                dest.write(reference_stem)
                dest.write(packed_router)
                for domain, source, leak in inputs:
                    dest.write(leak)
                    start = dest.tell()
                    shutil.copyfileobj(source, dest)
                    if dest.tell() - start != tail_size:
                        raise ValueError(f"{domain}: v3 file size changed during packing")
                if dest.tell() != out_size:
                    raise ValueError("unexpected SNOC v4 output length")
            os.replace(temp_path, output)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
    return out_size


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for domain in DOMAINS:
        parser.add_argument(f"--{domain}", type=Path, required=True, help=f"{domain} expert SNOC v3 export")
    parser.add_argument("--router", type=Path, help="optional 4x9 router JSON (default: always print)")
    parser.add_argument("--out", type=Path, required=True, help="destination SNOC v4 file")
    args = parser.parse_args(argv)
    try:
        router = None
        if args.router is not None:
            with args.router.open(encoding="utf-8") as handle:
                if _same_path(args.out, args.router):
                    raise ValueError("output cannot overwrite the router JSON")
                router = json.load(handle)
            if router is None:
                raise ValueError("router JSON must be a 4x9 array, not null")
        count = pack_snoc_v4(*(getattr(args, domain) for domain in DOMAINS), args.out, router)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote SNOC v4 ({count:,} bytes): {args.out}")


if __name__ == "__main__":
    main()
