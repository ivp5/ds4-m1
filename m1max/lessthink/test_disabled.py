#!/usr/bin/env python3
"""Compare independent stock and disabled engine builds on fixed inputs.

Build both releases first. Stock may also be a verified Git archive. The test
links a small fixture against each release in WORK. Every process uses its
own kernels through DS4_ASSET_ROOT. Runs are
sequential and wait for all routed experts. No model text or private reasoning
is recorded. The JSON contains numeric comparisons and fixed fixture token IDs.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
OBJECTS = ("ds4_help.o", "ds4_kvstore.o", "ds4_prompt_prefix.o", "linenoise.o",
           "ds4_image.o", "ds4_gpu_args.o", "ds4_ssd.o", "engine.o", "one_thread.o")
CORE = "DeepSeek-V4.1-Flash-1214.core"


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def command(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(args, check=True, **kwargs)


def verify_archived_stock(tree: Path, revision: str) -> None:
    """Verify every source input from a pinned Git tree, including the kernels."""
    root = HERE.parents[1]
    listing = command(['/usr/bin/git', '-C', str(root), 'ls-tree', '-r', revision, '--', 'm1max'],
                      text=True, capture_output=True).stdout.splitlines()
    count = 0
    for entry in listing:
        meta, name = entry.split('\t', 1)
        mode, kind, expected = meta.split()
        rel = Path(name).relative_to('m1max')
        if kind != 'blob' or mode != '100644' or not (rel.suffix in ('.c', '.h', '.m', '.metal') or rel.name == 'Makefile'):
            continue
        source = tree / 'm1max' / rel
        if not source.is_file() or source.is_symlink():
            raise ValueError(f'missing or invalid stock source: {rel}')
        actual = command(['/usr/bin/git', 'hash-object', str(source)], text=True, capture_output=True).stdout.strip()
        if actual != expected:
            raise ValueError(f'stock source differs from {revision}: {rel}')
        count += 1
    if not count:
        raise ValueError('no stock source inputs found')


def build(tree: Path, output: Path, edited: bool, stock_archive_revision: str | None = None) -> dict:
    source = tree / "m1max"
    needed = [source / x for x in OBJECTS]
    missing = [str(x) for x in needed if not x.is_file()]
    if missing:
        raise RuntimeError("Build the specified worktree first. Missing " + ", ".join(missing))
    output.mkdir(parents=True, exist_ok=True)
    exe = output / "fixture"
    cmd = ["/usr/bin/cc", "-O2", "-mcpu=native", "-std=c99", "-I", str(source)]
    if edited:
        cmd.append("-DLESSTHINK_ENGINE=1")
    cmd += [str(HERE / "test_disabled.c"), *(str(x) for x in needed),
            "-Wl,-dead_strip", "-o", str(exe), "-lm", "-pthread",
            "-framework", "Foundation", "-framework", "Metal", "-framework", "Accelerate"]
    command(cmd)
    if stock_archive_revision:
        verify_archived_stock(tree, stock_archive_revision)
        commit = command(['/usr/bin/git', '-C', str(HERE.parents[1]), 'rev-parse', stock_archive_revision + '^{commit}'], text=True, capture_output=True).stdout.strip()
        dirty = ''
    else:
        commit = command(["/usr/bin/git", "-C", str(tree), "rev-parse", "HEAD"],
                         text=True, capture_output=True).stdout.strip()
        dirty = command(["/usr/bin/git", "-C", str(tree), "status", "--porcelain", "--untracked-files=no"],
                        text=True, capture_output=True).stdout
    return {"commit": commit, "dirty": bool(dirty), "fixture_sha256": digest(exe),
            "kernel_sha256": digest(source / "kernels.metal"),
            "objects_sha256": {p.name: digest(p) for p in needed}}


def read_fixture(path: Path) -> dict:
    blob = path.read_bytes()
    view = memoryview(blob)
    pos = 0

    def ints(count: int) -> tuple[int, ...]:
        nonlocal pos
        if count < 0 or pos + 4 * count > len(view):
            raise ValueError("truncated fixture output")
        result = struct.unpack_from("<" + "i" * count, view, pos)
        pos += 4 * count
        return result

    def words() -> tuple[int, ...]:
        return ints(ints(1)[0])

    magic, vocab = ints(2)
    if magic != 0x3154444c or not 0 < vocab < 1000000:
        raise ValueError("bad fixture header")
    prompt, suffix = words(), words()
    snapshots = []
    for _ in range(3):
        end = pos + vocab * 4
        if end > len(view):
            raise ValueError("truncated logits")
        values = array.array("f")
        values.frombytes(view[pos:end])
        if sys.byteorder != "little":
            values.byteswap()
        if any(not math.isfinite(v) for v in values):
            raise ValueError("nonfinite logits")
        snapshots.append(values)
        pos = end
    generated = words()
    if pos != len(view) or len(suffix) != 4 or len(generated) != 8:
        raise ValueError("invalid fixture output length")
    return {"prompt": prompt, "suffix": suffix, "generated": generated, "logits": snapshots}


def distance(a: array.array, b: array.array) -> dict:
    if len(a) != len(b):
        raise ValueError("vocabulary changed")
    maximum, squares = 0.0, 0.0
    for x, y in zip(a, b):
        d = abs(x - y)
        maximum = max(maximum, d)
        squares += d * d
    return {"max_abs": maximum, "rms": math.sqrt(squares / len(a))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", type=Path, required=True, help="clean built stock worktree or verified archive root")
    parser.add_argument("--stock-archive-revision", help="pinned commit for a source archive built inside the designated checkout")
    parser.add_argument("--edited", type=Path, required=True, help="built edited worktree")
    parser.add_argument("--pack", type=Path, required=True, help="verified model pack directory")
    parser.add_argument("--vector", type=Path, required=True, help="validated LessThink vector")
    parser.add_argument("--work", type=Path, required=True, help="scratch directory in designated checkout")
    parser.add_argument("--timeout", type=int, default=1800, help="per-process timeout in seconds")
    args = parser.parse_args()
    stock, edited, pack, vector, work = (p.resolve() for p in
                                         (args.stock, args.edited, args.pack, args.vector, args.work))
    if stock == edited or not (pack / CORE).is_file() or not vector.is_file():
        raise ValueError("expected distinct worktrees, an existing pack, and a direction vector")
    if work == stock or stock in work.parents or work == edited or work == edited / "m1max" or (edited / "m1max") in work.parents:
        raise ValueError("scratch must be outside source directories")
    if args.timeout <= 0:
        raise ValueError("timeout must be positive")
    work.mkdir(parents=True, exist_ok=True)
    if any((work / x).exists() for x in ("stock", "edited", "results.json")):
        raise ValueError("use a new scratch directory to preserve prior results")
    builds = {"stock": build(stock, work / "stock", False, args.stock_archive_revision),
              "edited": build(edited, work / "edited", True)}
    supported = {'f15e04dd6b9b0847fc329bbe9a204186867b2a3a',
                 'd7242879a81f0947ab35b7275ddf2179dc1ddf7f',
                 '385d65d8fb727555f5eed0dea88f6eca150f43e0'}
    if builds["stock"]["dirty"] or builds["stock"]["commit"] not in supported:
        raise ValueError("stock must be clean and pinned to f15e04d, d724287 or 385d65d")
    fixture_source_sha256 = digest(HERE / "test_disabled.c")
    outputs = {}
    for mode, tree, selection in (("stock", stock, "-"), ("disabled", edited, "-"),
                                  ("enabled", edited, str(vector))):
        executable = work / ("stock" if mode == "stock" else "edited") / "fixture"
        for iteration in range(2):
            label = f"{mode}-{iteration}"
            output = work / (label + ".bin")
            env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(work),
                   "TMPDIR": str(work), "DS4_ASSET_ROOT": str(tree / "m1max")}
            with (work / (label + ".stdout")).open("wb") as stdout, (work / (label + ".stderr")).open("wb") as stderr:
                command([str(executable), str(pack), str(output), selection], env=env,
                        cwd=work, stdout=stdout, stderr=stderr, timeout=args.timeout)
            outputs[label] = read_fixture(output)
    reference = outputs["stock-0"]
    for label, result in outputs.items():
        if result["prompt"] != reference["prompt"] or result["suffix"] != reference["suffix"]:
            raise ValueError(f"tokenization differs in {label}")
    names = ("prefill", "incremental", "full_prefill")
    repeatability = {name: distance(outputs["stock-0"]["logits"][i], outputs["stock-1"]["logits"][i])
                     for i, name in enumerate(names)}
    cross = {name: distance(outputs["stock-0"]["logits"][i], outputs["disabled-0"]["logits"][i])
             for i, name in enumerate(names)}
    disabled_repeat = {name: distance(outputs["disabled-0"]["logits"][i], outputs["disabled-1"]["logits"][i])
                       for i, name in enumerate(names)}
    # Compare each disabled run to each stock run, allowing the observed stock
    # repeat spread plus a small FP32 absolute floor. Each selected token must match.
    cross_all = {}
    passed = True
    for i, name in enumerate(names):
        distances = [distance(outputs[f"stock-{s}"]["logits"][i], outputs[f"disabled-{d}"]["logits"][i])
                     for s in range(2) for d in range(2)]
        max_distance = max(x["max_abs"] for x in distances)
        allowance = repeatability[name]["max_abs"] + 1e-6
        cross_all[name] = {"maximum_cross_run_abs": max_distance, "allowance": allowance}
        passed &= max_distance <= allowance
    token_match = all(outputs[f"stock-{i}"]["generated"] == outputs[f"disabled-{j}"]["generated"]
                      for i in range(2) for j in range(2))
    passed &= token_match
    path_spread = {mode: [distance(outputs[f"{mode}-{i}"]["logits"][1],
                                  outputs[f"{mode}-{i}"]["logits"][2]) for i in range(2)]
                   for mode in ("stock", "disabled", "enabled")}
    # This comparison is reported with its baseline instead of using an invented
    # tolerance for a changed model. It is an explicit human-review gate.
    result = {"pass_disabled": bool(passed), "token_match": token_match,
              "prompt_tokens": len(reference["prompt"]), "suffix_tokens": list(reference["suffix"]),
              "generated": {k: list(v["generated"]) for k, v in outputs.items()},
              "stock_repeat": repeatability, "disabled_repeat": disabled_repeat,
              "stock_to_disabled": cross, "disabled_acceptance": cross_all,
              "prefill_vs_incremental": path_spread,
              "prefill_vs_incremental_review_required": True,
              "pack": str(pack), "vector_sha256": digest(vector), "fixture_source_sha256": fixture_source_sha256,
              "builds": builds}
    (work / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"test_disabled: {exc}", file=sys.stderr)
        raise SystemExit(2)
