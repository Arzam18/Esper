#!/usr/bin/env python3
"""Find quiet training positions that a network misjudges.

    esper-trainer sample binpack=DATA.binpack out=sample.txt positions=2000000
    python tools/hardpos.py sample.txt --engine target/release/esper \\
        --net my.esprnet --second nn-f12a5c2e781c.nnue --out hard.txt

Every position's network output and stored search score become win
probabilities for the side to move. A position is "hard" when all of these hold:

  * the network is at least --error away from the score;
  * the game went the score's way: the side the network underrates won it, or
    the score is near equal (within --equal of 50%) and the game was drawn;
  * with --second, that network is at least --closer of the error nearer the
    score, so a static evaluation can see it and it is not only tactics. It
    should have been trained separately from the first.

"Attack" positions are those where the side the network underrates has a queen
and another piece (not a pawn) within three squares of the enemy king.

Needs numpy. Output lines: the sample's, then | network % | second % | score %.
"""
import argparse
import random
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

UNITS_PER_X = 400 * 2.7  # binpack score units per unit of network output before the sigmoid


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def evaluate(engine, net, fens, threads):
    """Raw network output for each FEN; NaN where the engine gives none."""
    with tempfile.TemporaryDirectory() as tmp:
        size = -(-len(fens) // threads)

        def shard(i):
            part = fens[i * size:(i + 1) * size]
            if not part:
                return []
            path = Path(tmp) / f"{i}.fen"
            path.write_text("\n".join(part) + "\n")
            script = f"setoption name EvalFile value {net}\nevalfile {path}\nquit\n"
            run = subprocess.run([engine], input=script, capture_output=True, text=True, check=True)
            lines = run.stdout.splitlines()
            if not any("loaded network" in l for l in lines):
                raise SystemExit(f"{net} did not load:\n{run.stdout[-500:]}")
            values = [float("nan") if l == "none" else int(l)
                      for l in lines if l == "none" or l.lstrip("-").isdigit()]
            if len(values) != len(part):
                raise SystemExit(f"{net}: {len(values)} evaluations for {len(part)} positions")
            return values

        with ThreadPoolExecutor(threads) as pool:
            return np.array([v for part in pool.map(shard, range(threads)) for v in part], float)


def output_scale(raw, target):
    """What to divide raw output by before the sigmoid: the value that fits the
    scores best. Fitted for every network, as one trained partly on results
    (wdl above 0) is more extreme than the scores throughout, which is not a
    misjudged position."""
    ok = ~np.isnan(raw)
    raw, target = raw[ok][:500_000], target[ok][:500_000]
    scales = np.geomspace(50, 4000, 200)
    return float(scales[np.argmin([np.mean((sigmoid(raw / s) - target) ** 2) for s in scales])])


def is_attack(fen, underrated_stm):
    board, stm = fen.split()[:2]
    white = (stm == "w") == underrated_stm
    pieces, sq = [], 0
    for c in board.replace("/", ""):
        if c.isdigit():
            sq += int(c)
        else:
            pieces.append((c, sq // 8, sq % 8))
            sq += 1
    kr, kf = next((r, f) for c, r, f in pieces if c == ("k" if white else "K"))
    near = [c.upper() for c, r, f in pieces
            if c.isupper() == white and c.upper() in "NBRQ" and max(abs(r - kr), abs(f - kf)) <= 3]
    return "Q" in near and len(near) >= 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sample")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--second")
    ap.add_argument("--out", required=True)
    ap.add_argument("--error", type=float, default=0.15)
    ap.add_argument("--equal", type=float, default=0.1)
    ap.add_argument("--closer", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--examples", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    lines = Path(a.sample).read_text().splitlines()
    rows = [l.split(" | ") for l in lines]
    fens = [r[0] for r in rows]
    score = np.array([int(r[1]) for r in rows], float)
    result = np.array([int(r[2]) for r in rows])
    target = sigmoid(score / UNITS_PER_X)

    raw = evaluate(a.engine, a.net, fens, a.threads)
    scale = output_scale(raw, target)
    p = sigmoid(raw / scale)
    err = target - p
    valid = ~np.isnan(p)
    total = int(valid.sum())

    def report(name, mask):
        print(f"{name:<44}{int(mask.sum()):>10}  {100 * mask.sum() / total:7.3f}%")

    print(f"{len(rows)} positions, {total} evaluated; {Path(a.net).name} scale {scale:.0f}, "
          f"mean error {100 * np.nanmean(np.abs(err)):.2f} points")
    for t in (0.05, 0.1, 0.15, 0.2, 0.3):
        report(f"network off by {100 * t:.0f}+ points", valid & (np.abs(err) >= t))

    off = valid & (np.abs(err) >= a.error)
    agrees = (result == np.sign(err)) | ((result == 0) & (np.abs(target - 0.5) <= a.equal))
    hard = off & agrees
    print(f"\nof those off by {100 * a.error:.0f}+:")
    report("the game agrees with the score", hard)

    p2 = np.full(len(rows), np.nan)
    if a.second:
        raw2 = evaluate(a.engine, a.second, fens, a.threads)
        scale2 = output_scale(raw2, target)
        p2 = sigmoid(raw2 / scale2)
        print(f"second network {Path(a.second).name}: scale {scale2:.0f}, "
              f"mean error {100 * np.nanmean(np.abs(target - p2)):.2f} points")
        hard &= (p2 - p) * np.sign(err) >= a.closer * np.abs(err)
        report("and the second network is closer: hard", hard)

    index = np.flatnonzero(hard)
    attack = np.array([is_attack(fens[i], err[i] > 0) for i in index], bool)
    rng = random.Random(a.seed)
    base = rng.sample(list(np.flatnonzero(valid)), min(100_000, total))
    base_share = np.mean([is_attack(fens[i], err[i] > 0) for i in base])
    print(f"\nattack on the king: {attack.sum()} of {len(index)} hard positions "
          f"({100 * attack.mean() if len(index) else 0:.1f}%), {100 * base_share:.1f}% of all positions")
    if len(index):
        print(f"network overrates the side to move in {100 * np.mean(err[index] < 0):.0f}% of them")

    def line(i):
        second = "-" if np.isnan(p2[i]) else f"{100 * p2[i]:.0f}"
        return f"{lines[i]} | {100 * p[i]:.0f} | {second} | {100 * target[i]:.0f}"

    Path(a.out).write_text("".join(line(i) + "\n" for i in index))
    print(f"wrote {a.out}")
    for name, pool in (("attack", index[attack]), ("other", index[~attack])):
        print(f"\n{name} examples (FEN | score | result | ply | move | network % | second % | score %):")
        for i in rng.sample(list(pool), min(a.examples // 2, len(pool))):
            print("  " + line(i))


if __name__ == "__main__":
    main()
