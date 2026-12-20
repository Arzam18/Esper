#!/usr/bin/env python3
"""Compare how many nodes networks need to find the right move.

    python tools/solvenodes.py build sample.txt --engine ENGINE \\
        --net a.esprnet --net b.esprnet --out suites.epd
    python tools/solvenodes.py run suites.epd --engine ENGINE \\
        --net a.esprnet --net b.esprnet --csv results.csv

The same engine searches with each network, so only the network differs. Node
counts are from one thread and repeatable, so other load on the machine does
not change them.

`build` picks positions from `esper-trainer sample` output, half of them king
attacks, in two steps that treat every network given the same way:

  1. a short search (--quick nodes) must show the position is not trivial: some
     network changes its mind after --easy nodes, or the networks disagree;
  2. a long search (--deep nodes, two lines) with every network must give the
     same move, at least --gap centipawns better than the second.

`run` searches each position for --nodes and records when the best move became
the right one and stayed there ("settled"). The first network is the baseline:
each other one gets the geometric mean of its nodes over the baseline's, with a
95% bootstrap interval. An unsolved position counts as --nodes, so the true
ratio is further from 1 than shown when many are unsolved.

Compare only networks that took part in `build`: positions are picked for being
slow for those, which flatters any other network.

Needs numpy and chess.
"""
import argparse
import csv
import random
import re
import subprocess
import sys
import threading
from pathlib import Path

import chess
import numpy as np

FLOOR = 1000  # a move found sooner counts as this many nodes: below it is noise
INFO = re.compile(r"^info depth (\d+) .*?multipv (\d+) score (cp|mate) (-?\d+).*? nodes (\d+) .*? pv (\S+)")


class Result:
    __slots__ = ("best", "changes", "gap")

    def settled(self, move):
        """Nodes after which `move` was the best move to the end, or None."""
        if self.best != move or not self.changes or self.changes[-1][1] != move:
            return None
        return self.changes[-1][0]

    def first(self, move):
        return next((n for n, m in self.changes if m == move), None)

    def at(self, nodes):
        """The best move after `nodes`."""
        found = None
        for n, m in self.changes:
            if n > nodes:
                break
            found = m
        return found


def search_one(engine, fen, nodes):
    engine.stdin.write(f"ucinewgame\nposition fen {fen}\ngo nodes {nodes}\n")
    engine.stdin.flush()
    result, scores = Result(), {}
    result.changes = []
    for line in engine.stdout:
        if line.startswith("bestmove"):
            result.best = line.split()[1]
            break
        m = INFO.match(line)
        if not m:
            continue
        depth, pv, kind, value, count, move = m.groups()
        value = int(value)
        if kind == "mate":
            value = (100000 - abs(value)) * (1 if value > 0 else -1)
        if pv == "1" and (not result.changes or result.changes[-1][1] != move):
            result.changes.append((int(count), move))
        if "bound" not in line:
            scores[pv] = (int(depth), value)
    else:
        raise RuntimeError(f"engine stopped on {fen}")
    # Both lines must come from the same depth to be compared.
    one, two = scores.get("1"), scores.get("2")
    result.gap = one[1] - two[1] if one and two and one[0] - two[0] in (0, 1) else None
    return result


def search_all(args, net, fens, nodes, multipv, label):
    """Search every FEN with one network; results in order."""
    results, errors = [None] * len(fens), []
    todo, lock, done = iter(range(len(fens))), threading.Lock(), [0]

    def worker():
        flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        engine = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1, creationflags=flags)
        try:
            engine.stdin.write(f"uci\nsetoption name Threads value 1\nsetoption name Hash value {args.hash}\n"
                               f"setoption name MultiPV value {multipv}\n"
                               f"setoption name EvalFile value {Path(net).resolve()}\nisready\n")
            engine.stdin.flush()
            loaded = False
            for line in engine.stdout:
                loaded |= "loaded network" in line
                if line.startswith("readyok"):
                    break
            if not loaded:
                raise RuntimeError(f"{net} did not load")
            while not errors:
                with lock:
                    i = next(todo, None)
                if i is None:
                    break
                results[i] = search_one(engine, fens[i], nodes)
                with lock:
                    done[0] += 1
                    if done[0] % max(1, len(fens) // 10) == 0:
                        print(f"  {label} {Path(net).stem}: {done[0]}/{len(fens)}", flush=True)
            engine.stdin.write("quit\n")
            engine.stdin.flush()
            engine.wait(10)
        except Exception as e:
            errors.append(e)
        finally:
            engine.kill()

    threads = [threading.Thread(target=worker) for _ in range(min(args.workers, len(fens)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise SystemExit(f"search failed: {errors[0]}")
    return results


def attacked_side(board):
    """Whether either side has its queen and another piece near the enemy king."""
    for side in chess.COLORS:
        king = board.king(not side)
        near = [p for p in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
                for s in board.pieces(p, side) if chess.square_distance(s, king) <= 3]
        if chess.QUEEN in near and len(near) >= 2:
            return True
    return False


def build(args):
    rng = random.Random(args.seed)
    with open(args.sample) as f:
        lines = f.readlines()
    rng.shuffle(lines)
    want = {True: args.candidates // 2, False: args.candidates - args.candidates // 2}
    fens, attack, seen = [], [], set()
    for line in lines:
        fen, score = (x.strip() for x in line.split("|")[:2])
        if abs(int(score)) > args.max_score or fen in seen:
            continue
        board = chess.Board(fen)
        if not board.is_valid() or board.legal_moves.count() < 5:
            continue
        kind = attacked_side(board)
        if want[kind]:
            want[kind] -= 1
            seen.add(fen)
            fens.append(fen)
            attack.append(kind)
        if not any(want.values()):
            break
    del lines
    print(f"{len(fens)} candidates, {sum(attack)} king attacks", flush=True)

    quick = [search_all(args, net, fens, args.quick, 1, "quick") for net in args.net]
    keep = [i for i in range(len(fens))
            if len({r[i].best for r in quick}) > 1 or any(r[i].at(args.easy) != r[i].best for r in quick)]
    print(f"{len(keep)} are not trivial", flush=True)
    if args.max_deep and len(keep) > args.max_deep:
        keep = sorted(rng.sample(keep, args.max_deep))
        print(f"{len(keep)} of them go on", flush=True)

    answer = {}
    for net in args.net:
        found = search_all(args, net, [fens[i] for i in keep], args.deep, 2, "deep")
        left = []
        for i, r in zip(keep, found):
            if r.gap is not None and r.gap >= args.gap and answer.setdefault(i, r.best) == r.best:
                left.append(i)
        keep = left
        print(f"{len(keep)} left after {Path(net).stem}", flush=True)

    with open(args.out, "w", newline="\n") as f:
        f.write(f"# Built by tools/solvenodes.py: {args.deep} nodes, gap {args.gap} cp, networks "
                + ", ".join(Path(n).stem for n in args.net) + "\n")
        for n, i in enumerate(keep, 1):
            board = chess.Board(fens[i])
            move = chess.Move.from_uci(answer[i])
            f.write(f'{board.epd()} bm {board.san(move)}; id "SN.{n:04}"; c0 "{"attack" if attack[i] else "other"}";\n')
    print(f"{len(keep)} positions, {sum(attack[i] for i in keep)} king attacks, in {args.out}")


def groups_of(board, move):
    yield "all"
    yield "king attack" if attacked_side(board) else "no king attack"
    if board.is_capture(move) or move.promotion:
        yield "capture or promotion"
    elif board.gives_check(move):
        yield "quiet check"
    else:
        yield "quiet move"
    pieces = chess.popcount(board.occupied)
    yield "opening/middlegame (>20 pieces)" if pieces > 20 else "endgame-ish (<=12 pieces)" if pieces <= 12 else "13-20 pieces"


def ratio(a, b, rng):
    """Geometric mean of b/a and its 95% bootstrap interval."""
    d = np.log(b / a)
    means = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
    return np.exp([d.mean(), *np.percentile(means, [2.5, 97.5])])


def run(args):
    boards, moves, ids = [], [], []
    for line in Path(args.epd).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        board, ops = chess.Board.from_epd(line)
        if len(ops.get("bm", [])) != 1:
            continue  # several right answers, or only a move to avoid
        boards.append(board)
        moves.append(ops["bm"][0])
        ids.append(ops.get("id", str(len(ids) + 1)))
    names = [Path(n).stem for n in args.net]
    fens = [b.fen() for b in boards]
    print(f"{len(fens)} positions, {args.nodes} nodes, hash {args.hash} MB", flush=True)
    settled, first = [], []
    for net in args.net:
        found = search_all(args, net, fens, args.nodes, 1, "run")
        # Castling may be written either way, so compare parsed moves.
        uci = [next((m for m in {x for _, x in r.changes} | {r.best} if b.parse_uci(m) == mv), mv.uci())
               for r, b, mv in zip(found, boards, moves)]
        settled.append([r.settled(u) for r, u in zip(found, uci)])
        first.append([r.first(u) for r, u in zip(found, uci)])

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "fen", "move"] + [f"{n} {k}" for n in names for k in ("settled", "first")])
            for i in range(len(fens)):
                w.writerow([ids[i], fens[i], moves[i].uci()] + [x[i] for n in range(len(names)) for x in (settled[n], first[n])])

    def clip(rows):
        return np.array([[min(max(x, FLOOR), args.nodes) if x is not None else args.nodes for x in r] for r in rows], float)

    s, f1 = clip(settled), clip(first)
    ok = np.array([[x is not None for x in r] for r in settled])
    rng = np.random.default_rng(0)
    marks = [m for m in (10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000) if m < args.nodes] + [args.nodes]
    print("\nsolved and settled within:")
    print(f"{'':22}" + "".join(f"{m:>12,}" for m in marks))
    for n, name in enumerate(names):
        print(f"{name:22}" + "".join(f"{np.mean(ok[n] & (s[n] <= m)):>12.1%}" for m in marks))

    groups = {}
    for i, (b, m) in enumerate(zip(boards, moves)):
        for g in groups_of(b, m):
            groups.setdefault(g, []).append(i)
    for n in range(1, len(names)):
        print(f"\n{names[n]} nodes / {names[0]} nodes (above 1: {names[n]} is slower)")
        print(f"{'':34}{'count':>6}{'settled':>9}{'95%':>14}{'first':>8}{'faster':>8}{'slower':>8}")
        for g, idx in sorted(groups.items(), key=lambda x: (x[0] != "all", x[0])):
            idx = np.array(idx)
            mid, lo, hi = ratio(s[0][idx], s[n][idx], rng)
            fmid = ratio(f1[0][idx], f1[n][idx], rng)[0]
            print(f"{g:34}{len(idx):>6}{mid:>9.2f}{f'{lo:.2f}-{hi:.2f}':>14}{fmid:>8.2f}"
                  f"{np.sum(s[n][idx] < s[0][idx]):>8}{np.sum(s[n][idx] > s[0][idx]):>8}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="pick positions from a training-data sample")
    b.add_argument("sample")
    b.add_argument("--out", required=True)
    b.add_argument("--candidates", type=int, default=30000)
    b.add_argument("--max-score", type=int, default=1000, help="largest stored score, either side")
    b.add_argument("--quick", type=int, default=100_000)
    b.add_argument("--easy", type=int, default=5000)
    b.add_argument("--deep", type=int, default=5_000_000)
    b.add_argument("--max-deep", type=int, default=3000, help="most positions to search deeply (0: all)")
    b.add_argument("--gap", type=int, default=50)
    b.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run", help="measure nodes to solve")
    r.add_argument("epd")
    r.add_argument("--nodes", type=int, default=2_000_000)
    r.add_argument("--csv")
    for q in (b, r):
        q.add_argument("--engine", required=True)
        q.add_argument("--net", action="append", required=True, help="give one per network; the first is the baseline")
        q.add_argument("--hash", type=int, default=64)
        q.add_argument("--workers", type=int, default=30)
    args = p.parse_args()
    (build if args.command == "build" else run)(args)


if __name__ == "__main__":
    sys.exit(main())
