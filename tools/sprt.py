#!/usr/bin/env python3
"""A/B match between two Esper builds with a sequential stopping rule.

Plays the new build against the base build. Each opening is played twice
with colours swapped (a "pair"), and the two results are scored together,
which cancels most of the bias of an unbalanced opening. After every pair
the generalized SPRT (pentanomial model, logistic Elo, as fishtest and
fastchess use) decides between

    H0: new is no better than base by elo0     (reject the change)
    H1: new is better than base by elo1        (accept the change)

and the match stops as soon as the log-likelihood ratio leaves
[log(beta/(1-alpha)), log((1-beta)/alpha)], or at --max-games.

    python3 -I tools/sprt.py --new ./esper-new --base ./esper \
        --tc 8+0.08 --concurrency 4 --elo0 0 --elo1 5

Openings: --openings FILE (one FEN per line), or a set generated from short
random playouts of the base engine, kept when the base engine's own eval
is close to level. --save-openings writes the set so later runs reuse it.

Each engine runs with one thread and a 16 MB hash. Clocks are kept by this
script: an engine that exceeds its time loses.

Engines do not ponder unless --ponder is given. Then both think on the
opponent's time about the reply they expect, and get `ponderhit` if it comes.
A game then keeps two cores busy instead of one: halve --concurrency.

A progress line is printed every --report seconds (default 30): games played,
score, Elo estimate with its 95% interval, the LLR and how far it has moved
toward a decision, the pace, and the time left to the game limit.

--state FILE saves the tally after every pair; rerunning with the same
--state, engines and time control continues where the last run stopped.

Requires python-chess.
"""
import argparse
import json
import math
import os
import queue
import random
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine

# Ponder is set by whichever Player class runs the engine.
BASE_OPTIONS = {"Threads": 1, "Hash": 16}


# ---------------------------------------------------------------- statistics



def end_reason(board):
    """Why the game is over (Board.outcome() needs python-chess 1.0+)."""
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient_material"
    if board.can_claim_fifty_moves() or board.is_seventyfive_moves():
        return "fifty_moves"
    return "threefold_repetition"

def ply_of(board):
    """Half-moves since the start of the game (Board.ply() needs python-chess 1.0+)."""
    return 2 * (board.fullmove_number - 1) + (board.turn == chess.BLACK)

def expected_score(elo):
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def pair_stats(penta):
    """Mean and variance of the per-pair score (0, .25, .5, .75, 1)."""
    n = sum(penta)
    if n == 0:
        return 0.5, 0.0, 0
    mu = sum(i / 4.0 * c for i, c in enumerate(penta)) / n
    var = sum(c * (i / 4.0 - mu) ** 2 for i, c in enumerate(penta)) / n
    return mu, var, n


def llr(penta, elo0, elo1):
    """GSPRT log-likelihood ratio (normal approximation on pair scores)."""
    mu, var, n = pair_stats(penta)
    if n < 2 or var <= 0:
        return 0.0
    s0, s1 = expected_score(elo0), expected_score(elo1)
    return n * (s1 - s0) * (2 * mu - s0 - s1) / (2 * var)


def elo_estimate(penta):
    """Elo difference and 95% interval from the pair scores."""
    mu, var, n = pair_stats(penta)
    if n < 2:
        return 0.0, float("inf")

    def to_elo(s):
        s = min(max(s, 1e-6), 1 - 1e-6)
        return -400.0 * math.log10(1.0 / s - 1.0)
    se = math.sqrt(var / n)
    lo, hi = to_elo(mu - 1.96 * se), to_elo(mu + 1.96 * se)
    return to_elo(mu), (hi - lo) / 2


# ------------------------------------------------------------------ openings

def generate_openings(engine_path, count, seed, plies=8, max_eval=120):
    rng = random.Random(seed)
    eng = chess.engine.SimpleEngine.popen_uci(engine_path)
    eng.configure(BASE_OPTIONS)
    seen, out = set(), []
    try:
        while len(out) < count:
            b = chess.Board()
            for _ in range(plies):
                moves = list(b.legal_moves)
                if not moves:
                    break
                b.push(rng.choice(moves))
            if b.is_game_over() or b.fen() in seen:
                continue
            info = eng.analyse(b, chess.engine.Limit(depth=7))
            score = info["score"].white().score(mate_score=100000)
            if abs(score) <= max_eval:
                seen.add(b.fen())
                out.append(b.fen())
    finally:
        eng.quit()
    return out


# --------------------------------------------------------------------- games

# Engines that are running, so `run` can end any that are left at exit.
ENGINES = set()


class Player:
    def __init__(self, path, options):
        self.path, self.options = path, options
        self.engine = None

    def start(self):
        self.engine = chess.engine.SimpleEngine.popen_uci(self.path)
        ENGINES.add(self.engine)
        self.engine.configure(self.options)

    def restart(self):
        self.quit()
        ENGINES.discard(self.engine)
        self.start()

    def quit(self):
        try:
            self.engine.quit()
            ENGINES.discard(self.engine)
        except Exception:
            pass

    def new_game(self):
        self.engine.protocol.send_line("ucinewgame")

    def play(self, board, clocks, inc_s, nodes=None):
        """The engine's move, and its score (None if it gave none)."""
        if nodes:
            limit = chess.engine.Limit(nodes=nodes)
        else:
            limit = chess.engine.Limit(white_clock=clocks[chess.WHITE], black_clock=clocks[chess.BLACK],
                                       white_inc=inc_s, black_inc=inc_s)
        res = self.engine.play(board, limit, info=chess.engine.INFO_SCORE)
        return res.move, res.info.get("score")

    def ponder(self, board, clocks, inc_s):
        """Called after the engine's move is on the board: it does not ponder."""


class PonderPlayer(Player):
    """An engine that thinks on the opponent's time.

    It talks UCI itself: python-chess before 1.0 never sends `ponderhit` (it
    stops the ponder search and starts again even when the guess was right),
    and later ones only do under conditions of their own.
    """
    # How long past its clock an engine may be silent before it counts as hung.
    PATIENCE = 10.0

    def __init__(self, path, options):
        super().__init__(path, options)
        self.guess = None       # the engine's expected reply to its last move
        self.pondering = None   # the position it is pondering, as sent
        self.guesses = self.hits = 0

    def start(self):
        self.guess = self.pondering = None
        self.lines = lines = queue.Queue()
        self.engine = engine = subprocess.Popen([self.path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                text=True, bufsize=1)
        ENGINES.add(engine)

        def read():
            for line in engine.stdout:
                lines.put(line.strip())
            lines.put(None)
        threading.Thread(target=read, daemon=True).start()
        self.send("uci")
        known = set()
        for line in self.until("uciok"):
            if line.startswith("option name "):
                known.add(line[len("option name "):].split(" type ")[0].lower())
        for name, value in {**self.options, "Ponder": True}.items():
            if name.lower() not in known:
                raise chess.engine.EngineError(f"{self.path} has no option {name}")
            self.send(f"setoption name {name} value {str(value).lower() if isinstance(value, bool) else value}")
        self.send("isready")
        self.until("readyok")

    def quit(self):
        try:
            self.send("quit")
            self.engine.wait(5)
        except Exception:
            self.engine.kill()
        ENGINES.discard(self.engine)

    def send(self, line):
        try:
            self.engine.stdin.write(line + "\n")
            self.engine.stdin.flush()
        except (OSError, ValueError) as e:
            raise chess.engine.EngineTerminatedError(f"engine gone: {e}")

    def until(self, word, patience=PATIENCE):
        """The engine's lines up to the one starting with `word`, that included."""
        out, deadline = [], time.monotonic() + patience
        while True:
            try:
                line = self.lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                raise chess.engine.EngineError(f"no {word} from the engine")
            if line is None:
                self.lines.put(None)
                raise chess.engine.EngineTerminatedError("engine process died")
            out.append(line)
            if line.split(" ", 1)[0] == word:
                return out

    def stop_pondering(self):
        if self.pondering is not None:
            self.pondering = None
            self.send("stop")
            self.until("bestmove")

    def new_game(self):
        self.stop_pondering()
        self.guess = None
        self.send("ucinewgame")
        self.send("isready")
        self.until("readyok")

    @staticmethod
    def position(board):
        """The `position` command, with the moves played (for repetitions)."""
        moves = " ".join(m.uci() for m in board.move_stack)
        return f"position fen {board.root().fen()}" + (f" moves {moves}" if moves else "")

    @staticmethod
    def go(clocks, inc_s, ponder=False):
        w, b = (max(1, int(clocks[c] * 1000)) for c in (chess.WHITE, chess.BLACK))
        inc = int(inc_s * 1000)
        return f"go {'ponder ' if ponder else ''}wtime {w} btime {b} winc {inc} binc {inc}"

    def play(self, board, clocks, inc_s, nodes=None):
        position = self.position(board)
        if self.pondering == position:
            self.pondering = None
            self.hits += 1
            self.send("ponderhit")
        else:
            self.stop_pondering()
            self.send(position)
            self.send(self.go(clocks, inc_s))
        lines = self.until("bestmove", clocks[board.turn] + self.PATIENCE)
        score = None
        for line in lines:
            t = line.split()
            if t[0] == "info" and "score" in t and "string" not in t:
                kind, value = t[t.index("score") + 1:][:2]
                score = chess.engine.Cp(int(value)) if kind == "cp" else chess.engine.Mate(int(value))
        t = lines[-1].split()
        try:
            move = chess.Move.from_uci(t[1])
            self.guess = chess.Move.from_uci(t[3]) if len(t) > 3 and t[2] == "ponder" else None
        except (IndexError, ValueError):
            raise chess.engine.EngineError(f"cannot read {lines[-1]!r}")
        return move, None if score is None else chess.engine.PovScore(score, board.turn)

    def ponder(self, board, clocks, inc_s):
        """Start on the expected reply to the move just made (on `board`)."""
        if self.guess is None or self.guess not in board.legal_moves:
            return
        after = board.copy()
        after.push(self.guess)
        if after.is_game_over():
            return
        self.guesses += 1
        self.pondering = self.position(after)
        self.send(self.pondering)
        self.send(self.go(clocks, inc_s, ponder=True))


def play_game(fen, white, black, base_s, inc_s, max_plies=400, nodes=None, chess960=False):
    """Returns (result for white: 1, 0.5 or 0; reason).

    With chess960 the board follows Chess960 castling rules, and python-chess
    turns UCI_Chess960 on in both engines (it manages that option itself, from
    the board) and exchanges castling moves as the king taking its own rook.
    """
    board = chess.Board(fen, chess960=chess960)
    clocks = {chess.WHITE: base_s, chess.BLACK: base_s}
    players = {chess.WHITE: white, chess.BLACK: black}
    for p in players.values():
        p.new_game()
    big = {chess.WHITE: 0, chess.BLACK: 0}   # consecutive |eval| >= 1000 for side to move
    level = 0                                  # consecutive near-zero evals
    while True:
        if board.is_game_over(claim_draw=True):
            r = board.result(claim_draw=True)
            return {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5), end_reason(board)
        if ply_of(board) >= max_plies:
            return 0.5, "max plies"
        side = board.turn
        t0 = time.monotonic()
        try:
            move, score = players[side].play(board, clocks, inc_s, nodes)
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError) as e:
            players[side].restart()
            return (0.0 if side == chess.WHITE else 1.0), f"engine error: {e}"
        used = time.monotonic() - t0
        clocks[side] -= used
        if clocks[side] < 0 and not nodes:
            return (0.0 if side == chess.WHITE else 1.0), "time forfeit"
        clocks[side] += inc_s
        if move is None or move not in board.legal_moves:
            return (0.0 if side == chess.WHITE else 1.0), f"illegal move {move}"

        # Adjudication: both sides agree the game is decided, or long dead draw.
        if score is not None:
            cp = score.pov(side).score(mate_score=100000)
            big[side] = big[side] + 1 if abs(cp) >= 1000 else 0
            if big[chess.WHITE] >= 4 and big[chess.BLACK] >= 4:
                white_cp = score.white().score(mate_score=100000)
                return (1.0 if white_cp > 0 else 0.0), "adjudicated win"
            level = level + 1 if abs(cp) <= 10 and ply_of(board) >= 80 else 0
            if level >= 10:
                return 0.5, "adjudicated draw"
        board.push(move)
        try:
            players[side].ponder(board, clocks, inc_s)
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError) as e:
            players[side].restart()
            return (0.0 if side == chess.WHITE else 1.0), f"engine error: {e}"


# ---------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", required=True, help="engine under test")
    ap.add_argument("--base", required=True, help="reference engine")
    ap.add_argument("--tc", default="8+0.08", help="base+increment in seconds (default 8+0.08)")
    ap.add_argument("--nodes", type=int, help="search this many nodes per move instead of using a clock")
    ap.add_argument("--ponder", action="store_true",
                    help="both engines think on the opponent's time (a game then takes two cores per thread)")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--elo0", type=float, default=0.0)
    ap.add_argument("--elo1", type=float, default=5.0)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--max-games", type=int, default=20000)
    ap.add_argument("--openings", help="file with one FEN per line")
    ap.add_argument("--num-openings", type=int, default=400)
    ap.add_argument("--save-openings", help="write the opening set here")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--option", action="append", default=[], help="NAME=VALUE for both engines")
    ap.add_argument("--new-option", action="append", default=[], help="NAME=VALUE for the new engine")
    ap.add_argument("--base-option", action="append", default=[], help="NAME=VALUE for the base engine")
    ap.add_argument("--state", help="save progress here and resume from it")
    ap.add_argument("--report", type=float, default=30.0,
                    help="print a progress line every this many seconds (default 30; 0: only every 20 games)")
    args = ap.parse_args()
    # A relative path with forward slashes does not start on Windows.
    args.new, args.base = (os.path.abspath(e) if os.path.exists(e) else e for e in (args.new, args.base))

    if args.ponder and args.nodes:
        ap.error("--ponder needs a clock: it cannot be used with --nodes")
    make_player = PonderPlayer if args.ponder else Player

    base_s, inc_s = (float(x) for x in args.tc.split("+"))

    def opts(extra):
        o = dict(BASE_OPTIONS)
        for kv in args.option + extra:
            k, v = kv.split("=", 1)
            o[k] = v
        return o
    new_opts, base_opts = opts(args.new_option), opts(args.base_option)

    if args.openings:
        with open(args.openings) as f:
            openings = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    else:
        print(f"generating {args.num_openings} openings...", flush=True)
        openings = generate_openings(args.base, args.num_openings, args.seed)
    if args.save_openings:
        with open(args.save_openings, "w") as f:
            f.write("\n".join(openings) + "\n")
    random.Random(args.seed).shuffle(openings)

    lower = math.log(args.beta / (1 - args.alpha))
    upper = math.log((1 - args.beta) / args.alpha)
    penta = [0] * 5       # pairs scoring 0, 0.5, 1, 1.5, 2 for the new engine
    wdl = [0, 0, 0]       # new engine's wins, draws, losses
    reasons = {}
    lock = threading.Lock()
    stop = threading.Event()
    next_pair = [0]
    done = set()          # pair indices already played (pairs finish out of order)
    signature = {"new": os.path.abspath(args.new), "base": os.path.abspath(args.base), "tc": args.tc, "nodes": args.nodes,
                 "elo0": args.elo0, "elo1": args.elo1, "new_opts": new_opts, "base_opts": base_opts,
                 "openings": len(openings), "seed": args.seed}
    if args.ponder:  # only then, so that older state files still match
        signature["ponder"] = True
    cores = 2 * args.concurrency * max(int(o["Threads"]) for o in (new_opts, base_opts))
    if args.ponder and cores > (os.cpu_count() or cores):
        print(f"WARNING: pondering, these games want {cores} cores and there are {os.cpu_count()}: "
              "lower --concurrency", file=sys.stderr)
    guesses = {"new": [0, 0], "base": [0, 0]}  # ponder hits and guesses
    if args.state and os.path.exists(args.state):
        with open(args.state) as f:
            saved = json.load(f)
        if saved.get("signature") != signature:
            sys.exit(f"{args.state} belongs to a different match; remove it or use another --state")
        penta, wdl, reasons = saved["penta"], saved["wdl"], saved["reasons"]
        done.update(saved["done"])
        print(f"resuming after {sum(wdl)} games", flush=True)

    def save_state():
        if not args.state:
            return
        tmp = args.state + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"signature": signature, "penta": penta, "wdl": wdl, "reasons": reasons,
                       "done": sorted(done)}, f)
        os.replace(tmp, args.state)
    verdict = [None]
    started = time.monotonic()
    games_at_start = sum(wdl)

    def clock(seconds):
        seconds = int(seconds)
        h, m, sec = seconds // 3600, seconds // 60 % 60, seconds % 60
        return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"

    def status():
        """One progress line. Call with the lock held."""
        games = sum(wdl)
        elapsed = time.monotonic() - started
        line = f"[{clock(elapsed)}] games {games:5d}/{args.max_games}  W {wdl[0]} D {wdl[1]} L {wdl[2]}"
        if games:
            elo, err = elo_estimate(penta)
            l = llr(penta, args.elo0, args.elo1)
            # How far the LLR has travelled toward the bound it is heading for.
            toward = f"{100 * l / upper:.0f}% to accept" if l >= 0 else f"{100 * l / lower:.0f}% to reject"
            line += (f"  score {100 * (wdl[0] + 0.5 * wdl[1]) / games:.1f}%  elo {elo:+.1f} +/- {err:.1f}"
                     f"  LLR {l:+.2f} [{lower:.2f}, {upper:.2f}] ({toward})  penta {penta}")
        played = games - games_at_start
        if played and elapsed > 0:
            rate = played / elapsed
            line += f"  {60 * rate:.1f} games/min, game limit in {clock((args.max_games - games) / rate)}"
        return line

    finished = threading.Event()

    def reporter():
        while not finished.wait(args.report):
            with lock:
                print(status(), flush=True)

    print(f"new {args.new}\nbase {args.base}\n{f"nodes {args.nodes}" if args.nodes else f"tc {args.tc}"}{", pondering" if args.ponder else ""}, {len(openings)} openings, "
          f"SPRT elo0={args.elo0} elo1={args.elo1} alpha={args.alpha} beta={args.beta} "
          f"bounds [{lower:.2f}, {upper:.2f}]", flush=True)

    def worker():
        new, base = make_player(args.new, new_opts), make_player(args.base, base_opts)
        new.start()
        base.start()
        try:
            while not stop.is_set():
                with lock:
                    while next_pair[0] in done:
                        next_pair[0] += 1
                    i = next_pair[0]
                    next_pair[0] += 1
                    if sum(wdl) >= args.max_games or 2 * i >= 2 * len(openings) * 50:
                        return
                fen = openings[i % len(openings)]
                r1, why1 = play_game(fen, new, base, base_s, inc_s, nodes=args.nodes)          # new as white
                r2, why2 = play_game(fen, base, new, base_s, inc_s, nodes=args.nodes)          # new as black
                # Say which engine lost on time or broke down.
                if why1.startswith(("time forfeit", "engine error", "illegal")):
                    why1 += " (new)" if r1 == 0.0 else " (base)"
                if why2.startswith(("time forfeit", "engine error", "illegal")):
                    why2 += " (new)" if r2 == 1.0 else " (base)"
                s1, s2 = r1, 1.0 - r2
                with lock:
                    if stop.is_set():
                        return
                    done.add(i)
                    penta[int(round((s1 + s2) * 2))] += 1
                    for s in (s1, s2):
                        wdl[0 if s == 1 else 1 if s == 0.5 else 2] += 1
                    for why in (why1, why2):
                        reasons[why] = reasons.get(why, 0) + 1
                    save_state()
                    l = llr(penta, args.elo0, args.elo1)
                    games = sum(wdl)
                    if (args.report <= 0 and games % 20 == 0) or l <= lower or l >= upper:
                        print(status(), flush=True)
                    if l >= upper:
                        verdict[0] = "H1 accepted: the new build is stronger"
                        stop.set()
                    elif l <= lower:
                        verdict[0] = "H0 accepted: no improvement shown"
                        stop.set()
        finally:
            new.quit()
            base.quit()
            if args.ponder:
                with lock:
                    for name, p in (("new", new), ("base", base)):
                        guesses[name][0] += p.hits
                        guesses[name][1] += p.guesses

    if args.report > 0:
        threading.Thread(target=reporter, daemon=True).start()
    with ThreadPoolExecutor(args.concurrency) as ex:
        futures = [ex.submit(worker) for _ in range(args.concurrency)]
    finished.set()
    # A worker that died (engine failed to start, crashed...) must not pass silently.
    errors = [f.exception() for f in futures if f.exception()]
    if errors and not sum(wdl):
        sys.exit(f"match failed: {errors[0]!r}")
    for e in errors:
        print(f"WARNING: a worker stopped: {e!r}", file=sys.stderr)

    elo, err = elo_estimate(penta)
    games = sum(wdl)
    print(f"\nfinal: {games} games  W {wdl[0]} D {wdl[1]} L {wdl[2]}  penta {penta}  "
          f"elo {elo:+.1f} +/- {err:.1f}  LLR {llr(penta, args.elo0, args.elo1):+.2f}")
    print("result: " + (verdict[0] or "inconclusive (game limit reached)"))
    print("terminations: " + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])))
    if args.ponder:
        print("ponder hits: " + ", ".join(f"{n} {h} of {g} ({100 * h / max(g, 1):.0f}%)" for n, (h, g) in guesses.items()))
    forfeits = sum(v for k, v in reasons.items() if k.startswith("time forfeit"))
    if forfeits:
        print(f"WARNING: {forfeits} games lost on time", file=sys.stderr)


def run():
    """Runs the match, then ends the process without waiting for threads.

    python-chess gives every engine a thread with its own event loop. On Windows
    that loop's shutdown can wait forever after the engine has gone (seen with
    Python 3.15), which left this script alive long after it printed its result.
    """
    code = 0
    try:
        main()
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            code = 1
        else:
            code = e.code or 0
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        code = 130
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        # Engines that were not told to quit (an interrupt, an error) go too.
        for engine in list(ENGINES):
            try:
                (engine if isinstance(engine, subprocess.Popen) else engine.protocol.transport).kill()
            except Exception:
                pass
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


if __name__ == "__main__":
    run()
