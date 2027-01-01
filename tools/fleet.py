#!/usr/bin/env python3
"""A/B matches between two Esper commits, and SPSA tuning, played on several machines at once.

Three parts, all in this file:

    hub     runs all the time on one machine every other can reach (a VPS). It
            queues tests, hands out opening pairs, collects results and applies
            the same stopping rule as tools/sprt.py (whose game playing and
            statistics this script uses). It needs no copy of the repository.
    work    runs on every machine that should play. It asks the hub for work,
            builds both commits itself (so the machines may differ in operating
            system and CPU) and plays. It serves one test after another.
    submit  run in the repository to start a test: it sends the hub the source
            of both commits and any files they need, then shows the progress.

Only the hub is connected to; machines behind a home router need no address of
their own. The hub listens on 127.0.0.1 unless told otherwise, and `--via` makes
`work`, `submit`, `status` and `stop` reach it through an SSH tunnel:

    vps$    python3 -I tools/fleet.py hub
    any$    python3 -I tools/fleet.py work --via me@vps --concurrency 8
    mac$    python3 -I tools/fleet.py submit --via me@vps --new my-branch --base main

The hub needs only this file, sprt.py and python-chess. It makes up a token on
its first start, prints it and keeps it in its --dir. With --via the other
commands read it from there over SSH; with --hub URL give it as --token or as
FLEET_TOKEN in the environment. `--new` and `--base` are anything git can name; the commits
need not be pushed anywhere. To compare two networks on one commit, give the
same commit twice and a file for one side: a value that starts with @ is a file
on the submitting machine, sent on to the workers:

    submit ... --new main --base main --nodes 100000 \
        --new-option EvalFile=@wdl25.esprnet --base-option EvalFile=@wdl75.esprnet

A search parameter of src/tune.rs is an option too (`--new-option T_LmrBase=696`):
workers send it as a raw setoption line before every game, so they need no
`--features tune` build.

More:

* tests wait in a queue and run one at a time, oldest first. `status` shows
  the queue and the last results, `stop ID` ends one. Ctrl-C in `submit` only
  stops watching: the test carries on;
* the hub keeps everything under --dir, saved after every pair, so it can be
  restarted. Submitting an unfinished test again carries on with it (a higher
  --max-games extends one that ran out of games);
* a worker needs Python with python-chess and a Rust toolchain. It keeps what
  it has built and downloaded under --cache, so only a new commit is built;
* a pair a worker took and never reported (it was stopped, or lost its
  connection) is given out again after --lease seconds, so workers can come
  and go while a test runs;
* with --ref-nps N a worker measures its speed with `bench` and scales the time
  control by N over its nodes per second, so a slow machine plays a
  proportionally longer clock. Without it every machine plays --tc as given;
* `submit --chess960` (or --variant chess960) plays Chess960: the openings
  are the 960 start positions unless --openings names a file of Chess960 FENs,
  and both engines run with UCI_Chess960 on. The hub needs a fleet.py that
  knows the variant, and every worker that should play a sprt.py that does
  too: an older hub is not sent the test, an older worker is not given it.

SPSA: `spsa` queues a tuning run of the src/tune.rs parameters of one commit
on the same hub, played by the same workers (one queue for both kinds):

    mac$    python3 -I tools/fleet.py spsa --via me@vps --commit my-branch \
                --params T_FutBase,T_LmrBase --pairs 20000 --tc 8+0.08

It is fishtest's asynchronous SPSA: each task a worker takes is a fresh random
perturbation of the parameters as they stand, a couple of game pairs of theta+
against theta-, and its result moves them when it is reported (see SpsaRun).
The starting values are read from src/tune.rs at the commit, in the profile of
the network the run uses (EvalFile); --start and --c override them per
parameter, --dry-run shows them. Workers need no `--features tune` build: the
engine takes the T_ options either way. The summary ends with the values as
src/tune.rs lines. `status`, `watch` and `stop` work for both kinds.

Book cleaning: `bookclean` hands a tools/bookclean.py pass to the same
workers (it takes the same options as that script, and --threads/--hash for
each worker's Stockfish). It walks the book here, sends the hub the positions
that need searching with their book moves and what --cache already knows, and
the workers settle them a few at a time with their own Stockfish (worker
option --stockfish; a worker without cargo can still take these). When the run
is done the same command fetches the searches into --cache and writes --out:

    mac$    python3 -I tools/fleet.py bookclean --via me@vps --reach 0.0001 --seed games/*.pgn

With --look (each move checked by searching past the replies to it) that takes
a few runs one after the other, which the command queues itself; the workers
need no update for it.

Ctrl-C only stops watching; run the command again to carry on or collect.

Safety: a worker builds and runs whatever source the hub hands it, and the
token is all that stands between the hub and anyone who can connect to it. Keep
the hub on 127.0.0.1 and use --via (or put it behind HTTPS); do not open its
port to the internet over plain HTTP.

Give a worker no more --concurrency than the machine has physical cores: an
engine starved of CPU loses on time. A worker watches what else its machine is
doing and plays only on the cores other programs leave free (none, while they
use them all), so it can share a machine with, say, a lichess bot; --spare N
keeps N more cores free, and --ignore-load turns this off. A test's result
names the workers that lost games on time.
"""
import argparse
import glob
import hashlib
import importlib.util
import io
import json
import math
import os
import platform
import random
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PORT = 8642
HEX = re.compile(r"\A[0-9a-f]{40,64}\Z")
# A file of the source larger than this travels by its content hash, not inside the source archive.
BIG_FILE = 1 << 20
# rustc flags of a build for the machine it runs on.
NATIVE = ["-C", "target-cpu=native"]
# What a test can ask for beyond what every fleet.py could always do. A worker
# names the ones it can do in the X-Can header of its requests, the hub lists
# its own in the answer to /have; a test that needs one is kept from the rest.
CAPABILITIES = ("chess960", "threads", "tunables")
VARIANTS = ("standard", "chess960")


def forfeit_warning(reasons, by_worker):
    """The lines that say how many games were lost on time, and on which workers."""
    forfeits = sum(v for k, v in reasons.items() if k.startswith("time forfeit"))
    if not forfeits:
        return []
    where = ", ".join(f"{n} {g}" for n, g in sorted(by_worker.items(), key=lambda kv: -kv[1]))
    return [f"  WARNING: {forfeits} games lost on time" + (f" ({where})" if where else "")]


def load_sprt():
    """tools/sprt.py as a module (python3 -I leaves the script's folder off the path)."""
    spec = importlib.util.spec_from_file_location("sprt", os.path.join(HERE, "sprt.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_bookclean():
    """tools/bookclean.py as a module."""
    spec = importlib.util.spec_from_file_location("bookclean", os.path.join(HERE, "bookclean.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clock(seconds):
    seconds = int(seconds)
    h, m, sec = seconds // 3600, seconds // 60 % 60, seconds % 60
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def engine_threads(spec):
    """The most search threads an engine of this test runs with."""
    return max([1] + [int(o.get("Threads", 1)) for o in spec.get("options", {}).values()])


def needs(spec):
    """The capabilities a worker must have to play this test."""
    wanted = {spec["variant"]} if spec.get("variant") else set()
    if engine_threads(spec) > 1:  # a worker has to play fewer games at once: an old one would not
        wanted.add("threads")
    # T_ options of a match go to the engine as raw setoption lines: an old worker would hand
    # them to python-chess, which refuses an option the engine does not list.
    if spec.get("kind", "sprt") != "spsa" and any(k.startswith("T_") for o in spec.get("options", {}).values() for k in o):
        wanted.add("tunables")
    return wanted


def chess960_start(n):
    """Chess960 start position number n (0..959, Scharnagl's numbering; 518 is the standard one)
    as a Shredder-FEN: the castling rights name the rooks' files."""
    rank = [None] * 8
    n, light = divmod(n, 4)
    rank[2 * light + 1] = "b"
    n, dark = divmod(n, 4)
    rank[2 * dark] = "b"
    n, queen = divmod(n, 6)
    free = [i for i in range(8) if rank[i] is None]
    rank[free[queen]] = "q"
    free = [i for i in range(8) if rank[i] is None]
    first, second = [(a, b) for a in range(5) for b in range(a + 1, 5)][n]
    rank[free[first]] = rank[free[second]] = "n"
    for i, piece in zip([i for i in range(8) if rank[i] is None], "rkr"):
        rank[i] = piece
    back = "".join(rank)
    rooks = "".join("abcdefgh"[i] for i in (back.rindex("r"), back.index("r")))  # king's side first
    return f"{back}/pppppppp/8/8/8/8/PPPPPPPP/{back.upper()} w {rooks.upper()}{rooks} - 0 1"


def write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


# -------------------------------------------------------------------------- hub

class Run:
    """One SPRT test on the hub: what is played, and the tally."""

    kind = "sprt"
    KEYS = ("elo0", "elo1", "alpha", "beta", "max_games")

    def __init__(self, hub, spec, saved=None):
        self.hub, self.spec, self.sprt = hub, spec, hub.sprt
        self.id = spec["id"]
        self.lower = math.log(spec["beta"] / (1 - spec["alpha"]))
        self.upper = math.log((1 - spec["beta"]) / spec["alpha"])
        saved = saved or {}
        self.penta = saved.get("penta", [0] * 5)
        self.wdl = saved.get("wdl", [0, 0, 0])
        self.reasons = saved.get("reasons", {})
        self.done = set(saved.get("done", []))
        self.games_by = saved.get("games_by", {})
        self.forfeits_by = saved.get("forfeits_by", {})
        self.state = saved.get("state", "queued")  # queued, running, finished, stopped
        self.verdict = saved.get("verdict")
        self.created = saved.get("created", time.time())
        self.ended = saved.get("ended")
        self.seen = {}  # worker -> when it last asked
        self.leases = {}  # pair -> when it was given out
        self.next_pair = 0
        self.started = None  # monotonic, when this hub process began playing it
        self.games_at_start = 0

    def save(self):
        write_json(os.path.join(self.hub.dir, "tests", self.id + ".json"), {
            "spec": self.spec, "penta": self.penta, "wdl": self.wdl, "reasons": self.reasons,
            "done": sorted(self.done), "games_by": self.games_by, "forfeits_by": self.forfeits_by, "state": self.state, "verdict": self.verdict,
            "created": self.created, "ended": self.ended})

    def title(self):
        s = self.spec
        how = f"{s['nodes']} nodes" if s["nodes"] else f"tc {s['tc']}"
        if s.get("variant"):
            how += f"  {s['variant']}"
        return f"{self.id}  {s['names']['new']} vs {s['names']['base']}  {how}"

    def describe(self):
        """What a worker needs to know to play."""
        s = self.spec
        base_s, inc_s = (float(x) for x in s["tc"].split("+"))
        d = {"id": self.id, "kind": self.kind, "commits": s["commits"], "embeds": s["embeds"],
             "options": s["options"], "base_s": base_s, "inc_s": inc_s, "nodes": s["nodes"],
             "ref_nps": s["ref_nps"], "stopped": False}
        if s.get("variant"):  # absent for standard chess, as it always was
            d["variant"] = s["variant"]
        return d

    def resubmit(self, spec):
        """The same test submitted again: a note, or None if there is nothing more to play."""
        if self.state in ("queued", "running"):
            self.spec["max_games"] = spec["max_games"]
            return "already " + self.state
        if self.verdict or sum(self.wdl) >= spec["max_games"]:
            return None
        self.spec["max_games"] = spec["max_games"]  # stopped by hand, or out of games and now given more
        self.state, self.ended, self.created = "queued", None, time.time()
        return f"carrying on after {sum(self.wdl)} games"

    def begin(self):
        self.state = "running"
        self.started = time.monotonic()
        self.games_at_start = sum(self.wdl)
        self.save()
        print(f"starting {self.title()}", flush=True)

    def end(self, state):
        self.state, self.ended = state, time.time()
        self.leases.clear()
        self.save()
        print(self.summary(), flush=True)

    def line(self):
        """One progress line."""
        s, games = self.spec, sum(self.wdl)
        line = f"games {games:5d}/{s['max_games']}  W {self.wdl[0]} D {self.wdl[1]} L {self.wdl[2]}"
        if games:
            elo, err = self.sprt.elo_estimate(self.penta)
            l = self.sprt.llr(self.penta, s["elo0"], s["elo1"])
            toward = f"{100 * l / self.upper:.0f}% to accept" if l >= 0 else f"{100 * l / self.lower:.0f}% to reject"
            line += (f"  score {100 * (self.wdl[0] + 0.5 * self.wdl[1]) / games:.1f}%  elo {elo:+.1f} +/- {err:.1f}"
                     f"  LLR {l:+.2f} [{self.lower:.2f}, {self.upper:.2f}] ({toward})  penta {self.penta}")
        if self.state == "running" and self.started is not None:
            elapsed, played = time.monotonic() - self.started, games - self.games_at_start
            if played and elapsed > 0:
                rate = played / elapsed
                line += f"  {60 * rate:.1f} games/min, game limit in {clock(max(0, s['max_games'] - games) / rate)}"
            now = time.monotonic()
            live = sorted(n for n, t in self.seen.items() if now - t < 120)
            line += f"  workers: {', '.join(live) if live else 'none'}"
        return line

    def data(self):
        """The test's progress as numbers, for `watch`."""
        s, games, now = self.spec, sum(self.wdl), time.monotonic()
        d = {"id": self.id, "kind": self.kind, "title": self.title(), "state": self.state, "games": games, "max_games": s["max_games"],
             "wdl": self.wdl, "penta": self.penta, "lower": self.lower, "upper": self.upper,
             "elo0": s["elo0"], "elo1": s["elo1"], "verdict": self.verdict, "in_play": 2 * len(self.leases),
             "workers": [{"name": n, "games": self.games_by.get(n, 0),
                          "ago": round(now - self.seen[n]) if n in self.seen else None}
                         for n in sorted(set(self.games_by) | set(self.seen))]}
        if games:
            d["elo"], d["err"] = self.sprt.elo_estimate(self.penta)
            d["llr"] = self.sprt.llr(self.penta, s["elo0"], s["elo1"])
        return d

    def summary(self):
        s = self.spec
        elo, err = self.sprt.elo_estimate(self.penta)
        games = sum(self.wdl)
        result = self.verdict or ("stopped by hand" if self.state == "stopped" else "inconclusive (game limit reached)")
        out = [f"final {self.title()}",
               f"  {games} games  W {self.wdl[0]} D {self.wdl[1]} L {self.wdl[2]}  penta {self.penta}  "
               f"elo {elo:+.1f} +/- {err:.1f}  LLR {self.sprt.llr(self.penta, s['elo0'], s['elo1']):+.2f} "
               f"[{self.lower:.2f}, {self.upper:.2f}]",
               f"  result: {result}",
               "  terminations: " + ", ".join(f"{k} {v}" for k, v in sorted(self.reasons.items(), key=lambda kv: -kv[1])),
               "  games by worker: " + ", ".join(f"{n} {g}" for n, g in sorted(self.games_by.items()))]
        out += forfeit_warning(self.reasons, self.forfeits_by)
        return "\n".join(out)

    def take(self, worker):
        """The next pair for a worker: {"pair", "fen"}, {"wait"} or {"stop"}."""
        self.seen[worker] = now = time.monotonic()
        if self.state != "running":
            return {"stop": True}
        expired = [i for i, t in self.leases.items() if now - t > self.spec["lease"]]
        if expired:
            i = min(expired)
        elif sum(self.wdl) + 2 * len(self.leases) >= self.spec["max_games"]:
            return {"wait": 5}  # the pairs in play will reach the game limit
        else:
            while self.next_pair in self.done or self.next_pair in self.leases:
                self.next_pair += 1
            i = self.next_pair
        self.leases[i] = now
        openings = self.spec["openings"]
        return {"pair": i, "fen": openings[i % len(openings)]}

    def report(self, worker, r):
        """A finished pair: r = {"pair", "s1", "s2", "why1", "why2"} (scores for the new engine)."""
        self.seen[worker] = time.monotonic()
        i = int(r["pair"])
        self.leases.pop(i, None)
        if self.state != "running" or i in self.done:
            return {"stop": self.state != "running"}
        s1, s2 = float(r["s1"]), float(r["s2"])
        if s1 not in (0.0, 0.5, 1.0) or s2 not in (0.0, 0.5, 1.0):
            return {"stop": False}
        self.done.add(i)
        self.games_by[worker] = self.games_by.get(worker, 0) + 2
        self.penta[int(round((s1 + s2) * 2))] += 1
        for s in (s1, s2):
            self.wdl[0 if s == 1 else 1 if s == 0.5 else 2] += 1
        for why in (str(r.get("why1", "?"))[:80], str(r.get("why2", "?"))[:80]):
            self.reasons[why] = self.reasons.get(why, 0) + 1
            if why.startswith("time forfeit"):
                self.forfeits_by[worker] = self.forfeits_by.get(worker, 0) + 1
        l = self.sprt.llr(self.penta, self.spec["elo0"], self.spec["elo1"])
        if l >= self.upper:
            self.verdict = "H1 accepted: the new build is stronger"
        elif l <= self.lower:
            self.verdict = "H0 accepted: no improvement shown"
        if self.verdict or sum(self.wdl) >= self.spec["max_games"]:
            self.end("finished")
        else:
            self.save()
        return {"stop": self.state != "running"}


SPSA_ALPHA, SPSA_GAMMA = 0.602, 0.101


class SpsaRun:
    """One SPSA tuning run on the hub: the parameters as they stand, and the tally.

    Updates are asynchronous, as on fishtest: every task a worker takes is a
    fresh random perturbation of the parameters as they stand when it is given
    out, and its result moves them as soon as it comes back. A step is
    theta += a_k * (W - L) * delta / c_k, with W - L counted in games of the
    theta+ side, c_k = c / k^0.101 and a_k = a / (A + k)^0.602, where k counts
    game pairs, A is a tenth of the run's pairs, and c and a are chosen so that
    c_k and a_k / c_k reach c_end and r_end * c_end at the last pair.
    """

    kind = "spsa"
    KEYS = ("params", "pairs", "batch", "r_end", "profile")

    def __init__(self, hub, spec, saved=None):
        self.hub, self.spec = hub, spec
        self.id = spec["id"]
        self.params = spec["params"]  # [{"name", "start", "min", "max", "c_end"}]
        saved = saved or {}
        self.theta = saved.get("theta") or {p["name"]: float(p["start"]) for p in self.params}
        self.pairs_done = saved.get("pairs_done", 0)
        self.wdl = saved.get("wdl", [0, 0, 0])  # games of the theta+ side
        self.reasons = saved.get("reasons", {})
        self.games_by = saved.get("games_by", {})
        self.forfeits_by = saved.get("forfeits_by", {})
        self.history = saved.get("history", [])  # [{"pairs", "theta"}] now and then
        self.state = saved.get("state", "queued")
        self.created = saved.get("created", time.time())
        self.ended = saved.get("ended")
        self.seen, self.leases = {}, {}  # leases: task -> what was given out
        self.rng = random.Random()
        self.started = None
        self.pairs_at_start = 0
        n = spec["pairs"]
        self.A = 0.1 * n
        self.c0 = {p["name"]: p["c_end"] * n ** SPSA_GAMMA for p in self.params}
        self.a0 = {p["name"]: spec["r_end"] * p["c_end"] ** 2 * (self.A + n) ** SPSA_ALPHA for p in self.params}

    def save(self):
        write_json(os.path.join(self.hub.dir, "tests", self.id + ".json"), {
            "spec": self.spec, "theta": self.theta, "pairs_done": self.pairs_done, "wdl": self.wdl,
            "reasons": self.reasons, "games_by": self.games_by, "forfeits_by": self.forfeits_by, "history": self.history, "state": self.state,
            "created": self.created, "ended": self.ended})

    def title(self):
        s = self.spec
        how = f"{s['nodes']} nodes" if s["nodes"] else f"tc {s['tc']}"
        return f"{self.id}  SPSA {s['names']['engine']}  {len(self.params)} params  {how}"

    def describe(self):
        s = self.spec
        base_s, inc_s = (float(x) for x in s["tc"].split("+"))
        return {"id": self.id, "kind": self.kind, "commits": s["commits"], "embeds": s["embeds"],
                "options": s["options"], "base_s": base_s, "inc_s": inc_s, "nodes": s["nodes"],
                "ref_nps": s["ref_nps"], "stopped": False}

    def resubmit(self, spec):
        self.spec["batch"], self.spec["lease"] = spec["batch"], spec["lease"]
        if self.state in ("queued", "running"):
            return "already " + self.state
        if self.pairs_done >= self.spec["pairs"]:
            return None
        self.state, self.ended, self.created = "queued", None, time.time()
        return f"carrying on after {self.pairs_done} pairs"

    def begin(self):
        self.state = "running"
        self.started = time.monotonic()
        self.pairs_at_start = self.pairs_done
        self.save()
        print(f"starting {self.title()}", flush=True)

    def end(self, state):
        self.state, self.ended = state, time.time()
        self.leases.clear()
        self.save()
        print(self.summary(), flush=True)

    def rounded(self):
        return {p["name"]: int(round(self.theta[p["name"]])) for p in self.params}

    def moved(self, count):
        """The parameters that moved furthest from their start, measured in c_end."""
        far = sorted(self.params, key=lambda p: -abs(self.theta[p["name"]] - p["start"]) / p["c_end"])
        return [p for p in far[:count] if round(self.theta[p["name"]]) != p["start"]]

    def line(self):
        s, games = self.spec, sum(self.wdl)
        line = f"pairs {self.pairs_done:5d}/{s['pairs']}"
        if games:
            line += (f"  theta+ W {self.wdl[0]} D {self.wdl[1]} L {self.wdl[2]}"
                     f" ({100 * (self.wdl[0] + 0.5 * self.wdl[1]) / games:.1f}%)")
        far = self.moved(3)
        if far:
            line += "  moved most: " + ", ".join(f"{p['name']} {p['start']}->{self.theta[p['name']]:.1f}" for p in far)
        if self.state == "running" and self.started is not None:
            elapsed, played = time.monotonic() - self.started, self.pairs_done - self.pairs_at_start
            if played and elapsed > 0:
                rate = played / elapsed
                line += f"  {120 * rate:.1f} games/min, done in {clock(max(0, s['pairs'] - self.pairs_done) / rate)}"
            now = time.monotonic()
            live = sorted(n for n, t in self.seen.items() if now - t < 120)
            line += f"  workers: {', '.join(live) if live else 'none'}"
        return line

    def data(self):
        s, now = self.spec, time.monotonic()
        k = max(1, self.pairs_done)
        return {"id": self.id, "kind": self.kind, "title": self.title(), "state": self.state,
                "pairs": self.pairs_done, "total": s["pairs"], "games": 2 * self.pairs_done,
                "max_games": 2 * s["pairs"], "wdl": self.wdl,
                "in_play": 2 * sum(l["pairs"] for l in self.leases.values()),
                "params": [dict(p, value=self.theta[p["name"]], c_k=self.c0[p["name"]] / k ** SPSA_GAMMA)
                           for p in self.params],
                "workers": [{"name": n, "games": self.games_by.get(n, 0),
                             "ago": round(now - self.seen[n]) if n in self.seen else None}
                            for n in sorted(set(self.games_by) | set(self.seen))]}

    def summary(self):
        s, games = self.spec, sum(self.wdl)
        result = {"finished": "all pairs played", "stopped": "stopped by hand"}.get(self.state, self.state)
        out = [f"final {self.title()}",
               f"  {self.pairs_done}/{s['pairs']} pairs ({result})  theta+ W {self.wdl[0]} D {self.wdl[1]} "
               f"L {self.wdl[2]}",
               "  terminations: " + ", ".join(f"{k} {v}" for k, v in sorted(self.reasons.items(), key=lambda kv: -kv[1])),
               "  games by worker: " + ", ".join(f"{n} {g}" for n, g in sorted(self.games_by.items())),
               f"  {'parameter':<20}{'start':>8}{'now':>10}{'change':>9}{'in c_end':>10}"]
        for p in self.params:
            v = self.theta[p["name"]]
            out.append(f"  {p['name']:<20}{p['start']:>8}{v:>10.1f}{v - p['start']:>+9.1f}"
                       f"{(v - p['start']) / p['c_end']:>+10.2f}")
        values, changed = self.rounded(), [p for p in self.params if self.rounded()[p["name"]] != p["start"]]
        if changed:
            if s["profile"] == "bucketed":
                out.append("  for BUCKETED in src/tune.rs:")
                out += [f"    (&{p['name']}, {values[p['name']]})," for p in changed]
            else:
                out.append("  new defaults for params! in src/tune.rs:")
                out += [f"    {p['name']} = {values[p['name']]}, {p['min']}, {p['max']};" for p in changed]
            out.append("  as engine options: " + " ".join(f"{p['name']}={values[p['name']]}" for p in changed))
        out += forfeit_warning(self.reasons, self.forfeits_by)
        return "\n".join(out)

    def take(self, worker):
        """A task for a worker: {"task", "plus", "minus", "fens"}, {"wait"} or {"stop"}."""
        self.seen[worker] = now = time.monotonic()
        if self.state != "running":
            return {"stop": True}
        # A task given out and never reported is forgotten: the next one is a fresh perturbation.
        for t in [t for t, l in self.leases.items() if now - l["at"] > self.spec["lease"]]:
            del self.leases[t]
        left = self.spec["pairs"] - self.pairs_done - sum(l["pairs"] for l in self.leases.values())
        if left <= 0:
            return {"wait": 5}
        pairs, k = min(self.spec["batch"], left), self.pairs_done + 1
        delta, ck, plus, minus = {}, {}, {}, {}
        for p in self.params:
            n = p["name"]
            delta[n] = self.rng.choice((-1, 1))
            ck[n] = self.c0[n] / k ** SPSA_GAMMA
            for out, sign in ((plus, 1), (minus, -1)):
                v = min(max(self.theta[n] + sign * ck[n] * delta[n], p["min"]), p["max"])
                out[n] = min(int(math.floor(v + self.rng.random())), p["max"])  # rounded at random, unbiased
        task = secrets.token_hex(8)
        self.leases[task] = {"at": now, "pairs": pairs, "delta": delta, "ck": ck}
        openings = self.spec["openings"]
        return {"task": task, "plus": plus, "minus": minus,
                "fens": [openings[self.rng.randrange(len(openings))] for _ in range(pairs)]}

    def report(self, worker, r):
        """A finished task: r = {"task", "scores": [[s1, s2], ...], "why": [...]} (scores of theta+)."""
        self.seen[worker] = time.monotonic()
        lease = self.leases.pop(str(r.get("task")), None)
        if self.state != "running" or lease is None:
            return {"stop": self.state != "running"}
        scores = [(float(a), float(b)) for a, b in r["scores"]]
        if len(scores) != lease["pairs"] or any(x not in (0.0, 0.5, 1.0) for pair in scores for x in pair):
            return {"stop": False}
        games = [x for pair in scores for x in pair]
        wins, losses = games.count(1.0), games.count(0.0)
        a_k = 1.0 / (self.A + self.pairs_done + 1) ** SPSA_ALPHA
        for p in self.params:
            n = p["name"]
            step = self.a0[n] * a_k * (wins - losses) * lease["delta"][n] / lease["ck"][n]
            self.theta[n] = min(max(self.theta[n] + step, p["min"]), p["max"])
        every = max(1, self.spec["pairs"] // 200)
        before, self.pairs_done = self.pairs_done, self.pairs_done + len(scores)
        if before // every != self.pairs_done // every:
            self.history.append({"pairs": self.pairs_done, "theta": {n: round(v, 2) for n, v in self.theta.items()}})
        self.games_by[worker] = self.games_by.get(worker, 0) + len(games)
        self.wdl[0] += wins
        self.wdl[1] += len(games) - wins - losses
        self.wdl[2] += losses
        for why in r.get("why", [])[:len(games)]:
            why = str(why)[:80]
            self.reasons[why] = self.reasons.get(why, 0) + 1
            if why.startswith("time forfeit"):
                self.forfeits_by[worker] = self.forfeits_by.get(worker, 0) + 1
        if self.pairs_done >= self.spec["pairs"]:
            self.end("finished")
        else:
            self.save()
        return {"stop": self.state != "running"}


class BookRun:
    """One pass of tools/bookclean.py on the hub: the book positions to judge with
    Stockfish, handed out a few at a time, and the searches the workers send back.

    The spec carries each position with its book moves and what the submitter's
    cache already knows of it; a worker settles a position as bookclean.py does
    (searching again as removed moves let lighter ones play) and returns its
    search records, which the hub appends to tests/ID.book.jsonl. That file is
    the progress: a restarted hub reads which positions are done from it.
    """

    kind = "book"
    GAME = False
    KEYS = ("positions", "params", "threads", "hash", "batch", "names")

    def __init__(self, hub, spec, saved=None):
        self.hub, self.spec = hub, spec
        self.id = spec["id"]
        saved = saved or {}
        self.state = saved.get("state", "queued")
        self.created = saved.get("created", time.time())
        self.ended = saved.get("ended")
        self.done, self.done_by, self.searches = set(), {}, 0
        if os.path.exists(self.records_file()):
            with open(self.records_file()) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:  # a line cut short when the hub stopped
                        continue
                    self.count(r)
        self.seen, self.leases = {}, {}  # leases: position -> when it was given out
        self.next = 0
        self.started, self.done_at_start = None, 0

    def records_file(self):
        return os.path.join(self.hub.dir, "tests", self.id + ".book.jsonl")

    def count(self, r):
        if r["i"] not in self.done:
            self.done.add(r["i"])
            self.done_by[r["worker"]] = self.done_by.get(r["worker"], 0) + 1
            self.searches += len(r["records"])

    def save(self):
        write_json(os.path.join(self.hub.dir, "tests", self.id + ".json"), {
            "spec": self.spec, "state": self.state, "created": self.created, "ended": self.ended})

    def title(self):
        s, p = self.spec, self.spec["params"]
        return f"{self.id}  book clean {s['names']['book']}  {len(s['positions'])} positions  depth {p['depth']}"

    def describe(self):
        s = self.spec
        return {"id": self.id, "kind": self.kind, "params": s["params"], "threads": s["threads"],
                "hash": s["hash"], "stopped": False}

    def resubmit(self, spec):
        self.spec["batch"], self.spec["lease"] = spec["batch"], spec["lease"]
        if self.state in ("queued", "running"):
            return "already " + self.state
        if len(self.done) >= len(self.spec["positions"]):
            return None
        self.state, self.ended, self.created = "queued", None, time.time()
        return f"carrying on after {len(self.done)} positions"

    def begin(self):
        self.state = "running"
        self.started = time.monotonic()
        self.done_at_start = len(self.done)
        self.save()
        print(f"starting {self.title()}", flush=True)

    def end(self, state):
        self.state, self.ended = state, time.time()
        self.leases.clear()
        self.save()
        print(self.summary(), flush=True)

    def rate(self):
        """Positions a second since this hub process began the run, or None."""
        if self.state != "running" or self.started is None:
            return None
        elapsed, settled = time.monotonic() - self.started, len(self.done) - self.done_at_start
        return settled / elapsed if settled and elapsed > 0 else None

    def line(self):
        total = len(self.spec["positions"])
        line = f"positions {len(self.done):5d}/{total}  {self.searches} searches"
        rate = self.rate()
        if rate:
            line += f"  {60 * rate:.1f} positions/min, done in {clock((total - len(self.done)) / rate)}"
        if self.state == "running":
            now = time.monotonic()
            live = sorted(n for n, t in self.seen.items() if now - t < 120)
            line += f"  workers: {', '.join(live) if live else 'none'}"
        return line

    def data(self):
        now, total = time.monotonic(), len(self.spec["positions"])
        return {"id": self.id, "kind": self.kind, "title": self.title(), "state": self.state,
                "positions": len(self.done), "total": total, "searches": self.searches,
                "in_play": len(self.leases), "games": len(self.done), "max_games": total,
                "workers": [{"name": n, "games": self.done_by.get(n, 0),
                             "ago": round(now - self.seen[n]) if n in self.seen else None}
                            for n in sorted(set(self.done_by) | set(self.seen))]}

    def summary(self):
        total = len(self.spec["positions"])
        result = {"finished": "every position searched", "stopped": "stopped by hand"}.get(self.state, self.state)
        return "\n".join([f"final {self.title()}",
                          f"  {len(self.done)}/{total} positions ({result}), {self.searches} searches",
                          "  positions by worker: " + ", ".join(f"{n} {g}" for n, g in sorted(self.done_by.items())),
                          "  `fleet.py bookclean` with the same options fetches the searches and writes the book"])

    def take(self, worker):
        """Positions for a worker: {"positions": [{"i", "fen", "moves", "known"}]}, {"wait"} or {"stop"}."""
        self.seen[worker] = now = time.monotonic()
        if self.state != "running":
            return {"stop": True}
        positions, out = self.spec["positions"], []
        expired = sorted(i for i, t in self.leases.items() if now - t > self.spec["lease"])
        while len(out) < self.spec["batch"]:
            if expired:
                i = expired.pop(0)
            else:
                while self.next < len(positions) and (self.next in self.done or self.next in self.leases):
                    self.next += 1
                if self.next >= len(positions):
                    break
                i = self.next
            self.leases[i] = now
            out.append(dict(positions[i], i=i))
        return {"positions": out} if out else {"wait": 10}

    def report(self, worker, r):
        """Settled positions: r = {"results": [{"i", "records": [cache lines]}]}."""
        self.seen[worker] = time.monotonic()
        if self.state != "running":
            return {"stop": True}
        with open(self.records_file(), "a") as f:
            for x in r["results"]:
                i = int(x["i"])
                self.leases.pop(i, None)
                if i in self.done or not 0 <= i < len(self.spec["positions"]):
                    continue
                fen = self.spec["positions"][i]["fen"]
                records = [rec for rec in x["records"] if isinstance(rec, dict) and rec.get("fen") == fen]
                line = {"i": i, "worker": worker, "records": records}
                f.write(json.dumps(line) + "\n")
                self.count(line)
        if len(self.done) >= len(self.spec["positions"]):
            self.end("finished")
        return {"stop": self.state != "running"}


RUN_KINDS = {"sprt": Run, "spsa": SpsaRun, "book": BookRun}
GAME_KEYS = ("commits", "embeds", "options", "names", "tc", "nodes", "openings", "ref_nps")


class Hub:
    def __init__(self, directory, sprt):
        self.dir, self.sprt = directory, sprt
        self.lock = threading.RLock()
        for sub in ("tests", "blob", "src"):
            os.makedirs(os.path.join(directory, sub), exist_ok=True)
        self.runs = {}
        for name in sorted(os.listdir(os.path.join(directory, "tests"))):
            if name.endswith(".json"):
                with open(os.path.join(directory, "tests", name)) as f:
                    saved = json.load(f)
                run = RUN_KINDS[saved["spec"].get("kind", "sprt")](self, saved["spec"], saved)
                if run.state == "running":  # the hub was restarted in the middle of it
                    run.state = "queued"
                self.runs[run.id] = run

    def file(self, kind, name):
        return os.path.join(self.dir, kind, name + (".tar" if kind == "src" else ""))

    def current(self):
        """The test being played, starting the oldest queued one when there is none. Lock held."""
        for run in self.runs.values():
            if run.state == "running":
                return run
        queued = sorted((r for r in self.runs.values() if r.state == "queued"), key=lambda r: r.created)
        if queued:
            queued[0].begin()
            return queued[0]
        return None

    def needed(self, spec):
        """The files a spec refers to, as (kind, name)."""
        out = {("src", sha) for sha in spec.get("commits", {}).values()}
        out |= {("blob", d) for per in spec.get("embeds", {}).values() for d in per.values()}
        out |= {("blob", v["file"]) for o in spec.get("options", {}).values() for v in o.values()
                if isinstance(v, dict)}
        return sorted(out)

    def submit(self, spec):
        cls = RUN_KINDS.get(spec.get("kind", "sprt"))
        if cls is None:
            return {"error": "unknown kind of test (is the hub's fleet.py older than yours?)"}
        game = getattr(cls, "GAME", True)
        for key in ("id", "lease") + (GAME_KEYS if game else ()) + cls.KEYS:
            if key not in spec:
                return {"error": f"the test lacks {key}"}
        if not HEX.match(spec["id"] + "0" * 24) or not spec["openings" if game else "positions"]:
            return {"error": "malformed test"}
        if spec.get("variant") and (spec["variant"] not in CAPABILITIES or cls is not Run):
            return {"error": f"cannot run a {spec['variant']!r} {cls.kind} test (is the hub's fleet.py older than yours?)"}
        missing = [f"{k}/{n}" for k, n in self.needed(spec) if not HEX.match(n) or not os.path.exists(self.file(k, n))]
        if missing:
            return {"error": "files not uploaded: " + ", ".join(missing)}
        with self.lock:
            run = self.runs.get(spec["id"])
            if run is None:
                run = self.runs[spec["id"]] = cls(self, spec)
                note = "queued"
            else:
                note = run.resubmit(spec)
                if note is None:
                    return {"id": run.id, "note": "already finished", "summary": run.summary()}
            run.save()
            self.current()
            return {"id": run.id, "note": note}

    def status(self, run_id=None):
        with self.lock:
            self.current()
            if run_id:
                run = self.runs.get(run_id)
                if run is None:
                    return {"error": "no such test"}
                return {"id": run.id, "state": run.state, "line": run.line(), "data": run.data(),
                        "summary": run.summary() if run.state in ("finished", "stopped") else None}
            runs = sorted(self.runs.values(), key=lambda r: r.created)
            return {"ids": [r.id for r in runs if r.state == "running"],
                    "running": [f"{r.title()}\n    {r.line()}" for r in runs if r.state == "running"],
                    "queued": [r.title() for r in runs if r.state == "queued"],
                    "recent": [r.summary() for r in sorted((r for r in runs if r.ended), key=lambda r: r.ended)[-5:]]}

    def stop(self, run_id):
        with self.lock:
            run = self.runs.get(run_id)
            if run is None:
                matches = [r for r in self.runs.values() if r.id.startswith(run_id or "?")]
                run = matches[0] if len(matches) == 1 else None
            if run is None or run.state not in ("queued", "running"):
                return {"error": "no such test waiting or running"}
            run.end("stopped")
            self.current()
            return {"id": run.id, "note": "stopped"}


def make_handler(hub, token):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def reply(self, code, body=b"", kind="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def allowed(self):
            if secrets.compare_digest(self.headers.get("X-Token", ""), token):
                return True
            self.reply(403, {"error": "wrong token"})
            return False

        def can(self):
            """The capabilities the client says it has."""
            return set(self.headers.get("X-Can", "").split(","))

        def stored(self):
            """(kind, name) when the path names a stored file, else None."""
            parts = self.path.strip("/").split("/")
            if len(parts) == 2 and parts[0] in ("src", "blob") and HEX.match(parts[1]):
                return parts[0], parts[1]
            return None

        def do_GET(self):
            if not self.allowed():
                return
            parts = self.path.strip("/").split("/")
            where = self.stored()
            if parts == ["test"]:
                with hub.lock:
                    run = hub.current()
                    # A worker that cannot play the test (an older fleet.py) is told there is none.
                    able = run is not None and needs(run.spec) <= self.can()
                    self.reply(200, run.describe() if able else {"id": None, "stopped": True})
            elif len(parts) == 2 and parts[0] == "book" and HEX.match(parts[1]):
                path = os.path.join(hub.dir, "tests", parts[1] + ".book.jsonl")
                with hub.lock:
                    body = open(path, "rb").read() if os.path.exists(path) else b""
                self.reply(200, body, "application/x-ndjson")
            elif parts[0] == "status" and len(parts) <= 2:
                self.reply(200, hub.status(parts[1] if len(parts) == 2 else None))
            elif where and os.path.exists(hub.file(*where)):
                path = hub.file(*where)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(os.path.getsize(path)))
                self.end_headers()
                with open(path, "rb") as f:
                    shutil.copyfileobj(f, self.wfile, 1 << 20)
            else:
                self.reply(404, {"error": "not found"})

        def do_PUT(self):
            if not self.allowed():
                return
            where, left = self.stored(), int(self.headers.get("Content-Length", 0))
            if not where:
                self.rfile.read(left)
                return self.reply(404, {"error": "not found"})
            path = hub.file(*where)
            tmp, digest = f"{path}.{threading.get_ident()}.tmp", hashlib.sha256()
            with open(tmp, "wb") as f:
                while left:
                    block = self.rfile.read(min(left, 1 << 20))
                    if not block:
                        break
                    f.write(block)
                    digest.update(block)
                    left -= len(block)
            if left or (where[0] == "blob" and digest.hexdigest() != where[1]):
                os.remove(tmp)
                return self.reply(400, {"error": "upload cut short or damaged"})
            os.replace(tmp, path)
            self.reply(200, {"ok": True})

        def do_POST(self):
            if not self.allowed():
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
                if self.path == "/have":
                    self.reply(200, {"missing": [[k, n] for k, n in body["files"]
                                                 if not (k in ("src", "blob") and HEX.match(n)
                                                         and os.path.exists(hub.file(k, n)))],
                                     "can": list(CAPABILITIES)})
                elif self.path == "/submit":
                    self.reply(200, hub.submit(body["spec"]))
                elif self.path == "/stop":
                    self.reply(200, hub.stop(str(body.get("id", ""))))
                elif self.path in ("/task", "/result"):
                    worker = str(body.get("worker", "?"))[:64]
                    with hub.lock:
                        run = hub.runs.get(body.get("test"))
                        if run is None or run.state != "running":
                            self.reply(200, {"stop": True})
                        elif self.path == "/task" and not needs(run.spec) <= self.can():
                            self.reply(200, {"stop": True})
                        elif self.path == "/task":
                            self.reply(200, run.take(worker))
                        else:
                            answer = run.report(worker, body)
                            hub.current()  # start the next test if that ended this one
                            self.reply(200, answer)
                else:
                    self.reply(404, {"error": "not found"})
            except (ValueError, KeyError, TypeError) as e:
                self.reply(400, {"error": repr(e)})

    return Handler


def hub_main(args):
    directory = os.path.abspath(os.path.expanduser(args.dir))
    hub = Hub(directory, load_sprt())
    # The token is made up on the first start and kept beside the tests, readable by this user only.
    token_file = os.path.join(directory, "token")
    token = args.token or os.environ.get("FLEET_TOKEN")
    if not token and os.path.exists(token_file):
        with open(token_file) as f:
            token = f.read().strip()
    if not token:
        token = secrets.token_urlsafe(24)
    fd = os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token + "\n")
    print(f"token: {token}\n(kept in {token_file}; with --via the other commands read it from there themselves)",
          flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(hub, token))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"hub listening on {args.host}:{args.port}, data in {directory}, {len(hub.runs)} tests on record", flush=True)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("WARNING: reachable beyond this machine over plain HTTP; anyone who learns the token can make "
              "the workers run their code. Prefer 127.0.0.1 with --via.", file=sys.stderr, flush=True)
    try:
        while True:
            time.sleep(args.report)
            with hub.lock:
                run = hub.current()
                if run:
                    print(f"[{time.strftime('%H:%M')}] {run.id[:8]} {run.line()}", flush=True)
    except KeyboardInterrupt:
        print("\nhub stopped; tests carry on when it is started again", flush=True)


# ---------------------------------------------------------------------- clients

class Tunnel:
    """An SSH tunnel to the hub's port on its own machine, restarted when it drops."""

    def __init__(self, via, port):
        self.via, self.port, self.proc = via, port, None
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.local = s.getsockname()[1]
        self.ensure()

    def ensure(self):
        if self.proc and self.proc.poll() is None:
            return
        self.proc = subprocess.Popen(
            ["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30", "-o", "BatchMode=yes",
             "-L", f"127.0.0.1:{self.local}:127.0.0.1:{self.port}", self.via],
            stdin=subprocess.DEVNULL)
        for _ in range(100):  # until the forwarded port answers
            if self.proc.poll() is not None:
                return
            try:
                socket.create_connection(("127.0.0.1", self.local), timeout=0.3).close()
                return
            except OSError:
                time.sleep(0.2)

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


class Link:
    def __init__(self, args):
        self.token = args.token or os.environ.get("FLEET_TOKEN")
        if not self.token and args.via:
            # Whoever can log in to the hub's machine may read its token there.
            got = subprocess.run(["ssh", "-o", "BatchMode=yes", args.via, f"cat {args.hub_dir}/token"],
                                 capture_output=True, text=True, stdin=subprocess.DEVNULL)
            self.token = got.stdout.strip()
            if not self.token:
                sys.exit(f"could not read the hub's token from {args.via}:{args.hub_dir}/token "
                         f"({got.stderr.strip() or 'empty'}); start the hub first, or give --token")
        if not self.token:
            sys.exit("give --token (or set FLEET_TOKEN): the one the hub printed when it started")
        self.name = getattr(args, "name", None) or platform.node() or "client"
        self.can = ()  # a worker's capabilities, sent with every request
        self.tunnel = None
        if args.via:
            if not shutil.which("ssh"):
                sys.exit("--via needs the ssh command")
            self.tunnel = Tunnel(args.via, args.port)
            self.server = f"http://127.0.0.1:{self.tunnel.local}"
        elif args.hub:
            self.server = args.hub.rstrip("/")
        else:
            sys.exit("say where the hub is: --via USER@HOST (through SSH) or --hub http://HOST:PORT")

    def open(self, path, body=None, timeout=60, method=None, data=None):
        if self.tunnel:
            self.tunnel.ensure()
        req = urllib.request.Request(self.server + path, headers={"X-Token": self.token}, method=method)
        if self.can:
            req.add_header("X-Can", ",".join(self.can))
        if body is not None:
            req.data = json.dumps(dict(body, worker=self.name)).encode()
            req.add_header("Content-Type", "application/json")
        if data is not None:
            req.data = data
        return urllib.request.urlopen(req, timeout=timeout)

    def json(self, path, body=None):
        try:
            with self.open(path, body) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 403:
                sys.exit("the hub refused the token")
            raise

    def download(self, path, dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = f"{dest}.{os.getpid()}.tmp"
        with self.open(path, timeout=900) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        os.replace(tmp, dest)

    def upload(self, path, source):
        """Send a file, or bytes, with PUT."""
        if isinstance(source, bytes):
            with self.open(path, timeout=900, method="PUT", data=source) as r:
                return json.load(r)
        with open(source, "rb") as f:
            req = urllib.request.Request(self.server + path, data=f, method="PUT", headers={
                "X-Token": self.token, "Content-Length": str(os.path.getsize(source))})
            with urllib.request.urlopen(req, timeout=3600) as r:
                return json.load(r)

    def close(self):
        if self.tunnel:
            self.tunnel.close()


def add_hub_args(p):
    p.add_argument("--via", metavar="USER@HOST", help="reach the hub through an SSH tunnel to this machine")
    p.add_argument("--hub", metavar="URL", help="or connect straight to it, as http://HOST:PORT")
    p.add_argument("--port", type=int, default=PORT, help=f"the hub's port, with --via (default {PORT})")
    p.add_argument("--token", help="the hub's token (default: FLEET_TOKEN, or read over SSH with --via)")
    p.add_argument("--hub-dir", default="~/.esper-fleet", help="the hub's --dir on its machine, for reading the token")


# ----------------------------------------------------------------------- submit

LFS_POINTER = re.compile(rb"\Aversion https://git-lfs[^\n]*\noid sha256:([0-9a-f]{64})\nsize (\d+)\n")


def git(*args, binary=False, check=True):
    out = subprocess.run(["git", "-C", REPO, *args], capture_output=True)
    if out.returncode:
        if not check:
            return None
        sys.exit(f"git {' '.join(args)}: {out.stderr.decode(errors='replace').strip()}")
    return out.stdout if binary else out.stdout.decode().strip()


def lfs_object(oid, sha, path_in_repo):
    """Where Git LFS keeps the file with this content, fetching it if need be."""
    store = os.path.join(git("rev-parse", "--git-common-dir"), "lfs", "objects", oid[:2], oid[2:4], oid)
    if not os.path.isabs(store):
        store = os.path.join(REPO, store)
    if not os.path.exists(store):
        subprocess.run(["git", "-C", REPO, "lfs", "fetch", "origin", sha, "--include", path_in_repo],
                       capture_output=True)
    if not os.path.exists(store):
        sys.exit(f"{path_in_repo} at {sha[:10]}: its Git LFS content ({oid[:12]}) is not in this clone; "
                 "run `git lfs fetch --all`")
    return store


def source_of(sha, embed, files):
    """A commit's source as a small tar, and {path: content hash} of what was left out of it.

    Git LFS files stay the pointers they are in git; those the build embeds
    (`embed`) are sent by content instead. So is any other large file, such as
    the opening book: sent by content it is uploaded, and downloaded by each
    worker, once and not with every commit.
    """
    raw = git("-c", "filter.lfs.smudge=", "-c", "filter.lfs.process=", "-c", "filter.lfs.required=false",
              "archive", "--format=tar", sha, binary=True)
    out, embeds = io.BytesIO(), {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as src, tarfile.open(fileobj=out, mode="w") as dst:
        for member in src:
            if not member.isfile():
                dst.addfile(member)
                continue
            data = src.extractfile(member).read()
            pointer = LFS_POINTER.match(data)
            if pointer and member.name in embed:
                oid = pointer.group(1).decode()
                files[("blob", oid)] = lfs_object(oid, sha, member.name)
                embeds[member.name] = oid
            elif len(data) > BIG_FILE and not pointer:
                digest = hashlib.sha256(data).hexdigest()
                files[("blob", digest)] = data
                embeds[member.name] = digest
            else:
                dst.addfile(member, io.BytesIO(data))
    return out.getvalue(), embeds


def embedded_nets(sha):
    """The network a commit's build embeds: the file its src/nnue.rs includes."""
    src = git("show", f"{sha}:src/nnue.rs", check=False) or ""
    pattern = r'include_bytes!\(concat!\(env!\("CARGO_MANIFEST_DIR"\), "/([^"]+)"\)\)'
    return re.findall(pattern, src) or ["next.esprnet"]


def add_commit(ref, args, files, commits, embeds, side):
    """Resolve a commit and pack its source into `files`; its full hash."""
    sha = git("rev-parse", "--verify", f"{ref}^{{commit}}")
    commits[side] = sha
    if sha not in embeds:
        files[("src", sha)], embeds[sha] = source_of(sha, args.embed or embedded_nets(sha), files)
    return sha


def engine_options(pairs, files):
    """UCI options from NAME=VALUE strings; a value @FILE becomes a file sent on to the workers."""
    o = {"Threads": 1, "Hash": 16}
    for kv in pairs:
        if "=" not in kv:
            sys.exit(f"option {kv!r}: expected NAME=VALUE")
        k, v = kv.split("=", 1)
        if v.startswith("@"):
            path = os.path.abspath(os.path.expanduser(v[1:]))
            if not os.path.isfile(path):
                sys.exit(f"option {k}: no file {path}")
            digest = sha256_file(path)
            files[("blob", digest)] = path
            v = {"file": digest, "name": os.path.basename(path)}
        o[k] = v
    return o


def load_openings(args):
    if "+" not in args.tc:
        sys.exit("--tc is base+increment, as in 8+0.08")
    if getattr(args, "variant", "standard") == "chess960" and not args.openings:
        openings = [chess960_start(n) for n in range(960)]
        random.Random(args.seed).shuffle(openings)
        return openings
    path = args.openings or os.path.join(HERE, "openings.txt")
    if not os.path.exists(path):
        sys.exit(f"no openings file {path}: give --openings FILE (one FEN per line; "
                 "tools/sprt.py --save-openings writes one)")
    with open(path) as f:
        openings = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    random.Random(args.seed).shuffle(openings)
    return openings


def make_spec(args):
    """The test as the hub stores it, and the local files it refers to: {(kind, name): path or bytes}."""
    openings = load_openings(args)
    files, commits, embeds = {}, {}, {}
    for side in ("new", "base"):
        add_commit(getattr(args, side), args, files, commits, embeds, side)
    both = list(args.option)
    threads = getattr(args, "threads", 1)
    if threads != 1:
        if threads < 1:
            sys.exit("--threads must be at least 1")
        both.append(f"Threads={threads}")
    if getattr(args, "hash", None):
        both.append(f"Hash={args.hash}")
    options = {side: engine_options(both + extra, files)
               for side, extra in (("new", args.new_option), ("base", args.base_option))}
    for side, o in options.items():
        for k, v in o.items():
            if k.startswith("T_") and not re.fullmatch(r"-?\d+", str(v)):
                sys.exit(f"option {k}={v} for {side}: a T_ parameter takes a whole number")
        if not str(o["Threads"]).isdigit() or int(o["Threads"]) < 1:
            sys.exit(f"option Threads={o['Threads']} for {side}: expected a whole number of at least 1")
        o["Threads"] = int(o["Threads"])
    if commits["new"] == commits["base"] and options["new"] == options["base"]:
        sys.exit("new and base are the same commit with the same options: nothing to compare")
    if any(k.lower() == "uci_chess960" for o in options.values() for k in o):
        sys.exit("UCI_Chess960 is not set as an option (python-chess manages it): use --chess960")
    variant = None if args.variant == "standard" else args.variant
    if variant == "chess960":
        for side in ("new", "base"):
            if "UCI_Chess960" not in (git("show", f"{commits[side]}:src/uci.rs", check=False) or ""):
                sys.exit(f"--{side} {getattr(args, side)} has no UCI_Chess960 option: it cannot play Chess960")

    def label(side):
        extra = {k: (v["name"] if isinstance(v, dict) else v) for k, v in options[side].items()
                 if k not in ("Threads", "Hash")}
        return f"{getattr(args, side)}@{commits[side][:8]}" + (f" {extra}" if extra else "")

    signature = {"commits": commits, "embeds": embeds, "options": options, "tc": args.tc, "nodes": args.nodes,
                 "elo0": args.elo0, "elo1": args.elo1, "alpha": args.alpha, "beta": args.beta,
                 "openings": openings, "ref_nps": args.ref_nps}
    if variant:  # left out for standard chess, so such a test is what it always was, id and all
        signature["variant"] = variant
    test_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    spec = dict(signature, id=test_id, names={"new": label("new"), "base": label("base")},
                max_games=args.max_games, lease=args.lease)
    return spec, files


TUNE_PARAM = re.compile(r"^\s*(T_\w+)\s*=\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*;", re.M)
TUNE_BUCKETED = re.compile(r"\(\s*&\s*(T_\w+)\s*,\s*(-?\d+)\s*\)")


def profile_of(eval_file):
    """The parameter profile (src/tune.rs) a network loaded with this EvalFile value gets."""
    if eval_file is None or eval_file in ("", "<embedded>", "<default>", "<next>"):
        return "bucketed"
    if eval_file == "<stockfish>":
        return "default"
    name = eval_file["name"] if isinstance(eval_file, dict) else eval_file
    return "default" if name.lower().endswith(".nnue") else "bucketed"


def tunables_in_source(sha, profile):
    """{name: (start, min, max)} from src/tune.rs at a commit, with the profile's values."""
    text = git("show", f"{sha}:src/tune.rs")
    found = {m.group(1): [int(m.group(2)), int(m.group(3)), int(m.group(4))] for m in TUNE_PARAM.finditer(text)}
    if not found:
        sys.exit(f"found no parameters in src/tune.rs at {sha[:10]}")
    if profile == "bucketed":
        table = re.search(r"static BUCKETED[^=]*=\s*&\[(.*?)\];", text, re.S)
        for m in TUNE_BUCKETED.finditer(table.group(1) if table else ""):
            if m.group(1) in found:
                lo, hi = found[m.group(1)][1:]
                found[m.group(1)][0] = min(max(int(m.group(2)), lo), hi)
    return {n: tuple(v) for n, v in found.items()}


def tunables_of_engine(path, eval_file):
    """{name: (start, min, max)} as a build with `--features tune` lists them."""
    pre = f"setoption name EvalFile value {eval_file}\n" if eval_file else ""
    out = subprocess.run([path], input=pre + "uci\nquit\n", capture_output=True, text=True, timeout=60).stdout
    found = {}
    for line in out.splitlines():
        t = line.split()
        if len(t) >= 11 and t[0] == "option" and t[2].startswith("T_") and t[4] == "spin":
            found[t[2]] = (int(t[6]), int(t[8]), int(t[10]))
    if not found:
        sys.exit(f"{path} lists no T_ options: build it with `cargo build --release --features tune`")
    return found


def make_spsa_spec(args):
    """An SPSA run as the hub stores it, and the local files it refers to."""
    openings = load_openings(args)
    files, commits, embeds = {}, {}, {}
    sha = add_commit(args.commit, args, files, commits, embeds, "engine")
    options = {"engine": engine_options(args.option, files)}
    if any(k.startswith("T_") for k in options["engine"]):
        sys.exit("set starting values with --start NAME=VALUE, not --option")
    eval_file = options["engine"].get("EvalFile")
    profile = profile_of(eval_file)
    if args.tunables_from:
        local = eval_file
        if isinstance(eval_file, dict):
            local = next(path for (kind, name), path in files.items() if name == eval_file["file"])
        tun = tunables_of_engine(args.tunables_from, local)
    else:
        tun = tunables_in_source(sha, profile)
    names = [n for n in args.params.split(",") if n] if args.params else list(tun)
    unknown = [n for n in names if n not in tun]
    if unknown:
        sys.exit(f"no such parameter: {', '.join(unknown)}; there are {', '.join(tun)}")

    def pairs_of(items, what):
        out = {}
        for kv in items:
            if "=" not in kv:
                sys.exit(f"--{what} {kv!r}: expected NAME=VALUE")
            n, v = kv.split("=", 1)
            if n not in names:
                sys.exit(f"--{what} {n}: not one of the parameters being tuned")
            out[n] = float(v)
        return out

    starts, cs = pairs_of(args.start, "start"), pairs_of(args.c, "c")
    params = []
    for n in names:
        start, lo, hi = tun[n]
        start = int(round(starts.get(n, start)))
        if not lo <= start <= hi:
            sys.exit(f"{n}: start {start} is outside [{lo}, {hi}]")
        c_end = cs.get(n, max(1.0, args.c_frac * (hi - lo)))
        params.append({"name": n, "start": start, "min": lo, "max": hi, "c_end": c_end})
    signature = {"kind": "spsa", "commits": commits, "embeds": embeds, "options": options, "tc": args.tc,
                 "nodes": args.nodes, "openings": openings, "ref_nps": args.ref_nps, "params": params,
                 "pairs": args.pairs, "r_end": args.r_end, "profile": profile}
    run_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    extra = {k: (v["name"] if isinstance(v, dict) else v) for k, v in options["engine"].items()
             if k not in ("Threads", "Hash")}
    name = f"{args.commit}@{sha[:8]}" + (f" {extra}" if extra else "")
    spec = dict(signature, id=run_id, names={"engine": name}, batch=args.batch, lease=args.lease)
    return spec, files


def follow(link, test_id, every):
    """Print the test's progress until it ends. Ctrl-C stops watching, not the test."""
    started, last = time.monotonic(), None
    try:
        while True:
            try:
                s = link.json(f"/status/{test_id}")
            except (OSError, ValueError):
                print("(the hub is not answering; still trying)", flush=True)
                time.sleep(every)
                continue
            if s.get("summary"):
                print("\n" + s["summary"], flush=True)
                return
            line = f"{s['state']}  {s['line']}" if s["state"] == "running" else "waiting in the queue"
            if line != last or s["state"] == "running":
                print(f"[{clock(time.monotonic() - started)}] {line}", flush=True)
                last = line
            time.sleep(every)
    except KeyboardInterrupt:
        print(f"\nno longer watching; the test carries on. See it with `status`, end it with `stop {test_id}`.")


def send_spec(link, spec, files):
    """Upload what the hub lacks, then queue the test; the hub's answer."""
    have = link.json("/have", {"files": [list(k) for k in files]})
    lacking = needs(spec) - set(have.get("can", ()))
    if lacking:
        sys.exit(f"the hub's fleet.py is older than this one and cannot run a {', '.join(sorted(lacking))} test: "
                 "update it there and restart the hub")
    missing = have["missing"]
    for kind, name in missing:
        source = files[(kind, name)]
        size = len(source) if isinstance(source, bytes) else os.path.getsize(source)
        print(f"uploading {kind} {name[:12]} ({size / 1e6:.1f} MB)...", flush=True)
        link.upload(f"/{kind}/{name}", source)
    answer = link.json("/submit", {"spec": spec})
    if answer.get("error"):
        sys.exit("the hub refused the test: " + answer["error"])
    return answer


def submit_main(args):
    spec, files = make_spec(args)
    link = Link(args)
    try:
        answer = send_spec(link, spec, files)
        s = spec
        how = "nodes %d" % s["nodes"] if s["nodes"] else "tc " + s["tc"]
        print(f"test {answer['id']}: {answer['note']}\n  new  {s['names']['new']}\n  base {s['names']['base']}\n  "
              f"{how}, {len(s['openings'])} {s['variant'] + ' ' if s.get('variant') else ''}openings, "
              f"SPRT elo0={s['elo0']} elo1={s['elo1']} alpha={s['alpha']} beta={s['beta']}, "
              f"at most {s['max_games']} games", flush=True)
        if answer.get("summary"):
            print(answer["summary"])
        elif not args.no_follow:
            follow(link, answer["id"], args.report)
    finally:
        link.close()


def spsa_main(args):
    spec, files = make_spsa_spec(args)
    if args.dry_run:
        for p in spec["params"]:
            print(f"{p['name']:<20} start {p['start']:>6}  range [{p['min']}, {p['max']}]  c_end {p['c_end']:g}")
        print(f"profile {spec['profile']}, {spec['pairs']} pairs in tasks of {spec['batch']}, r_end {spec['r_end']}")
        return
    link = Link(args)
    try:
        answer = send_spec(link, spec, files)
        s = spec
        how = "nodes %d" % s["nodes"] if s["nodes"] else "tc " + s["tc"]
        print(f"SPSA run {answer['id']}: {answer['note']}\n  engine {s['names']['engine']} "
              f"({s['profile']} profile)\n  {len(s['params'])} parameters: "
              + ", ".join(p["name"] for p in s["params"])
              + f"\n  {how}, {s['pairs']} pairs ({2 * s['pairs']} games) in tasks of {s['batch']} pairs, "
              f"r_end {s['r_end']}", flush=True)
        if answer.get("summary"):
            print(answer["summary"])
        elif not args.no_follow:
            follow(link, answer["id"], args.report)
    finally:
        link.close()


def book_batch(args, run, kind, depth, todo):
    """Have the workers search one batch of a book pass, and keep the searches. False if it is not done yet."""
    positions = []
    for fen, moves in todo:
        known = (run.done.get(fen) if kind == "book" else None) or {"scores": {}, "best": None}
        positions.append({"fen": fen, "moves": [[m.uci(), w] for _, m, w in moves],
                          "known": {"scores": known["scores"], "best": known["best"]}})
    signature = {"kind": "book", "params": run.search_params(kind, depth), "positions": positions}
    spec = dict(signature, id=hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:40],
                names={"book": os.path.basename(args.book) + {"replies": " replies", "after": " look-ahead"}.get(kind, "")},
                threads=args.threads, hash=args.hash, batch=args.batch, lease=args.lease)
    link = Link(args)
    try:
        answer = send_spec(link, spec, {})
        print(f"book clean {answer['id']}: {answer['note']}\n  {len(positions)} positions to search at depth "
              f"{depth}, {args.batch} to a task, Stockfish with {args.threads} threads", flush=True)
        if not answer.get("summary") and not args.no_follow:
            follow(link, answer["id"], args.report)
        state = link.json(f"/status/{answer['id']}")["state"]
        if state != "finished":
            print(f"the run is {state}; run this command again later to fetch its searches and carry on")
            return False
        with link.open(f"/book/{answer['id']}", timeout=900) as r:
            lines = [json.loads(line) for line in r.read().decode().splitlines() if line.strip()]
    finally:
        link.close()
    path = args.cache if kind == "book" else args.look_cache
    have = set()
    if os.path.exists(path):
        with open(path) as f:
            have = {line.strip() for line in f}
    added = 0
    with open(path, "a") as f:
        for line in lines:
            for rec in line["records"]:
                _, text = run.absorb(kind, rec)
                if text not in have:
                    f.write(text + "\n")
                    have.add(text)
                    added += 1
    print(f"{added} searches from {len(lines)} positions added to {path}", flush=True)
    return True


def bookclean_main(args):
    """Hand a tools/bookclean.py pass to the workers; once it is done, merge their searches and write the book."""
    bc = load_bookclean()
    run = bc.Pass(args)
    # With --look a pass takes several runs: the replies to pick are only known
    # once every move has a score, and the positions after them once picked.
    last = None
    while batch := run.batch():
        kind, depth, todo = batch
        if last == (kind, len(todo), todo[0][0]):
            sys.exit(f"{len(todo)} positions still lack a search (a worker's Stockfish failed?); run this again")
        last = (kind, len(todo), todo[0][0])
        if not book_batch(args, run, kind, depth, todo):
            return
    run.write()


def status_main(args):
    link = Link(args)
    try:
        if args.id:
            follow(link, args.id, args.report)
            return
        s = link.json("/status")
        print("running:" if s["running"] else "running: nothing")
        for line in s["running"]:
            print("  " + line)
        print(f"queued: {len(s['queued'])}")
        for line in s["queued"]:
            print("  " + line)
        if s["recent"]:
            print("last results:")
            for block in s["recent"]:
                print(block)
    finally:
        link.close()


def bar(fraction, width, fill="#", rest="-"):
    n = min(width, max(0, round(fraction * width)))
    return fill * n + rest * (width - n)


def watch_screen(d, rates, queued, width=48):
    """The lines of the live view of one test."""
    games, (w, dr, l) = d["games"], d["wdl"]
    out = [d["title"], f"test {d['id']}  {d['state']}" + (f"  ({d['verdict']})" if d.get("verdict") else ""), "",
           f"games  [{bar(games / max(1, d['max_games']), width)}] {games}/{d['max_games']}"
           + (f"  (+{d['in_play']} in play)" if d["state"] == "running" and d["in_play"] else "")]
    if games:
        llr, lo, hi = d["llr"], d["lower"], d["upper"]
        cells = ["-"] * width
        cells[min(width - 1, max(0, round((0 - lo) / (hi - lo) * (width - 1))))] = "|"
        cells[min(width - 1, max(0, round((llr - lo) / (hi - lo) * (width - 1))))] = "O"
        toward = f"{100 * llr / hi:.0f}% to accept" if llr >= 0 else f"{100 * llr / lo:.0f}% to reject"
        out += [f"LLR    [{''.join(cells)}] {llr:+.2f} in [{lo:.2f}, {hi:.2f}], {toward}",
                "        " + f"reject (elo <= {d['elo0']:g})".ljust(width - 18) + f"accept (elo >= {d['elo1']:g})".rjust(18),
                "",
                f"elo    {d['elo']:+.1f} +/- {d['err']:.1f}     score {100 * (w + 0.5 * dr) / games:.1f}%",
                f"W/D/L  {w} / {dr} / {l}     draws {100 * dr / games:.0f}%",
                f"pairs  {d['penta']}  (0, 0.5, 1, 1.5, 2 points)"]
    total = sum(rates.values())
    out += ["", f"{'worker':<18}{'games':>8}{'share':>8}{'games/min':>11}  last seen"]
    for x in d["workers"]:
        ago = "-" if x["ago"] is None else ("now" if x["ago"] < 15 else f"{clock(x['ago'])} ago")
        share = f"{100 * x['games'] / games:.0f}%" if games else "-"
        rate = f"{rates[x['name']]:.0f}" if x["name"] in rates else "-"
        out.append(f"{x['name'][:17]:<18}{x['games']:>8}{share:>8}{rate:>11}  {ago}")
    if d["state"] == "running" and total > 0:
        left = max(0, d["max_games"] - games)
        out += ["", f"{total:.0f} games/min in all; the game limit is {clock(60 * left / total)} away"]
    out += ["", f"queued behind it: {queued}" if queued else "nothing queued behind it"]
    return out


def spsa_screen(d, rates, queued, width=24):
    """The lines of the live view of one SPSA run."""
    pairs, total, (w, dr, l) = d["pairs"], d["total"], d["wdl"]
    out = [d["title"], f"SPSA run {d['id']}  {d['state']}", "",
           f"pairs  [{bar(pairs / max(1, total), 48)}] {pairs}/{total}"
           + (f"  (+{d['in_play']} games in play)" if d["state"] == "running" and d["in_play"] else "")]
    if w + dr + l:
        out.append(f"theta+ W/D/L  {w} / {dr} / {l}     score {100 * (w + 0.5 * dr) / (w + dr + l):.1f}%"
                   f"     draws {100 * dr / (w + dr + l):.0f}%")
    out += ["", f"{'parameter':<20}{'start':>7}{'now':>9}{'c_k':>7}  {'range (| start, O now)':<{width + 2}}  change"]
    for p in d["params"]:
        cells = ["-"] * width
        span = max(1, p["max"] - p["min"])
        cells[min(width - 1, max(0, round((p["start"] - p["min"]) / span * (width - 1))))] = "|"
        cells[min(width - 1, max(0, round((p["value"] - p["min"]) / span * (width - 1))))] = "O"
        change = p["value"] - p["start"]
        out.append(f"{p['name'][:19]:<20}{p['start']:>7}{p['value']:>9.1f}{p['c_k']:>7.1f}  [{''.join(cells)}]"
                   f"  {change:+.1f} ({change / p['c_end']:+.2f} c_end)")
    total_rate = sum(rates.values())
    out += ["", f"{'worker':<18}{'games':>8}{'share':>8}{'games/min':>11}  last seen"]
    for x in d["workers"]:
        ago = "-" if x["ago"] is None else ("now" if x["ago"] < 15 else f"{clock(x['ago'])} ago")
        share = f"{100 * x['games'] / d['games']:.0f}%" if d["games"] else "-"
        rate = f"{rates[x['name']]:.0f}" if x["name"] in rates else "-"
        out.append(f"{x['name'][:17]:<18}{x['games']:>8}{share:>8}{rate:>11}  {ago}")
    if d["state"] == "running" and total_rate > 0:
        out += ["", f"{total_rate:.0f} games/min in all; done in {clock(60 * max(0, d['max_games'] - d['games']) / total_rate)}"]
    out += ["", f"queued behind it: {queued}" if queued else "nothing queued behind it"]
    return out


def book_screen(d, rates, queued, width=48):
    """The lines of the live view of one book cleaning run."""
    done, total = d["positions"], d["total"]
    out = [d["title"], f"book clean {d['id']}  {d['state']}", "",
           f"positions  [{bar(done / max(1, total), width)}] {done}/{total}"
           + (f"  (+{d['in_play']} in play)" if d["state"] == "running" and d["in_play"] else ""),
           f"searches   {d['searches']}", "",
           f"{'worker':<18}{'positions':>10}{'share':>8}{'per min':>9}  last seen"]
    for x in d["workers"]:
        ago = "-" if x["ago"] is None else ("now" if x["ago"] < 15 else f"{clock(x['ago'])} ago")
        share = f"{100 * x['games'] / done:.0f}%" if done else "-"
        rate = f"{rates[x['name']]:.1f}" if x["name"] in rates else "-"
        out.append(f"{x['name'][:17]:<18}{x['games']:>10}{share:>8}{rate:>9}  {ago}")
    total_rate = sum(rates.values())
    if d["state"] == "running" and total_rate > 0:
        out += ["", f"{total_rate:.1f} positions/min in all; done in {clock(60 * (total - done) / total_rate)}"]
    out += ["", f"queued behind it: {queued}" if queued else "nothing queued behind it"]
    return out


def watch_main(args):
    """A live view of the running test (or of one test), redrawn in place until Ctrl-C."""
    link, test_id, history, shown = Link(args), args.id, [], None
    try:
        while True:
            try:
                queued = 0
                if not args.id:
                    s = link.json("/status")
                    queued = max(0, len(s["queued"]))
                    if s.get("ids"):
                        test_id = s["ids"][0]
                if not test_id:
                    lines = ["no test is running; waiting for one..."]
                else:
                    d = link.json(f"/status/{test_id}")
                    if "error" in d:
                        sys.exit(d["error"])
                    d = d["data"]
                    if shown != d["id"]:
                        shown, history = d["id"], []
                    # Games a minute of each worker, over the last minute and a half of this view.
                    now = time.monotonic()
                    history.append((now, {x["name"]: x["games"] for x in d["workers"]}))
                    history = [h for h in history if now - h[0] <= 90] or history[-1:]
                    t0, then = history[0]
                    rates = {n: 60 * (g - then.get(n, 0)) / (now - t0) for n, g in history[-1][1].items()} \
                        if now - t0 >= 5 and d["state"] == "running" else {}
                    lines = {"spsa": spsa_screen, "book": book_screen}.get(d.get("kind"), watch_screen)(d, rates, queued)
                lines.append(time.strftime("%H:%M:%S") + "  (Ctrl-C to leave; the test goes on)")
            except (OSError, ValueError, KeyError) as e:
                lines = [f"the hub is not answering ({e}); trying again..."]
            sys.stdout.write("\x1b[H\x1b[J" + "\n".join(lines) + "\n")
            sys.stdout.flush()
            time.sleep(args.every)
    except KeyboardInterrupt:
        print()
    finally:
        link.close()


def stop_main(args):
    link = Link(args)
    try:
        answer = link.json("/stop", {"id": args.id})
        print(answer.get("error") or f"test {answer['id']} {answer['note']}")
    finally:
        link.close()


# ----------------------------------------------------------------------- worker

def exe_name():
    return "esper.exe" if os.name == "nt" else "esper"


def blob(link, cache, digest):
    """A file by content hash, downloaded once."""
    path = os.path.join(cache, "blob", digest)
    if not os.path.exists(path):
        print(f"downloading {digest[:12]}...", flush=True)
        link.download(f"/blob/{digest}", path)
        if sha256_file(path) != digest:
            os.remove(path)
            raise RuntimeError(f"download of {digest[:12]} is damaged")
    return path


def rustc_facts():
    """rustc's host triple and LLVM major version."""
    out = subprocess.run(["rustc", "-vV"], capture_output=True, text=True).stdout
    host = re.search(r"^host: (\S+)", out, re.M)
    llvm = re.search(r"^LLVM version: (\d+)", out, re.M)
    return (host.group(1) if host else None), (llvm.group(1) if llvm else None)


def find_profdata(llvm):
    """An llvm-profdata of rustc's LLVM version (LLVM_PROFDATA, rustup's llvm-tools, or the PATH), or None."""
    found = [os.environ.get("LLVM_PROFDATA")]
    sysroot = subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True).stdout.strip()
    if sysroot:
        found += glob.glob(os.path.join(sysroot, "lib", "rustlib", "*", "bin", "llvm-profdata*"))
    found.append(shutil.which("llvm-profdata"))
    for tool in found:
        if not tool or not os.path.exists(tool):
            continue
        version = subprocess.run([tool, "--version"], capture_output=True, text=True).stdout
        m = re.search(r"LLVM version (\d+)", version)
        if m and m.group(1) == llvm:
            return tool
    return None


def cargo(src, target, flags, host=None):
    """One release build with these rustc flags; the path of the engine it made."""
    # CARGO_ENCODED_RUSTFLAGS carries paths with spaces, and replaces .cargo/config.toml's flags.
    env = dict(os.environ, CARGO_TARGET_DIR=target, CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags))
    env.pop("RUSTFLAGS", None)
    # An explicit --target keeps the flags off build scripts.
    done = subprocess.run(["cargo", "build", "--release"] + (["--target", host] if host else []),
                          cwd=src, env=env, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"cargo build failed:\n{done.stderr[-3000:]}")
    return os.path.join(target, *([host] if host else []), "release", exe_name())


def build_pgo(src, cache, nets):
    """A profile-guided build for this machine's CPU, as tools/pgo.sh makes one.

    The profile comes from the engine's bench on its embedded network and on
    each network in `nets` (the test's EvalFile): code the profile never saw is
    optimised as never run, and a network trained on that way searches far slower.
    """
    host, llvm = rustc_facts()
    profdata = find_profdata(llvm)
    if not host or not profdata:
        raise RuntimeError(f"no llvm-profdata for LLVM {llvm} (try `rustup component add llvm-tools`)")
    data = os.path.join(cache, "pgo-data")
    shutil.rmtree(data, ignore_errors=True)
    os.makedirs(data)
    try:
        gen = cargo(src, os.path.join(cache, "target-pgo-gen"), NATIVE + [f"-Cprofile-generate={data}"], host)
        runs = [(["bench", "13"], None)]
        runs += [([], f"setoption name EvalFile value {net}\nbench 13\nquit\n") for net in nets]
        for argv, stdin in runs:
            ran = subprocess.run([gen] + argv, input=stdin, capture_output=True, text=True, timeout=1800, cwd=src)
            if ran.returncode:
                raise RuntimeError(f"the training run failed: {ran.stderr[-500:]}")
        merged = os.path.join(data, "esper.profdata")
        raw = glob.glob(os.path.join(data, "*.profraw"))
        done = subprocess.run([profdata, "merge", "-o", merged] + raw, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"llvm-profdata merge failed: {done.stderr[-500:]}")
        # A hottest function that ran only a few hundred times means the profile is broken (see tools/pgo.sh).
        shown = subprocess.run([profdata, "show", merged], capture_output=True, text=True).stdout
        m = re.search(r"Maximum function count: (\d+)", shown)
        if not m or int(m.group(1)) < 100000:
            raise RuntimeError(f"the profile looks broken (maximum function count {m.group(1) if m else '?'})")
        use = NATIVE + [f"-Cprofile-use={merged}", "-Cllvm-args=-pgo-warn-missing-function=false"]
        return cargo(src, os.path.join(cache, "target-pgo-use"), use, host)
    except subprocess.TimeoutExpired:
        raise RuntimeError("the training run took too long")


def build(link, cache, sha, embeds, nets=(), plain=False):
    """The engine of one commit, built once: for this machine's CPU and with PGO, or as a plain release build.

    `nets` are network files (by content hash) the test loads with EvalFile; a
    PGO build is made for them, so it is kept apart from one made for others.
    """
    if plain:
        kind = "plain"
    else:
        kind = "pgo" + ("-" + hashlib.sha256("".join(sorted(nets)).encode()).hexdigest()[:12] if nets else "")
    out = os.path.join(cache, "bin", f"{sha}-{kind}", exe_name())
    if os.path.exists(out):
        return out
    src = os.path.join(cache, "src", sha)
    shutil.rmtree(src, ignore_errors=True)
    os.makedirs(src)
    print(f"building {sha[:10]}...", flush=True)
    with link.open(f"/src/{sha}", timeout=900) as r:
        data = r.read()
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        try:
            tar.extractall(src, filter="data")
        except TypeError:  # Python before 3.12
            tar.extractall(src)
    for path, digest in embeds.items():
        dest = os.path.join(src, *path.split("/"))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(blob(link, cache, digest), dest)
    t0 = time.monotonic()
    how = "plain"
    if plain:
        # One target folder for every commit: the dependencies are compiled once.
        made = cargo_plain(src, os.path.join(cache, "target"))
    else:
        try:
            made, how = build_pgo(src, cache, [blob(link, cache, net) for net in sorted(nets)]), "PGO, native CPU"
        except (RuntimeError, OSError, subprocess.SubprocessError) as e:
            print(f"PGO build of {sha[:10]} failed, building without it: {str(e).strip()[-600:]}", flush=True)
            made, how = cargo(src, os.path.join(cache, "target-native"), NATIVE), "native CPU, no PGO"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    shutil.copy2(made, out + ".tmp")
    os.replace(out + ".tmp", out)
    shutil.rmtree(src, ignore_errors=True)
    shutil.rmtree(os.path.join(cache, "pgo-data"), ignore_errors=True)
    print(f"built {sha[:10]} ({how}) in {time.monotonic() - t0:.0f} s", flush=True)
    return out


def cargo_plain(src, target):
    """`cargo build --release` as the repository configures it (the portable build)."""
    env = dict(os.environ, CARGO_TARGET_DIR=target)
    done = subprocess.run(["cargo", "build", "--release"], cwd=src, env=env, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"cargo build failed:\n{done.stderr[-3000:]}")
    return os.path.join(target, "release", exe_name())


def bench_nps(engine):
    """Nodes per second of the engine's own `bench`, best of two."""
    best = 0
    for _ in range(2):
        out = subprocess.run([engine], input="bench\nquit\n", capture_output=True, text=True, timeout=600).stdout
        m = re.search(r"NPS:\s*(\d+)", out)
        if m:
            best = max(best, int(m.group(1)))
    return best


def set_tunables(player, values):
    """Set T_ parameters with raw setoption lines: a build without `--features tune` takes
    them but does not list them, and python-chess refuses to configure an unlisted option.
    Queued on the engine's event loop, so they reach it before the next search."""
    proto = player.engine.protocol
    for name, value in values.items():
        proto.loop.call_soon_threadsafe(proto.send_line, f"setoption name {name} value {int(value)}")


class WindowsBusy:
    """Cores busy on this Windows machine since the last call (it has no load average)."""

    def __init__(self):
        import ctypes
        self.ctypes, self.cpus = ctypes, os.cpu_count() or 1
        self.last = self.read()

    def read(self):
        c = self.ctypes
        idle, kernel, user = c.c_ulonglong(), c.c_ulonglong(), c.c_ulonglong()
        if not c.windll.kernel32.GetSystemTimes(c.byref(idle), c.byref(kernel), c.byref(user)):
            raise OSError("GetSystemTimes failed")
        return idle.value, kernel.value + user.value  # kernel time includes idle time

    def __call__(self):
        now, last = self.read(), self.last
        self.last = now
        total = now[1] - last[1]
        return self.cpus * (1 - (now[0] - last[0]) / total) if total > 0 else 0.0


def machine_demand():
    """(a function giving the cores' worth of work this machine wants, whether it is already a
    one-minute average), or (None, False) where that cannot be measured.

    Linux and macOS: the one-minute load average, which also counts threads waiting for a
    core, so it shows by how much the machine is oversubscribed. Windows: cores busy.
    """
    if hasattr(os, "getloadavg"):
        try:
            os.getloadavg()
            return (lambda: os.getloadavg()[0]), True
        except OSError:
            pass
    if os.name == "nt":
        try:
            return WindowsBusy(), False
        except (OSError, AttributeError):
            pass
    return None, False


class LoadGate:
    """How many games this worker may play at once, given what else the machine is doing.

    A game keeps one engine thinking all the time, so `held` games want held * threads
    cores. Whatever the machine wants beyond that belongs to other programs (on the
    VPSs, lichess bots that search on every core), and games are played only on the
    cores those leave free: on a machine that is already full, none at all. Games on
    an oversubscribed machine are lost on time and tell nothing, and they slow the
    other programs down.

    The machine's demand is a one-minute average, so this worker's own share is
    averaged the same way before it is taken off; otherwise each game started or
    ended would look like a change in the other programs for a minute.
    """

    def __init__(self, slots, threads=1, spare=0, cpus=None, demand=None, averaged=True, say=None):
        self.slots, self.threads, self.spare = slots, max(1, threads), spare
        self.cpus = cpus or os.cpu_count() or 1
        self.demand, self.averaged, self.say = demand, averaged, say
        self.allowed, self.held = slots, 0
        self.ours = self.wanted = None  # one-minute averages, in cores
        self.other = 0.0
        self.cond = threading.Condition()
        self.said, self.said_at = slots, 0.0

    def enter(self, over):
        """Wait for a free slot; False if the test ended first."""
        with self.cond:
            while self.held >= self.allowed:
                if over.is_set():
                    return False
                self.cond.wait(1.0)
            if over.is_set():
                return False
            self.held += 1
            return True

    def leave(self):
        with self.cond:
            self.held -= 1
            self.cond.notify_all()

    def step(self, dt):
        """Measure again, `dt` seconds after the last time."""
        if self.demand is None:
            return
        try:
            wanted = float(self.demand())
        except (OSError, ValueError):
            return
        k = 1 - math.exp(-dt / 60.0)
        with self.cond:
            ours = self.held * self.threads
            self.ours = ours if self.ours is None else self.ours + k * (ours - self.ours)
            if self.averaged or self.wanted is None:
                self.wanted = wanted
            else:
                self.wanted += k * (wanted - self.wanted)
            self.other = max(0.0, self.wanted - self.ours)
            # Half a core of slack: the worker itself and the machine's small jobs are not a reason to drop a game.
            free = self.cpus - self.spare - self.other + 0.5
            allowed = min(self.slots, max(0, int(free // self.threads)))
            if allowed != self.allowed:
                self.allowed = allowed
                self.cond.notify_all()
            # Say so when games stop or start again, and otherwise at most once a minute.
            now = time.monotonic()
            if allowed != self.said and (allowed == 0 or self.said == 0 or now - self.said_at >= 60):
                if self.say:
                    self.say(f"other programs are using about {self.other:.1f} of {self.cpus} cores: "
                             f"playing {allowed} of {self.slots} games at once")
                self.said, self.said_at = allowed, now


def play_test(link, cache, test, concurrency, sprt, plain=False, load_aware=False, spare=0):
    """Play pairs of one test until the hub says stop. True if it ended, False if the hub went away."""
    spsa = test.get("kind", "sprt") == "spsa"
    sides = ("engine",) if spsa else ("new", "base")
    variant = test.get("variant")
    # The hub keeps such a test from a worker that did not say it can play it; refuse all the same.
    if variant and (variant not in link.can or spsa):
        raise RuntimeError(f"this worker cannot play a {variant} test: update its fleet.py and sprt.py")
    game = {"chess960": True} if variant == "chess960" else {}  # more arguments for sprt.play_game
    # An engine with several search threads takes that many cores: play that many fewer games at once.
    threads = engine_threads(test)
    if threads > 1:
        if "threads" not in link.can:
            raise RuntimeError(f"this worker cannot play a {threads}-thread test: update its fleet.py")
        concurrency = max(1, concurrency // threads)
    engines = {}
    for side in sides:
        nets = [v["file"] for k, v in test["options"][side].items() if isinstance(v, dict) and k == "EvalFile"]
        engines[side] = build(link, cache, test["commits"][side], test["embeds"][test["commits"][side]], nets, plain)
    options = {}
    for side in sides:
        options[side] = {k: (blob(link, cache, v["file"]) if isinstance(v, dict) else v)
                         for k, v in test["options"][side].items()}
    # T_ parameters are set apart from the listed options, with set_tunables before every game.
    tunables = {side: {k: v for k, v in o.items() if k.startswith("T_")} for side, o in options.items()}
    options = {side: {k: v for k, v in o.items() if not k.startswith("T_")} for side, o in options.items()}
    # Run each engine once before the threads all start it together: the first
    # launch of a new binary can take many seconds (Windows Defender scans it).
    for engine in set(engines.values()):
        try:
            listed = subprocess.run([engine], input="uci\nquit\n", capture_output=True, text=True, timeout=300).stdout
        except (OSError, subprocess.SubprocessError) as e:
            print(f"warm-up of {engine} failed: {e}", flush=True)
            continue
        if variant == "chess960" and "UCI_Chess960" not in listed:
            raise RuntimeError(f"{engine} has no UCI_Chess960 option: it cannot play Chess960")
    base_s, inc_s, nodes = test["base_s"], test["inc_s"], test["nodes"]
    if test.get("ref_nps") and not nodes:
        nps = bench_nps(engines[sides[-1]])
        if nps:
            factor = min(max(test["ref_nps"] / nps, 0.25), 8.0)
            base_s, inc_s = base_s * factor, inc_s * factor
            print(f"bench {nps} nps: time control scaled by {factor:.2f} to {base_s:.2f}+{inc_s:.3f}", flush=True)
    what = f"{nodes} nodes a move" if nodes else f"{base_s:g}+{inc_s:g}"
    if variant:
        what = f"{variant} at {what}"
    print(f"{'SPSA run' if spsa else 'test'} {test['id']}: playing {what}, {concurrency} games at once"
          + (f", {threads} threads an engine" if threads > 1 else ""), flush=True)
    over, gone, played = threading.Event(), threading.Event(), [0]
    demand, averaged = machine_demand() if load_aware else (None, False)
    gate = LoadGate(concurrency, threads, spare, demand=demand, averaged=averaged,
                    say=lambda line: print(f"test {test['id']}: {line}", flush=True))
    finished = threading.Event()

    def watch_load(period=5.0):
        idle = 0.0
        while not finished.wait(period):
            gate.step(period)
            # A thread learns that the test ended when it asks for a game. With every
            # game held back nobody asks, so ask here, or this worker would wait on a
            # finished test for as long as the machine stays busy.
            idle = idle + period if gate.held == 0 else 0.0
            if idle >= 30:
                idle = 0.0
                try:
                    now = link.json("/test")
                except (OSError, ValueError):
                    continue
                if now is None or now["id"] != test["id"] or now["stopped"]:
                    over.set()

    def ask(path, body):
        """Post, riding out a short outage; None once the hub has been gone for minutes."""
        for attempt in range(8):
            if over.is_set():
                return None
            try:
                with link.open(path, dict(body, test=test["id"])) as r:
                    return json.load(r)
            except (OSError, ValueError):
                time.sleep(5 * (attempt + 1))
        gone.set()
        return None

    def start(players):
        """Start the engines; False if one would not.

        An engine can be slow to start (a virus scanner reading a new binary, a busy
        machine); a start that timed out must not cost this thread for the whole test.
        """
        for player in players:
            for attempt in range(6):
                try:
                    player.start()
                    break
                except Exception as e:  # python-chess raises its own errors and asyncio's
                    try:
                        player.quit()
                    except Exception:
                        pass
                    if attempt == 5 or over.is_set():
                        print(f"an engine would not start ({type(e).__name__}: {e}); one thread fewer", flush=True)
                        return False
                    time.sleep(5 * (attempt + 1))
        return True

    def spsa_thread():
        plus, minus = (sprt.Player(engines["engine"], options["engine"]) for _ in range(2))
        if not start((plus, minus)):
            return
        try:
            while not over.is_set():
                if not gate.enter(over):
                    return
                try:
                    task = ask("/task", {})
                    if task is None or task.get("stop"):
                        over.set()
                        return
                    if "wait" in task:
                        time.sleep(task["wait"])
                        continue
                    scores, whys = [], []
                    for fen in task["fens"]:
                        pair = []
                        for white, black in ((plus, minus), (minus, plus)):
                            # Set before every game: an engine that failed is restarted with its defaults.
                            set_tunables(plus, task["plus"])
                            set_tunables(minus, task["minus"])
                            r, why = sprt.play_game(fen, white, black, base_s, inc_s, nodes=nodes)
                            score = r if white is plus else 1.0 - r
                            if why.startswith(("time forfeit", "engine error", "illegal")):
                                why += " (theta-)" if score == 1.0 else " (theta+)"
                            pair.append(score)
                            whys.append(why)
                        scores.append(pair)
                    answer = ask("/result", {"task": task["task"], "scores": scores, "why": whys})
                    played[0] += 2 * len(scores)
                    if answer is None or answer.get("stop"):
                        over.set()
                finally:
                    gate.leave()
        finally:
            plus.quit()
            minus.quit()

    def thread():
        new, base = sprt.Player(engines["new"], options["new"]), sprt.Player(engines["base"], options["base"])
        if not start((new, base)):
            return
        try:
            while not over.is_set():
                if not gate.enter(over):
                    return
                try:
                    task = ask("/task", {})
                    if task is None or task.get("stop"):
                        over.set()
                        return
                    if "wait" in task:
                        time.sleep(task["wait"])
                        continue
                    results = []
                    for white, black in ((new, base), (base, new)):
                        # Set before every game: an engine that failed is restarted with its defaults.
                        set_tunables(new, tunables["new"])
                        set_tunables(base, tunables["base"])
                        results.append(sprt.play_game(task["fen"], white, black, base_s, inc_s, nodes=nodes, **game))
                    (r1, why1), (r2, why2) = results
                    if why1.startswith(("time forfeit", "engine error", "illegal")):
                        why1 += " (new)" if r1 == 0.0 else " (base)"
                    if why2.startswith(("time forfeit", "engine error", "illegal")):
                        why2 += " (new)" if r2 == 1.0 else " (base)"
                    answer = ask("/result", {"pair": task["pair"], "s1": r1, "s2": 1.0 - r2, "why1": why1, "why2": why2})
                    played[0] += 2
                    if answer is None or answer.get("stop"):
                        over.set()
                finally:
                    gate.leave()
        finally:
            new.quit()
            base.quit()

    threads = [threading.Thread(target=spsa_thread if spsa else thread, daemon=True) for _ in range(concurrency)]
    threading.Thread(target=watch_load, daemon=True).start()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    finished.set()
    print(f"test {test['id']}: {'hub lost' if gone.is_set() else 'over'}, about {played[0]} games played here",
          flush=True)
    return not gone.is_set()


def clean_book(link, test, concurrency, stockfish):
    """Settle book positions for a bookclean run until the hub says stop. True if it ended, False if the hub went away."""
    import chess
    import chess.engine
    bc = load_bookclean()
    path = shutil.which(stockfish)
    if not path:
        raise RuntimeError(f"no Stockfish at {stockfish!r} (give the worker --stockfish PATH)")
    params = test["params"]
    print(f"book clean {test['id']}: depth {params['depth']} on {concurrency} Stockfish processes "
          f"of {test['threads']} threads", flush=True)
    over, gone, settled = threading.Event(), threading.Event(), [0]

    def ask(path_, body):
        for attempt in range(8):
            if over.is_set():
                return None
            try:
                with link.open(path_, dict(body, test=test["id"])) as r:
                    return json.load(r)
            except (OSError, ValueError):
                time.sleep(5 * (attempt + 1))
        gone.set()
        return None

    def thread():
        try:
            eng = chess.engine.SimpleEngine.popen_uci(path)
            eng.configure({"Threads": test["threads"], "Hash": test["hash"]})
        except Exception as e:
            print(f"Stockfish would not start ({type(e).__name__}: {e}); one thread fewer", flush=True)
            return
        try:
            while not over.is_set():
                task = ask("/task", {})
                if task is None or task.get("stop"):
                    over.set()
                    return
                if "wait" in task:
                    time.sleep(task["wait"])
                    continue
                results = []
                for pos in task["positions"]:
                    board = chess.Board(pos["fen"])
                    moves = [(k, chess.Move.from_uci(u), w) for k, (u, w) in enumerate(pos["moves"])]
                    known = pos.get("known") or {}
                    d = {"scores": dict(known.get("scores", {})), "best": known.get("best")}
                    records = []
                    bc.settle(board, moves, d, params, bc.make_search(eng, params["depth"], records.append))
                    results.append({"i": pos["i"], "records": records})
                answer = ask("/result", {"results": results})
                settled[0] += len(results)
                if answer is None or answer.get("stop"):
                    over.set()
        finally:
            eng.quit()

    threads = [threading.Thread(target=thread, daemon=True) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"book clean {test['id']}: {'hub lost' if gone.is_set() else 'over'}, {settled[0]} positions settled here",
          flush=True)
    return not gone.is_set()


def work_main(args):
    sprt = load_sprt()
    if not shutil.which("cargo"):
        print("cargo is not on the PATH: this worker can only take book cleaning runs, not games", flush=True)
    if not shutil.which(args.stockfish):
        print(f"no Stockfish at {args.stockfish!r}: this worker cannot take book cleaning runs", flush=True)
    cache = os.path.abspath(os.path.expanduser(args.cache))
    os.makedirs(cache, exist_ok=True)
    link = Link(args)
    # Chess960 needs a sprt.py whose play_game takes the variant (a worker may have a new fleet.py beside an old one).
    link.can = tuple(c for c in CAPABILITIES if c != "chess960" or "chess960" in sprt.play_game.__code__.co_varnames)
    print(f"worker {link.name}: {args.concurrency} threads, cache {cache}, hub {args.via or args.hub}", flush=True)
    failed, waiting = None, False
    try:
        while True:
            try:
                test = link.json("/test")
            except (OSError, ValueError):
                test = None
            if test is None or test["stopped"] or test["id"] == failed:
                if not waiting:
                    print("waiting for a test...", flush=True)
                    waiting = True
                time.sleep(10)
                continue
            waiting = False
            try:
                if test.get("kind") == "book":
                    clean_book(link, test, args.book_concurrency or args.concurrency, args.stockfish)
                else:
                    play_test(link, cache, test, args.concurrency, sprt, args.plain_build,
                              load_aware=not args.ignore_load, spare=args.spare)
            except Exception as e:  # a failed build or download: say so, and leave this test alone
                print(f"test {test['id']}: {e}", file=sys.stderr, flush=True)
                failed = test["id"]
    except KeyboardInterrupt:
        print("\nworker stopped", flush=True)
    finally:
        for e in list(sprt.ENGINES):
            try:
                e.quit()
            except Exception:
                pass
        link.close()


# ------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    h = sub.add_parser("hub", help="queue tests and coordinate the workers (runs all the time)")
    h.add_argument("--dir", default=os.path.join("~", ".esper-fleet"), help="where tests and files are kept")
    h.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1: reach it with --via)")
    h.add_argument("--port", type=int, default=PORT)
    h.add_argument("--token", help="shared secret (default: one made up on the first start and kept in --dir)")
    h.add_argument("--report", type=float, default=300.0, help="seconds between progress lines (default 300)")

    s = sub.add_parser("submit", help="start a test between two commits of this repository")
    add_hub_args(s)
    s.add_argument("--new", required=True, help="commit under test (branch, tag or hash)")
    s.add_argument("--base", required=True, help="reference commit")
    s.add_argument("--tc", default="8+0.08", help="base+increment in seconds (default 8+0.08)")
    s.add_argument("--nodes", type=int, help="search this many nodes per move instead of using a clock")
    s.add_argument("--threads", type=int, default=1,
                   help="search threads of both engines (default 1); a worker plays that many fewer games at once")
    s.add_argument("--hash", type=int, help="hash table of both engines in MB (default 16)")
    s.add_argument("--elo0", type=float, default=0.0)
    s.add_argument("--elo1", type=float, default=5.0)
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--beta", type=float, default=0.05)
    s.add_argument("--max-games", type=int, default=40000)
    s.add_argument("--openings", help="file with one FEN per line (default tools/openings.txt; "
                                      "with --chess960 the 960 start positions)")
    s.add_argument("--variant", choices=VARIANTS, default="standard", help="the game played (default standard)")
    s.add_argument("--chess960", dest="variant", action="store_const", const="chess960",
                   help="the same as --variant chess960")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--option", action="append", default=[], help="NAME=VALUE for both engines (@FILE sends a file)")
    s.add_argument("--new-option", action="append", default=[], help="NAME=VALUE for the new engine")
    s.add_argument("--base-option", action="append", default=[], help="NAME=VALUE for the base engine")
    s.add_argument("--embed", action="append", help="Git LFS file the build embeds (default: the one src/nnue.rs names)")
    s.add_argument("--ref-nps", type=int, help="scale each worker's time control by this over its bench nps")
    s.add_argument("--lease", type=float, default=900.0, help="seconds before an unreported pair is given out again")
    s.add_argument("--report", type=float, default=60.0, help="seconds between progress lines (default 60)")
    s.add_argument("--no-follow", action="store_true", help="queue the test and return")

    a = sub.add_parser("spsa", help="start an SPSA tuning run of the src/tune.rs parameters of one commit")
    add_hub_args(a)
    a.add_argument("--commit", default="HEAD", help="commit to tune (branch, tag or hash; default HEAD)")
    a.add_argument("--tc", default="8+0.08", help="base+increment in seconds (default 8+0.08)")
    a.add_argument("--nodes", type=int, help="search this many nodes per move instead of using a clock")
    a.add_argument("--pairs", type=int, default=10000, help="game pairs in all (default 10000)")
    a.add_argument("--batch", type=int, default=2, help="game pairs in one task, played in a row by one thread")
    a.add_argument("--params", default="", help="comma-separated parameters to tune (default all)")
    a.add_argument("--start", action="append", default=[], help="NAME=VALUE: start here, not at the default")
    a.add_argument("--c", action="append", default=[], help="NAME=VALUE: this parameter's c_end")
    a.add_argument("--c-frac", type=float, default=0.05,
                   help="c_end (the last perturbation) as a fraction of each parameter's range (default 0.05)")
    a.add_argument("--r-end", type=float, default=0.002,
                   help="a_end / c_end^2, as fishtest's R_end: the last step is r_end * c_end per game won")
    a.add_argument("--tunables-from", metavar="ENGINE",
                   help="read the parameters from this build with --features tune, not from src/tune.rs")
    a.add_argument("--openings", help="file with one FEN per line (default tools/openings.txt)")
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--option", action="append", default=[], help="NAME=VALUE for the engine (@FILE sends a file)")
    a.add_argument("--embed", action="append", help="Git LFS file the build embeds (default: the one src/nnue.rs names)")
    a.add_argument("--ref-nps", type=int, help="scale each worker's time control by this over its bench nps")
    a.add_argument("--lease", type=float, default=900.0, help="seconds before an unreported task is dropped")
    a.add_argument("--report", type=float, default=60.0, help="seconds between progress lines (default 60)")
    a.add_argument("--no-follow", action="store_true", help="queue the run and return")
    a.add_argument("--dry-run", action="store_true", help="show the parameters and schedule, send nothing")

    b = sub.add_parser("bookclean", help="run a tools/bookclean.py pass on the workers, then write the book")
    add_hub_args(b)
    if os.path.exists(os.path.join(HERE, "bookclean.py")):  # the hub's machine may have only this file and sprt.py
        load_bookclean().add_args(b)
    b.add_argument("--threads", type=int, default=1,
                   help="threads of each worker's Stockfish (default 1: one process a core searches fastest in all)")
    b.add_argument("--hash", type=int, default=256, help="MB of each worker's Stockfish (default 256)")
    b.add_argument("--batch", type=int, default=4, help="positions in one task (default 4)")
    b.add_argument("--lease", type=float, default=1800.0, help="seconds before an unreported position is given out again")
    b.add_argument("--report", type=float, default=60.0, help="seconds between progress lines (default 60)")
    b.add_argument("--no-follow", action="store_true", help="queue the run and return")

    w = sub.add_parser("work", help="play games for the hub (runs all the time)")
    add_hub_args(w)
    w.add_argument("--concurrency", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                   help="games at once (default half the logical CPUs)")
    w.add_argument("--spare", type=float, default=0.0,
                   help="cores to leave free for other programs, beyond what they already use (default 0)")
    w.add_argument("--ignore-load", action="store_true",
                   help="play --concurrency games at once whatever else the machine is doing")
    w.add_argument("--name", default=platform.node() or "worker", help="how this worker is listed")
    w.add_argument("--cache", default=os.path.join("~", ".cache", "esper-fleet"), help="builds and downloads")
    w.add_argument("--stockfish", default="stockfish", help="Stockfish for book cleaning runs (default: on the PATH)")
    w.add_argument("--book-concurrency", type=int,
                   help="Stockfish processes at once in a book cleaning run (default --concurrency)")
    w.add_argument("--plain-build", action="store_true",
                   help="build with plain `cargo build --release`, not for this machine's CPU with PGO")

    t = sub.add_parser("status", help="show the queue and the last results, or follow one test")
    add_hub_args(t)
    t.add_argument("id", nargs="?", help="follow this test")
    t.add_argument("--report", type=float, default=60.0)

    v = sub.add_parser("watch", help="a live view of the running test, redrawn in place")
    v.add_argument("id", nargs="?", help="a test to watch (default: whichever is running, one after another)")
    v.add_argument("--every", type=float, default=2.0, help="seconds between refreshes")
    add_hub_args(v)
    x = sub.add_parser("stop", help="end a test that is running or queued")
    add_hub_args(x)
    x.add_argument("id", help="the test's id (or its first characters)")

    args = ap.parse_args()
    {"hub": hub_main, "submit": submit_main, "spsa": spsa_main, "bookclean": bookclean_main, "work": work_main,
     "status": status_main,
     "stop": stop_main, "watch": watch_main}[
        args.command](args)


if __name__ == "__main__":
    main()
