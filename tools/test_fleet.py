#!/usr/bin/env python3
"""Tests of the Chess960 support in tools/fleet.py and tools/sprt.py.

    python3 -I tools/test_fleet.py

Needs python-chess. With ESPER_ENGINE set to an engine binary it also plays a
few short Chess960 games with it, through a hub and a worker in this process.
"""
import importlib.util
import os
import sys
import tempfile
import threading
import types
import unittest
from http.server import ThreadingHTTPServer

import chess

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("fleet", os.path.join(HERE, "fleet.py"))
fleet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fleet)
sprt = fleet.load_sprt()

SHA = {"new": "a" * 40, "base": "b" * 40}


def make_spec(**given):
    """fleet.make_spec for `submit` with these arguments, without reading any commit."""
    args = types.SimpleNamespace(
        new="new", base="base", tc="8+0.08", nodes=None, elo0=0.0, elo1=5.0, alpha=0.05, beta=0.05, max_games=40000,
        openings=None, seed=1, option=[], new_option=["Hash=8"], base_option=[], embed=None, ref_nps=None,
        lease=900.0, variant="standard")
    vars(args).update(given)

    def add_commit(ref, args, files, commits, embeds, side):
        commits[side] = SHA[side]
        embeds[SHA[side]] = {}

    saved = fleet.add_commit, fleet.git
    fleet.add_commit, fleet.git = add_commit, lambda *a, **k: 'println!("option name UCI_Chess960 type check");'
    try:
        return fleet.make_spec(args)[0]
    finally:
        fleet.add_commit, fleet.git = saved


class Served:
    """A hub in this process, on a port of its own."""

    def __init__(self, directory):
        self.hub = fleet.Hub(directory, sprt)
        for sha in SHA.values():
            open(self.hub.file("src", sha), "wb").close()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), fleet.make_handler(self.hub, "t"))
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def link(self, can=()):
        link = fleet.Link(types.SimpleNamespace(token="t", via=None, name="w", port=0,
                                                hub=f"http://127.0.0.1:{self.server.server_address[1]}"))
        link.can = can
        return link

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Openings(unittest.TestCase):
    def test_all_960(self):
        fens = [fleet.chess960_start(n) for n in range(960)]
        self.assertEqual(len(set(fens)), 960)
        for n, fen in enumerate(fens):
            want = chess.Board.from_chess960_pos(n)
            self.assertEqual(fen, want.shredder_fen(), n)
            board = chess.Board(fen, chess960=True)
            self.assertTrue(board.is_valid(), fen)
            self.assertEqual(board.chess960_pos(), n)
            self.assertEqual(board.castling_rights, want.castling_rights)
        self.assertTrue(fens[518].startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w HAha"))

    def test_default_set(self):
        a, b = make_spec(variant="chess960"), make_spec(variant="chess960", seed=2)
        self.assertEqual(sorted(a["openings"]), sorted(fleet.chess960_start(n) for n in range(960)))
        self.assertEqual(a["openings"], make_spec(variant="chess960")["openings"])
        self.assertNotEqual(a["openings"], b["openings"])


class Castling(unittest.TestCase):
    """What sprt.play_game relies on: python-chess's Chess960 board."""

    def test_king_takes_rook(self):
        # Kingside castling where the king on g1 stays and the rook comes round from h1.
        board = chess.Board("bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNN1KR w Hh - 0 1", chess960=True)
        move = board.parse_uci("g1h1")
        self.assertTrue(board.is_castling(move) and move in board.legal_moves)
        self.assertEqual(board.uci(move), "g1h1")
        board.push(move)
        self.assertEqual(board.piece_at(chess.G1), chess.Piece(chess.KING, chess.WHITE))
        self.assertEqual(board.piece_at(chess.F1), chess.Piece(chess.ROOK, chess.WHITE))
        self.assertFalse(board.has_castling_rights(chess.WHITE))
        # Without the flag the same position has no castling at all: the variant must reach the board.
        self.assertNotIn(chess.Move.from_uci("g1h1"),
                         chess.Board("bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNN1KR w Hh - 0 1").legal_moves)


class Standard(unittest.TestCase):
    def test_spec_and_description_unchanged(self):
        s = make_spec()
        self.assertEqual(sorted(s), sorted(fleet.GAME_KEYS + fleet.Run.KEYS + ("id", "lease")))
        with open(os.path.join(HERE, "openings.txt")) as f:
            self.assertEqual(sorted(s["openings"]), sorted(l.strip() for l in f if l.strip()))
        with tempfile.TemporaryDirectory() as d:
            run = fleet.Run(fleet.Hub(d, sprt), s)
            self.assertEqual(sorted(run.describe()), ["base_s", "commits", "embeds", "id", "inc_s", "kind", "nodes",
                                                      "options", "ref_nps", "stopped"])
            self.assertNotIn("chess960", run.title())
            self.assertEqual(fleet.needs(s), set())

    def test_option_refused(self):
        for variant in fleet.VARIANTS:
            with self.assertRaises(SystemExit):
                make_spec(variant=variant, option=["UCI_Chess960=true"])


class Load(unittest.TestCase):
    """LoadGate: games only on the cores other programs leave free."""

    def gate(self, other, slots=10, cpus=12, threads=1, spare=0):
        """A gate on a machine where other programs want `other[0]` cores, and its log."""
        said = []
        g = fleet.LoadGate(slots, threads, spare, cpus=cpus, say=said.append,
                           demand=lambda: other[0] + g.ours_now)
        g.ours_now = 0.0
        return g, said

    def run_gate(self, g, steps=60):
        """Let it settle: the games it allows are played, and count in the machine's load."""
        over = threading.Event()
        for _ in range(steps):
            while g.held < g.allowed:
                self.assertTrue(g.enter(over))
            while g.held > g.allowed:
                g.leave()
            g.step(5.0)
            g.ours_now = g.ours  # the load average follows this worker's games as slowly as the gate's own average

    def test_idle_machine_plays_everything(self):
        g, said = self.gate([0.0])
        self.run_gate(g)
        self.assertEqual(g.allowed, 10)
        self.assertEqual(said, [])

    def test_full_machine_plays_nothing_then_comes_back(self):
        other = [12.0]  # a bot searching on all 12 cores
        g, said = self.gate(other)
        self.run_gate(g)
        self.assertEqual((g.allowed, g.held), (0, 0))
        self.assertIn("playing 0 of 10", said[-1])
        other[0] = 0.0
        self.run_gate(g)
        self.assertEqual(g.allowed, 10)
        self.assertIn("playing 10 of 10", said[-1])

    def test_shares_a_partly_busy_machine(self):
        g, _ = self.gate([4.0])
        self.run_gate(g)
        self.assertEqual(g.allowed, 8)
        g, _ = self.gate([4.0], spare=2)
        self.run_gate(g)
        self.assertEqual(g.allowed, 6)

    def test_threads_take_that_many_cores(self):
        g, _ = self.gate([3.0], slots=3, threads=4)  # 9 cores free: two 4-thread games
        self.run_gate(g)
        self.assertEqual(g.allowed, 2)

    def test_unmeasured_machine_plays_everything(self):
        g = fleet.LoadGate(4, demand=None)
        g.step(5.0)
        self.assertEqual(g.allowed, 4)

    def test_a_held_back_thread_leaves_when_the_test_ends(self):
        g = fleet.LoadGate(1, cpus=4, demand=lambda: 8.0)
        g.step(5.0)
        self.assertEqual(g.allowed, 0)
        over = threading.Event()
        threading.Timer(0.2, over.set).start()
        self.assertFalse(g.enter(over))

    def test_this_machine_can_be_measured(self):
        demand, _ = fleet.machine_demand()
        self.assertIsNotNone(demand)
        self.assertGreaterEqual(demand(), 0.0)


class HubAndWorker(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.served = Served(self.dir.name)

    def tearDown(self):
        self.served.close()
        self.dir.cleanup()

    def test_only_able_workers_get_a_chess960_test(self):
        s = make_spec(variant="chess960", nodes=1000, max_games=4)
        new, old = self.served.link(fleet.CAPABILITIES), self.served.link()
        self.assertIn("chess960", new.json("/have", {"files": []})["can"])
        self.assertEqual(fleet.send_spec(new, s, {})["note"], "queued")
        self.assertEqual(old.json("/test"), {"id": None, "stopped": True})
        self.assertEqual(old.json("/task", {"test": s["id"]}), {"stop": True})
        test = new.json("/test")
        self.assertEqual(test["variant"], "chess960")
        task = new.json("/task", {"test": s["id"]})
        self.assertEqual(task["fen"], s["openings"][0])
        # A worker that was handed it anyway refuses before building anything.
        with self.assertRaises(RuntimeError):
            fleet.play_test(old, self.dir.name, test, 1, sprt)

    def test_standard_test_goes_to_every_worker(self):
        s = make_spec()
        old = self.served.link()
        fleet.send_spec(old, s, {})
        self.assertEqual(old.json("/test")["id"], s["id"])
        self.assertNotIn("variant", old.json("/test"))
        self.assertIn("fen", old.json("/task", {"test": s["id"]}))

    def test_result_names_the_workers_that_lost_on_time(self):
        s = make_spec(max_games=4)
        w = self.served.link()
        fleet.send_spec(w, s, {})
        for why1 in ("time forfeit (new)", "checkmate"):
            task = w.json("/task", {"test": s["id"]})
            w.json("/result", {"test": s["id"], "pair": task["pair"], "s1": 0.0, "s2": 0.5,
                               "why1": why1, "why2": "threefold_repetition"})
        summary = fleet.forfeit_warning({"time forfeit (new)": 1, "checkmate": 1}, {"w": 1})
        self.assertEqual(summary, ["  WARNING: 1 games lost on time (w 1)"])
        self.assertIn("WARNING: 1 games lost on time (w 1)", "\n".join(w.json("/status")["recent"]))
        # A result saved before workers were recorded still reads.
        self.assertEqual(fleet.forfeit_warning({"time forfeit (base)": 2}, {}), ["  WARNING: 2 games lost on time"])
        self.assertEqual(fleet.forfeit_warning({"checkmate": 2}, {}), [])

    def test_hub_refuses_what_it_cannot_run(self):
        s = dict(make_spec(variant="chess960"), variant="atomic")
        self.assertIn("older", self.served.hub.submit(s)["error"])

    def test_old_hub_is_not_sent_a_chess960_test(self):
        link = self.served.link()
        answers = link.json
        link.json = lambda path, body=None: {k: v for k, v in answers(path, body).items() if k != "can"}
        with self.assertRaises(SystemExit):
            fleet.send_spec(link, make_spec(variant="chess960"), {})
        self.assertEqual(self.served.hub.runs, {})

    def test_threads_need_an_able_worker(self):
        one = {"options": {"new": {"Threads": 1, "Hash": 16}, "base": {"Threads": 1, "Hash": 16}}}
        four = {"options": {"new": {"Threads": 4, "Hash": 64}, "base": {"Threads": 4, "Hash": 64}}}
        self.assertEqual(fleet.engine_threads(one), 1)
        self.assertEqual(fleet.needs(one), set())
        self.assertEqual(fleet.engine_threads(four), 4)
        self.assertEqual(fleet.needs(four), {"threads"})
        self.assertEqual(fleet.needs(dict(four, variant="chess960")), {"threads", "chess960"})
        self.assertIn("threads", fleet.CAPABILITIES)

    def test_tunables_need_an_able_worker(self):
        plain = {"options": {"new": {"Threads": 1, "Hash": 16}, "base": {"Threads": 1, "Hash": 16}}}
        tuned = {"options": {"new": {"Threads": 1, "Hash": 16, "T_LmrBase": "696"}, "base": {"Threads": 1, "Hash": 16}}}
        self.assertEqual(fleet.needs(plain), set())
        self.assertEqual(fleet.needs(tuned), {"tunables"})
        # An SPSA run sets its parameters itself, as every worker always could.
        self.assertEqual(fleet.needs(dict(tuned, kind="spsa")), set())
        self.assertIn("tunables", fleet.CAPABILITIES)
        with self.assertRaises(SystemExit):
            make_spec(new_option=["Hash=8", "T_LmrBase=high"])

    @unittest.skipUnless(os.environ.get("ESPER_ENGINE"), "set ESPER_ENGINE to play games")
    def test_tunable_games(self):
        """T_ options reach an engine that does not list them, before every game, and nothing else does."""
        engine = os.path.abspath(os.environ["ESPER_ENGINE"])
        s = make_spec(nodes=int(os.environ.get("ESPER_NODES", "2000")), max_games=4,
                      new_option=["Hash=8", "T_LmrBase=696"], base_option=["T_FutBase=152"])
        link = self.served.link(fleet.CAPABILITIES)
        fleet.send_spec(link, s, {})
        sent, configured = [], []
        saved, tunables, start = fleet.build, fleet.set_tunables, sprt.Player.start

        def recording_tunables(player, values):
            sent.append(dict(values))
            return tunables(player, values)

        def recording_start(player):
            configured.append(dict(player.options))
            return start(player)

        fleet.build, fleet.set_tunables, sprt.Player.start = lambda *a, **k: engine, recording_tunables, recording_start
        try:
            self.assertTrue(fleet.play_test(link, self.dir.name, link.json("/test"), 1, sprt))
        finally:
            fleet.build, fleet.set_tunables, sprt.Player.start = saved, tunables, start
        run = self.served.hub.runs[s["id"]]
        print("\n" + run.summary())
        self.assertEqual(run.state, "finished")
        self.assertFalse([w for w in run.reasons if w.startswith(("illegal", "engine error", "time forfeit"))])
        self.assertTrue(configured)
        self.assertFalse([k for o in configured for k in o if k.startswith("T_")])
        self.assertGreaterEqual(sent.count({"T_LmrBase": "696"}), 4)
        self.assertGreaterEqual(sent.count({"T_FutBase": "152"}), 4)

    @unittest.skipUnless(os.environ.get("ESPER_ENGINE"), "set ESPER_ENGINE to play games")
    def test_games(self):
        engine = os.path.abspath(os.environ["ESPER_ENGINE"])
        s = make_spec(variant="chess960", nodes=int(os.environ.get("ESPER_NODES", "2000")),
                      max_games=int(os.environ.get("ESPER_GAMES", "8")))
        link = self.served.link(fleet.CAPABILITIES)
        fleet.send_spec(link, s, {})
        castles, games, push, play = [], [], chess.Board.push, sprt.play_game

        def recording_push(board, move):
            # Only the moves of the game: python-chess pushes others itself, looking for repetitions.
            if board.is_castling(move) and sys._getframe(1).f_code.co_name == "play_game":
                self.assertTrue(board.chess960)
                castles.append((board.fen(), board.uci(move)))
            return push(board, move)

        def recording_game(fen, *a, **k):
            self.assertEqual(k.get("chess960"), True)
            games.append((fen, play(fen, *a, **k)))
            return games[-1][1]

        saved = fleet.build
        fleet.build, chess.Board.push, sprt.play_game = lambda *a, **k: engine, recording_push, recording_game
        try:
            self.assertTrue(fleet.play_test(link, self.dir.name, link.json("/test"), 2, sprt))
        finally:
            fleet.build, chess.Board.push, sprt.play_game = saved, push, play
        run = self.served.hub.runs[s["id"]]
        print("\n" + run.summary())
        for fen, (result, why) in games:
            print(f"  {fen}  {result}  {why}")
        print(f"  {len(castles)} castling moves, such as " + ", ".join(f"{u} in {f}" for f, u in castles[:3]))
        self.assertEqual(run.state, "finished")
        self.assertGreaterEqual(sum(run.wdl), s["max_games"])
        self.assertFalse([w for w in run.reasons if w.startswith(("illegal", "engine error", "time forfeit"))])
        self.assertTrue(castles)


if __name__ == "__main__":
    unittest.main(verbosity=2)
