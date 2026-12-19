#!/usr/bin/env python3
"""Take the bad moves out of the opening book with Stockfish.

    python3 tools/bookclean.py                         # reach 1/1000, depth 20
    python3 tools/bookclean.py --reach 0.0001          # go deeper into the book
    python3 tools/bookclean.py --count                 # only count the positions
    python3 tools/bookclean.py --no-search             # write the book from the cache so far
    python3 tools/bookclean.py --seed games/*.pgn      # and every position the bot met
    python3 tools/bookclean.py --stockfish /usr/bin/stockfish --threads 16

The book was checked once with the engine's own 40,000-node search, which let
some poor moves through (after 1.d4 Nf6 2.c4 e6 3.Nf3 b6 4.g3 Ba6 5.b3 Bb4+
6.Bd2 Be7 7.Bg2 c6 8.O-O d5 9.Bc3 Ne4 10.Ne5 Nxc3 11.Nxc3 the book plays
11...f6 a third of the time, about two pawns worse than 11...O-O).

This walks the book from the start position twice, once with the engine
playing White and once Black. On the engine's turn it follows the moves the
engine may play (weight at least --min-weight percent of the heaviest), each
as often as its weight says; on the opponent's turn it follows every book move,
since the opponent can play anything (1.d4 Nf6 2.Bf4 matters even though the
book's own White hardly ever plays it), half by weight and half evenly. It
stops where a line is reached less often than --reach.

In every position reached with the engine to move, Stockfish searches the
whole position to --depth for the best move, and the moves the engine may play
to the same depth. A book move is given weight 0, which the engine does not
play while a heavier move is stored, if it scores --margin centipawns or more below the best move
(--early-margin in the first --early-plies plies), or if it scores --floor or
less and some move is at least --floor-gap better. Taking out the heaviest
moves can lift a light one over --min-weight, so the moves that become
playable are searched and judged in turn. A position whose moves all go is taken
out of the book (a lone weight-0 move would still be played), and the engine
searches it. Nothing else in the book changes.

Scores are kept in --cache (one JSON line a position, later lines adding to
earlier ones), so the pass can be stopped and started again, and a later pass
with a smaller --reach only searches the new positions. The result is written
to --out; check it, then copy it over books/esper.bin and rebuild. Needs
python-chess.

`tools/fleet.py bookclean` hands the searches to the fleet's workers instead,
and writes the book the same way when they are done.
"""

import argparse, json, os, struct, sys, time
from collections import defaultdict

import chess, chess.engine, chess.pgn, chess.polyglot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_book(path):
    data = open(path, "rb").read()
    entries = [list(struct.unpack(">QHHI", data[i:i + 16])) for i in range(0, len(data) - 15, 16)]
    by_key = defaultdict(list)
    for i, e in enumerate(entries):
        by_key[e[0]].append(i)
    return entries, by_key


def to_move(board, raw):
    """A Polyglot move as python-chess's (castling is the king taking its rook)."""
    frm, to, promo = (raw >> 6) & 63, raw & 63, (raw >> 12) & 7
    if board.piece_type_at(frm) == chess.KING and board.color_at(to) == board.turn:
        to = chess.square(6 if chess.square_file(to) > chess.square_file(frm) else 2, chess.square_rank(frm))
    m = chess.Move(frm, to, promotion=promo + 1 if promo else None)
    return m if m in board.legal_moves else None


def book_moves(board, entries, idx):
    """(entry index, move, weight) of every legal book move with weight above 0."""
    moves = []
    for i in idx:
        m = to_move(board, entries[i][1])
        if m and entries[i][2] > 0 and all(m != x for _, x, _ in moves):
            moves.append((i, m, entries[i][2]))
    return moves


def playable(moves, min_weight):
    top = max((w for _, _, w in moves), default=0)
    return [(i, m, w) for i, m, w in moves if 100 * w >= min_weight * top]


def walk(entries, by_key, reach, min_weight):
    """Book positions with the engine to move, reached at least `reach` of the
    time with the engine playing White or Black, most likely first:
    [(probability, fen)]."""
    best = {}
    for us in (chess.WHITE, chess.BLACK):
        stack = [(chess.Board(), 1.0)]
        while stack:
            board, p = stack.pop()
            key = chess.polyglot.zobrist_hash(board)
            if best.get((key, us), (0,))[0] >= p:
                continue
            idx = by_key.get(key)
            if not idx:
                continue
            moves = book_moves(board, entries, idx)
            if not moves:
                continue
            best[(key, us)] = (p, board.fen(), board.turn == us)
            if board.turn == us:
                moves = playable(moves, min_weight)
                total = sum(w for _, _, w in moves)
                shares = [w / total for _, _, w in moves]
            else:
                total = sum(w for _, _, w in moves)
                shares = [(w / total + 1 / len(moves)) / 2 for _, _, w in moves]
            for (_, m, _), share in zip(moves, shares):
                if p * share >= reach:
                    nb = board.copy(stack=False)
                    nb.push(m)
                    stack.append((nb, p * share))
    return sorted((p, fen) for p, fen, ours in best.values() if ours)[::-1]


def seeded(paths, entries, by_key):
    """Every book position along the games in these PGN files: [fen]."""
    fens = []
    for path in paths:
        with open(path, errors="replace") as f:
            while (game := chess.pgn.read_game(f)) is not None:
                board = game.board()
                # Not only up to the first gap: a prep move or a search can step
                # past a position the book lacks and land back in the book.
                for m in game.mainline_moves():
                    if book_moves(board, entries, by_key.get(chess.polyglot.zobrist_hash(board), [])):
                        fens.append(board.fen())
                    board.push(m)
    return list(dict.fromkeys(fens))


def ply(board):
    return 2 * (board.fullmove_number - 1) + (board.turn == chess.BLACK)


def cp(info):
    return info["score"].relative.score(mate_score=10000)


JUDGE = ("depth", "margin", "early_margin", "early_plies", "floor", "floor_gap", "min_weight")


def add_args(ap):
    """The options of a pass, shared with `fleet.py bookclean`."""
    ap.add_argument("--book", default=os.path.join(ROOT, "books/esper.bin"))
    ap.add_argument("--out", default=os.path.join(ROOT, "books/esper-clean.bin"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "books/bookclean-sf.jsonl"))
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--reach", type=float, default=0.001)
    ap.add_argument("--margin", type=int, default=50, help="centipawns below the best that removes a move")
    ap.add_argument("--early-margin", type=int, default=50, help="--margin in the first --early-plies plies")
    ap.add_argument("--early-plies", type=int, default=20)
    ap.add_argument("--floor", type=int, default=-60, help="a move scoring this or less goes if ...")
    ap.add_argument("--floor-gap", type=int, default=15, help="... some move is at least this much better")
    ap.add_argument("--min-weight", type=int, default=10, help="the engine's BookMinWeight")
    ap.add_argument("--no-recheck-cached", dest="recheck_cached", action="store_false",
                    help="judge only the positions the walk and --seed reach, not every position in --cache")
    ap.add_argument("--seed", nargs="*", default=[], metavar="PGN",
                    help="also judge every book position along these games, however rarely reached")
    ap.add_argument("--only", metavar="FILE",
                    help="judge only the positions whose FEN is a line of FILE (reached or not), and those --seed reaches")


def settle(board, moves, d, params, search):
    """Judge one position: [(id, move, score, best)] to remove, or None if it needs
    a search and `search` is None. `moves` are its book moves as (id, move, weight),
    `d` = {"scores": {uci: cp}, "best": [uci, cp] or None} what is known of it, and
    `search(board, need_best, moves, d)` scores the moves and the best move into d."""
    margin = params["early_margin"] if ply(board) < params["early_plies"] else params["margin"]
    gone = []
    while True:
        left = [x for x in moves if all(x[0] != g[0] for g in gone)]
        play = playable(left, params["min_weight"])
        need = [m for _, m, _ in play if m.uci() not in d["scores"]]
        # A record of an older format has no best move, only scores: with every
        # playable move scored, the best of all scores known stands in for it
        # (removing more, never less, than a fresh search might).
        stale = d["best"] is None and not need and d["scores"]
        if not stale and (d["best"] is None or need or d["best"][0] not in d["scores"]):
            if search is None:
                return None
            search(board, d["best"] is None, [m for _, m, _ in play], d)
        known = [d["scores"][d["best"][0]]] if d["best"] and d["best"][0] in d["scores"] else []
        top = max(known + list(d["scores"].values()) + [d["scores"][m.uci()] for _, m, _ in play])
        out = [(i, m, d["scores"][m.uci()], top) for i, m, _ in play
               if top - d["scores"][m.uci()] >= margin
               or (d["scores"][m.uci()] <= params["floor"] and top - d["scores"][m.uci()] >= params["floor_gap"])]
        if not out:
            return gone
        gone += out


def make_search(eng, depth, sink):
    """A `search` for settle() with this engine; every search's record goes to sink(record)."""
    name = eng.id.get("name", "stockfish").lower()

    def search(board, need_best, moves, d):
        """Find the best move if need be, then score it and `moves` in one
        search, so that their scores compare."""
        rec = {"fen": board.fen(), "depth": depth, "engine": name, "scores": {}}
        if need_best:
            info = eng.analyse(board, chess.engine.Limit(depth=depth))
            rec["best"] = [info["pv"][0].uci(), cp(info)]
        best = chess.Move.from_uci(rec.get("best", d["best"])[0])
        moves = moves + [best] * (best not in moves)
        infos = eng.analyse(board, chess.engine.Limit(depth=depth), multipv=len(moves), root_moves=moves)
        rec["scores"] = {i["pv"][0].uci(): cp(i) for i in infos if i.get("pv")}
        for m in moves:  # never ask again for a move the search gave no line for
            rec["scores"].setdefault(m.uci(), -10000)
        d["scores"].update(rec["scores"])
        if "best" in rec:
            d["best"] = rec["best"]
        sink(rec)

    return search


def add_record(done, r, depth):
    """One cache line into `done` (fen -> what is known), if searched deep enough."""
    if r["depth"] >= depth:
        d = done[r["fen"]]
        d["scores"].update(r.get("scores", {}))
        if r.get("best"):
            d["best"] = r["best"]


class Pass:
    """The book, the positions a pass judges, and what the cache knows of them."""

    def __init__(self, args):
        self.args = args
        self.params = {k: getattr(args, k) for k in JUDGE}
        self.entries, self.by_key = read_book(args.book)
        self.todo = walk(self.entries, self.by_key, args.reach, args.min_weight)
        # Every position along the seed games, including those the walk reaches
        # anyway, so that --only keeps them too.
        seeds = set(seeded(args.seed, self.entries, self.by_key)) if args.seed else set()
        if args.seed:
            have = {fen for _, fen in self.todo}
            extra = [(0.0, fen) for fen in sorted(seeds) if fen not in have]
            print(f"{len(extra)} more positions from the games in {len(args.seed)} PGN files", flush=True)
            self.todo = extra + self.todo
        # fen -> {"scores": {uci: centipawns for the side to move}, "best": [uci, cp]}, the
        # best move scored in the same search as the book moves (a lone search scores differently);
        # a cached line counts only at this depth or more, and later lines add to earlier ones.
        self.done = defaultdict(lambda: {"scores": {}, "best": None})
        if os.path.exists(args.cache):
            for line in open(args.cache):
                add_record(self.done, json.loads(line), args.depth)
        if args.recheck_cached:
            # Every position some earlier pass searched, however rarely it is
            # reached now: a cached record without the best move (an older
            # format), or one whose moves have changed, is judged again rather
            # than left in the book because the walk no longer gets there. A
            # 35 cp worse Na5 survived a 20 cp pass that way, scored but below
            # --reach, and lost a game.
            have = {fen for _, fen in self.todo}
            extra = [(0.0, fen) for fen in self.done if fen not in have
                     and playable(self.moves(chess.Board(fen)), args.min_weight)]
            print(f"{len(extra)} more positions from earlier passes in {args.cache}", flush=True)
            self.todo = self.todo + extra
        if getattr(args, "only", None):
            keep = {line.strip() for line in open(args.only) if line.strip()}
            have = {fen for _, fen in self.todo}
            self.todo = [(p, fen) for p, fen in self.todo if fen in keep or fen in seeds] + \
                [(0.0, fen) for fen in sorted(keep) if fen not in have and playable(self.moves(chess.Board(fen)), args.min_weight)]
            print(f"{len(self.todo)} positions kept by --only {args.only} and --seed", flush=True)
        self.new = [(p, fen) for p, fen in self.todo if self.judge(fen, None) is None]
        print(f"{len(self.entries)} book entries; {len(self.todo)} positions reached at least {args.reach:g} "
              f"of the time; {len(self.new)} need searching", flush=True)

    def moves(self, board):
        return book_moves(board, self.entries, self.by_key[chess.polyglot.zobrist_hash(board)])

    def judge(self, fen, search):
        board = chess.Board(fen)
        return settle(board, self.moves(board), self.done[fen], self.params, search)

    def write(self):
        removed = emptied = 0
        for p, fen in self.todo:
            gone = self.judge(fen, None)
            if not gone:
                continue
            board = chess.Board(fen)
            for i, m, s, top in gone:
                print(f"remove {board.san(m):7} ({s:+} cp, best {top:+}, p {p:.4f}) in {fen}")
                self.entries[i][2] = 0
                removed += 1
            if not playable(self.moves(board), self.args.min_weight):
                emptied += 1
        keep = {k for k, idx in self.by_key.items() if any(self.entries[i][2] > 0 for i in idx)}
        with open(self.args.out, "wb") as f:
            for e in self.entries:
                if e[0] in keep:
                    f.write(struct.pack(">QHHI", *e))
        print(f"{removed} moves removed, {emptied} positions taken out of the book; wrote {self.args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    ap.add_argument("--stockfish", default="stockfish")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--hash", type=int, default=1024, help="MB")
    ap.add_argument("--limit", type=int, default=0, help="search at most this many new positions (for a test)")
    ap.add_argument("--no-search", action="store_true",
                    help="search nothing: judge only the positions already in --cache, and write --out")
    ap.add_argument("--count", action="store_true", help="count the positions to search, then stop")
    args = ap.parse_args()

    run = Pass(args)
    if args.count:
        return
    new = [] if args.no_search else run.new
    if args.limit:
        new = new[:args.limit]
    if new:
        eng = chess.engine.SimpleEngine.popen_uci(args.stockfish)
        eng.configure({"Threads": args.threads, "Hash": args.hash})
        cache = open(args.cache, "a")

        def sink(rec):
            cache.write(json.dumps(rec) + "\n")
            cache.flush()

        search = make_search(eng, args.depth, sink)
        start = time.time()
        for n, (p, fen) in enumerate(new, 1):
            run.judge(fen, search)
            if n % 25 == 0 or n == len(new):
                rate = (time.time() - start) / n
                print(f"{n}/{len(new)} searched, {rate:.1f}s each, about {rate * (len(new) - n) / 60:.0f} min left", flush=True)
        cache.close()
        eng.quit()
    run.write()


if __name__ == "__main__":
    sys.exit(main())
