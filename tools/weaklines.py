"""Work out an opening for the engine to play against weaker opponents.

    python3 tools/weaklines.py --stockfish /usr/bin/stockfish      # the King's Indian
    python3 tools/weaklines.py --count                             # what the cache holds so far

The book answers 1.d4 with the Nimzo-Indian, the Queen's Indian, the Queen's
Gambit and the Gruenfeld, which hold an equal opponent and draw too often with
a weaker one. Stockfish rates the King's Indian a quarter of a pawn below the
Gruenfeld, so bookclean took it out; against a weaker opponent that quarter of
a pawn buys a closed centre and a game that is still alive at move 30.

This builds the engine's side of it as a tree from --start (1.d4):

  * Black's first moves are those of --setup (Nf6, g6, Bg7), whatever White
    plays, as long as each is within --setup-margin centipawns of the best move;
    a line where one is not ends there and is left to the book.
  * After that Black plays Stockfish's best move and every move within --keep
    centipawns of it, but never ...d7-d5, which is the Gruenfeld. The best move
    gets weight 1000, a move g centipawns worse 1000 - 40 g.
  * White plays every move within --white-margin centipawns of its best (the
    best --white-moves of them) and every move the book has for the position,
    each as often as exp(-loss / 30), a book move the search did not rate
    counting as --white-margin worse. The last move of each line of --also
    is followed as often as White's best move, however the search rates it
    (the Trompowsky, the Four Pawns, the Averbakh).

A line ends at --max-ply plies or where it is reached less often than --reach.
Only Black's moves are written, to --out (books/weak-lines.bin, a Polyglot
file). The book itself does not change: tools/repertoire.py mixes these lines
into esper-prep-weak.bin and the weaker opponents' files, which the engine
plays from before its book.

Searches run one thread each in --jobs Stockfish processes and are kept in
--cache, so a run can be stopped and started again. Needs python-chess.
"""
import argparse, json, math, os, sys, threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import chess, chess.engine, chess.polyglot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bookclean, bookgrow

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Searches:
    """Multi-line Stockfish searches by position, cached, several at once."""

    def __init__(self, args):
        self.args, self.done, self.lock, self.local, self.engines = args, {}, threading.Lock(), threading.local(), []
        if os.path.exists(args.cache):
            for line in open(args.cache):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r["depth"] >= args.depth:
                    self.done[(r["epd"], r["lines"], r["no"])] = r
        os.makedirs(os.path.dirname(args.cache), exist_ok=True)
        self.out = open(args.cache, "a")

    def key(self, board, lines, no):
        return bookclean.epd(board.fen()), lines, " ".join(sorted(m.uci() for m in no))

    def get(self, board, lines, no=()):
        """[(move, centipawns for the side to move)], best first; `no` are left out."""
        key = self.key(board, lines, no)
        if key not in self.done:
            eng = getattr(self.local, "eng", None)
            if eng is None:
                eng = self.local.eng = chess.engine.SimpleEngine.popen_uci(self.args.stockfish)
                eng.configure({"Threads": 1, "Hash": self.args.hash})
                with self.lock:
                    self.engines.append(eng)
            roots = [m for m in board.legal_moves if m not in no]
            infos = eng.analyse(board, chess.engine.Limit(depth=self.args.depth), multipv=min(lines, len(roots)),
                                root_moves=roots)
            r = {"epd": key[0], "lines": lines, "no": key[2], "depth": self.args.depth,
                 "pv": [[i["pv"][0].uci(), bookclean.cp(i)] for i in infos if i.get("pv")]}
            with self.lock:
                self.done[key] = r
                self.out.write(json.dumps(r) + "\n")
                self.out.flush()
        return [(chess.Move.from_uci(u), s) for u, s in self.done[key]["pv"]]

    def close(self):
        for eng in self.engines:
            eng.quit()
        self.out.close()


def book_moves(book, board, min_weight=10):
    """The moves the book may play here."""
    entries, by_key = book
    moves = bookclean.book_moves(board, entries, by_key.get(chess.polyglot.zobrist_hash(board), ()))
    return [m for _, m, _ in bookclean.playable(moves, min_weight) if m in board.legal_moves]


def grow(args, sf, book, say):
    """{epd: (board, {move: weight})} for the engine's positions, and notes."""
    start = chess.Board()
    for san in args.start.split():
        start.push_san(san)
    us = start.turn
    setup = args.setup.split()
    chosen, dropped, level, n = {}, [], {bookclean.epd(start.fen()): (start, 1.0, 0)}, 0
    also = defaultdict(list)  # position -> the moves of --also there
    for line in filter(None, (l.strip() for l in args.also.split("|"))):
        b = chess.Board()
        *before, last = line.split()
        for san in before:
            b.push_san(san)
        also[bookclean.epd(b.fen())].append(b.parse_san(last))

    def expand(item):
        board, prob, made = item
        if board.is_game_over():
            return board, prob, made, None
        if board.turn == us:
            no = [m for m in board.legal_moves if board.piece_type_at(m.from_square) == chess.PAWN
                  and chess.square_name(m.from_square) + chess.square_name(m.to_square) in args.never.split()]
            return board, prob, made, sf.get(board, 3, tuple(no))
        return board, prob, made, sf.get(board, args.white_moves)

    with ThreadPoolExecutor(args.jobs) as pool:
        while level:
            n += 1
            nxt = {}

            def push(board, move, prob, made):
                after = board.copy()
                after.push(move)
                if len(after.move_stack) > args.max_ply or prob < args.reach:
                    return
                key = bookclean.epd(after.fen())
                old = nxt.get(key)
                nxt[key] = (after, prob + (old[1] if old else 0), max(made, old[2] if old else 0))

            for board, prob, made, pv in pool.map(expand, list(level.values())):
                if not pv:
                    continue
                best = pv[0][1]
                if board.turn == us:
                    if made < len(setup):
                        try:
                            want = board.parse_san(setup[made])
                        except ValueError:
                            dropped.append((prob, board, setup[made], None))
                            continue
                        score = dict(pv).get(want)
                        if score is None:
                            after = board.copy()
                            after.push(want)
                            score = -sf.get(after, 1)[0][1]
                        if best - score > args.setup_margin:
                            dropped.append((prob, board, setup[made], best - score))
                            continue
                        moves = {want: 1000}
                    else:
                        moves = {m: 1000 - 40 * (best - s) for m, s in pv if best - s <= args.keep}
                    chosen[bookclean.epd(board.fen())] = (board, moves)
                    total = sum(moves.values())
                    for m, w in moves.items():
                        push(board, m, prob * w / total, made + 1)
                else:
                    loss = {m: best - s for m, s in pv if best - s <= args.white_margin}
                    for m in book_moves(book, board):
                        loss.setdefault(m, args.white_margin)
                    for m in also[bookclean.epd(board.fen())]:
                        loss[m] = 0  # as likely as the best move, or the line would be too rare to keep
                    share = {m: math.exp(-g / 30) for m, g in loss.items()}
                    total = sum(share.values())
                    for m, s in share.items():
                        push(board, m, prob * s / total, made)
            say(f"  ply {len(args.start.split()) + n}: {len(nxt)} positions next, {len(chosen)} of the engine's so far, "
                f"{len(sf.done)} searches kept")
            level = nxt
    return chosen, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="d4", help="the moves before the tree, in SAN")
    ap.add_argument("--setup", default="Nf6 g6 Bg7", help="the engine's first moves, in SAN")
    ap.add_argument("--never", default="d7d5", help="pawn moves the engine does not play (from and to squares)")
    ap.add_argument("--book", default=os.path.join(ROOT, "books", "esper.bin"))
    ap.add_argument("--out", default=os.path.join(ROOT, "books", "weak-lines.bin"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "training", "lichess", "review", "weaklines.jsonl"))
    ap.add_argument("--stockfish", default="stockfish")
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2 - 2))
    ap.add_argument("--hash", type=int, default=256, help="MB for each Stockfish")
    ap.add_argument("--reach", type=float, default=1 / 300, help="leave lines reached less often than this")
    ap.add_argument("--max-ply", type=int, default=22)
    ap.add_argument("--keep", type=int, default=12, help="the engine's moves this close to the best are played too")
    ap.add_argument("--setup-margin", type=int, default=60)
    ap.add_argument("--white-margin", type=int, default=40)
    ap.add_argument("--white-moves", type=int, default=4)
    ap.add_argument("--also", default="d4 Nf6 Bg5|d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 f4|d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Be2 O-O Bg5",
                    help="lines, | between them, whose last move White plays as often as its best move")
    ap.add_argument("--count", action="store_true", help="only say what --cache holds")
    args = ap.parse_args()

    def say(s):
        print(s, flush=True)

    sf = Searches(args)
    if args.count:
        say(f"{len(sf.done)} searches at depth {args.depth} or more in {args.cache}")
        return
    book = bookclean.read_book(args.book)
    try:
        chosen, dropped = grow(args, sf, book, say)
    finally:
        sf.close()
    entries = []
    for board, moves in chosen.values():
        key = chess.polyglot.zobrist_hash(board)
        entries += [(key, bookgrow.encode(board, m), max(1, round(w)), 0) for m, w in moves.items()]
    bookgrow.write_book(args.out, entries)
    say(f"{os.path.relpath(args.out, ROOT)}: {len(chosen)} positions, {len(entries)} moves")
    for prob, board, san, gap in sorted(dropped, key=lambda d: -d[0]):
        why = "is not legal" if gap is None else f"is {gap} cp below the best move"
        say(f"  left to the book ({100 * prob:.1f}% of games): {san} {why} after {chess.Board().variation_san(board.move_stack)}")


if __name__ == "__main__":
    main()
