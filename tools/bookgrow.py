#!/usr/bin/env python3
"""Grow the opening book with Stockfish, along the positions games reach.

    python3 tools/bookgrow.py prep --seed games/*.pgn          # write the positions to search
    python3 tools/fleet.py bookclean --book books/grow-tmp.bin --only books/grow-fens.txt \\
            --depth 24 --margin 20 --early-margin 20 --out /dev/null    # search them (or tools/bookclean.py)
    python3 tools/bookgrow.py finish                           # add the moves that passed

The book only holds positions a clean has searched. This adds more of them:
the positions within --max-ply plies of the start that the seed games reach
and the book lacks. `prep` writes a scratch book in which each such position
holds the moves the games played there, so that a bookclean pass over just
those positions (--only) searches each one for its best move and scores the
played moves in the same search; the scores go to bookclean's --cache as
usual, on one machine or the fleet.

`finish` then adds to the real book, for every position --cache has a best
move for at --depth or more and the book lacks (the grown positions, and those
earlier cleans emptied): the best move, and each scored move within --margin
centipawns of it. The best move gets weight 1000, a move g centipawns worse
1000 - 40 g, so with --margin 20 every added move is above the engine's
BookMinWeight and the engine varies between them by weight. Positions already
in the book are left alone. Needs python-chess.
"""

import argparse, json, os, struct, sys
from collections import Counter, defaultdict

import chess, chess.pgn, chess.polyglot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bookclean  # noqa: E402


def encode(board, m):
    """A move as Polyglot stores it (castling is the king taking its rook)."""
    to = m.to_square
    if board.is_castling(m):
        to = chess.square(7 if chess.square_file(m.to_square) > chess.square_file(m.from_square) else 0,
                          chess.square_rank(m.from_square))
    promo = (m.promotion - 1) if m.promotion else 0
    return (promo << 12) | (m.from_square << 6) | to


def book_keys(entries):
    return {e[0] for e in entries if e[2] > 0}


def write_book(path, entries):
    with open(path, "wb") as f:
        for e in sorted(entries, key=lambda e: (e[0], -e[2])):
            f.write(struct.pack(">QHHI", *e))


def prep(args):
    entries, _ = bookclean.read_book(args.book)
    have = book_keys(entries)
    played = defaultdict(Counter)  # fen -> {move: games}
    for path in args.seed:
        with open(path, errors="replace") as f:
            while (game := chess.pgn.read_game(f)) is not None:
                if game.headers.get("Variant", "Standard") not in ("Standard", "From Position") or \
                        game.headers.get("SetUp") == "1":
                    continue
                board = game.board()
                for n, m in enumerate(game.mainline_moves()):
                    if n >= args.max_ply:
                        break
                    if chess.polyglot.zobrist_hash(board) not in have:
                        played[board.fen()][m] += 1
                    board.push(m)
    fens = [f for f, c in played.items() if sum(c.values()) >= args.min_games]
    extra = []
    for fen in fens:
        board = chess.Board(fen)
        key = chess.polyglot.zobrist_hash(board)
        # every played move at the same weight, so that the clean scores them all
        extra += [[key, encode(board, m), 1, 0] for m in played[fen]]
    write_book(args.tmp_book, [e for e in entries if e[2] > 0] + extra)
    with open(args.fens, "w") as f:
        f.write("".join(fen + "\n" for fen in fens))
    print(f"{len(played)} positions within {args.max_ply} plies the book lacks; "
          f"{len(fens)} reached in at least {args.min_games} games -> {args.fens}, scratch book {args.tmp_book}")


def finish(args):
    entries, _ = bookclean.read_book(args.book)
    have = book_keys(entries)
    known = defaultdict(lambda: {"scores": {}, "best": None})
    for line in open(args.cache):
        bookclean.add_record(known, json.loads(line), args.depth)
    added = positions = 0
    for fen, d in known.items():
        if not d["best"]:
            continue
        board = chess.Board(fen)
        key = chess.polyglot.zobrist_hash(board)
        if key in have:
            continue
        # the best move's score from the same search as the others where there is one
        top = d["scores"].get(d["best"][0], d["best"][1])
        moves = {d["best"][0]: top}
        moves.update({u: s for u, s in d["scores"].items() if top - s < args.margin})
        new = []
        for u, s in moves.items():
            m = chess.Move.from_uci(u)
            if m in board.legal_moves:
                new.append([key, encode(board, m), max(1, 1000 - 40 * max(0, top - s)), 0])
        if new:
            entries += new
            have.add(key)
            added += len(new)
            positions += 1
    write_book(args.out, [e for e in entries if e[2] > 0])
    print(f"added {added} moves in {positions} positions; wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep", help="write the positions to search and a scratch book holding their played moves")
    p.add_argument("--book", default=os.path.join(ROOT, "books/esper.bin"))
    p.add_argument("--seed", nargs="+", required=True, metavar="PGN")
    p.add_argument("--max-ply", type=int, default=30)
    p.add_argument("--min-games", type=int, default=1)
    p.add_argument("--tmp-book", default=os.path.join(ROOT, "books/grow-tmp.bin"))
    p.add_argument("--fens", default=os.path.join(ROOT, "books/grow-fens.txt"))
    f = sub.add_parser("finish", help="add the searched positions' good moves to the book")
    f.add_argument("--book", default=os.path.join(ROOT, "books/esper.bin"))
    f.add_argument("--cache", default=os.path.join(ROOT, "books/bookclean-sf.jsonl"))
    f.add_argument("--depth", type=int, default=20, help="use searches at least this deep")
    f.add_argument("--margin", type=int, default=20, help="add moves less than this many centipawns below the best")
    f.add_argument("--out", default=os.path.join(ROOT, "books/esper-grown.bin"))
    args = ap.parse_args()
    {"prep": prep, "finish": finish}[args.cmd](args)


if __name__ == "__main__":
    main()
