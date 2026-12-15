#!/usr/bin/env python3
"""Take the bad moves out of the opening book with Stockfish.

    python3 tools/bookclean.py                         # reach 1/1000, depth 20
    python3 tools/bookclean.py --reach 0.0001          # go deeper into the book
    python3 tools/bookclean.py --count                 # only count the positions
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

In every position reached with the engine to move, Stockfish searches the whole position to --depth
for the best move, and every book move to the same depth. A book move is
given weight 0, which the engine never plays, if it scores --margin
centipawns or more below the best move (--early-margin in the first
--early-plies plies), or if it scores --floor or less and some move is at least
--floor-gap better. Every book move is judged, not only the ones above
--min-weight today, because taking out the heaviest move can lift a light one
over the line. A position whose moves all go keeps no book moves, and the
engine searches it. Nothing else in the book changes.

Scores are kept in --cache (one JSON line a position, later lines adding to
earlier ones), so the pass can be stopped and started again, and a later pass
with a smaller --reach only searches the new positions. The result is written
to --out; check it, then copy it over books/esper.bin and rebuild. Needs
python-chess.
"""

import argparse, json, os, struct, sys, time
from collections import defaultdict

import chess, chess.engine, chess.polyglot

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


def ply(board):
    return 2 * (board.fullmove_number - 1) + (board.turn == chess.BLACK)


def cp(info):
    return info["score"].relative.score(mate_score=10000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--book", default=os.path.join(ROOT, "books/esper.bin"))
    ap.add_argument("--out", default=os.path.join(ROOT, "books/esper-clean.bin"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "books/bookclean-sf.jsonl"))
    ap.add_argument("--stockfish", default="stockfish")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--hash", type=int, default=1024, help="MB")
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--reach", type=float, default=0.001)
    ap.add_argument("--margin", type=int, default=50, help="centipawns below the best that removes a move")
    ap.add_argument("--early-margin", type=int, default=25, help="--margin in the first --early-plies plies")
    ap.add_argument("--early-plies", type=int, default=20)
    ap.add_argument("--floor", type=int, default=-60, help="a move scoring this or less goes if ...")
    ap.add_argument("--floor-gap", type=int, default=15, help="... some move is at least this much better")
    ap.add_argument("--min-weight", type=int, default=10, help="the engine's BookMinWeight")
    ap.add_argument("--limit", type=int, default=0, help="search at most this many new positions (for a test)")
    ap.add_argument("--count", action="store_true", help="count the positions to search, then stop")
    args = ap.parse_args()

    entries, by_key = read_book(args.book)
    todo = walk(entries, by_key, args.reach, args.min_weight)

    # fen -> {"scores": {uci: centipawns for the side to move}, "best": [uci, cp]};
    # a cached line counts only at this depth or more, and later lines add to earlier ones.
    done = defaultdict(lambda: {"scores": {}, "best": None})
    if os.path.exists(args.cache):
        for line in open(args.cache):
            r = json.loads(line)
            if r["depth"] >= args.depth:
                d = done[r["fen"]]
                d["scores"].update(r.get("scores", {}))
                if r.get("best"):
                    d["best"] = r["best"]

    def missing(fen):
        board = chess.Board(fen)
        d = done.get(fen) or {"scores": {}, "best": None}
        moves = [m for _, m, _ in book_moves(board, entries, by_key[chess.polyglot.zobrist_hash(board)])]
        return board, d["best"] is None, [m for m in moves if m.uci() not in d["scores"]]

    new = []
    for p, fen in todo:
        board, need_best, need = missing(fen)
        if need_best or need:
            new.append((p, fen))
    print(f"{len(entries)} book entries; {len(todo)} positions reached at least {args.reach:g} of the time; "
          f"{len(new)} need searching", flush=True)
    if args.count:
        return
    if args.limit:
        new = new[:args.limit]
    if new:
        eng = chess.engine.SimpleEngine.popen_uci(args.stockfish)
        eng.configure({"Threads": args.threads, "Hash": args.hash})
        name = eng.id.get("name", "stockfish").lower()
        start = time.time()
        with open(args.cache, "a") as cache:
            for n, (p, fen) in enumerate(new, 1):
                board, need_best, need = missing(fen)
                rec = {"fen": fen, "depth": args.depth, "engine": name, "scores": {}}
                if need_best:
                    info = eng.analyse(board, chess.engine.Limit(depth=args.depth))
                    rec["best"] = [info["pv"][0].uci(), cp(info)]
                    if info["pv"][0] in need:
                        rec["scores"][info["pv"][0].uci()] = cp(info)
                        need = [m for m in need if m != info["pv"][0]]
                if need:
                    infos = eng.analyse(board, chess.engine.Limit(depth=args.depth), multipv=len(need), root_moves=need)
                    rec["scores"].update({i["pv"][0].uci(): cp(i) for i in infos if i.get("pv")})
                d = done[fen]
                d["scores"].update(rec["scores"])
                if "best" in rec:
                    d["best"] = rec["best"]
                cache.write(json.dumps(rec) + "\n")
                cache.flush()
                if n % 25 == 0 or n == len(new):
                    rate = (time.time() - start) / n
                    print(f"{n}/{len(new)} searched, {rate:.1f}s each, about {rate * (len(new) - n) / 60:.0f} min left", flush=True)
        eng.quit()

    removed = emptied = 0
    for p, fen in todo:
        d = done.get(fen)
        if not d or d["best"] is None:
            continue
        board = chess.Board(fen)
        moves = book_moves(board, entries, by_key[chess.polyglot.zobrist_hash(board)])
        scores = d["scores"]
        top = max([d["best"][1]] + [scores[m.uci()] for _, m, _ in moves if m.uci() in scores])
        margin = args.early_margin if ply(board) < args.early_plies else args.margin
        left = len(moves)
        for i, m, w in moves:
            s = scores.get(m.uci())
            if s is None:
                continue
            if top - s >= margin or (s <= args.floor and top - s >= args.floor_gap):
                was = "" if any(i == j for j, _, _ in playable(moves, args.min_weight)) else ", not playable before"
                print(f"remove {board.san(m):7} ({s:+} cp, best {top:+}, p {p:.4f}{was}) in {fen}")
                entries[i][2] = 0
                removed += 1
                left -= 1
        if left == 0:
            emptied += 1
    with open(args.out, "wb") as f:
        for e in entries:
            f.write(struct.pack(">QHHI", *e))
    print(f"{removed} moves removed, {emptied} positions left with no book move; wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
