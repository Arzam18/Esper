"""Review the engine's recent games for bad opening-book moves and propose fixes.

    python3 tools/bookreview.py EsperCat Esperimental          # the last 7 days
    python3 tools/bookreview.py EsperCat --days 30 --losses    # only the games it lost
    python3 tools/bookreview.py --no-fetch                     # the games downloaded last time
    python3 tools/bookreview.py --no-fetch --apply 1,3         # make proposals 1 and 3
    python3 tools/bookreview.py --no-fetch --apply all

tools/bookclean.py checks the whole book; this starts from the other end, the
games. It downloads the recent Lichess games of the accounts the engine plays
under and, in each one, follows the engine's moves for as long as they are
book moves: moves stored for the position in the preparation the engine would
have loaded against that opponent (prep/NAME.bin, else esper-prep.bin) or in
books/esper.bin. The last of them is where the engine left the book.

Stockfish then says what the book left the engine with. A move is worth the
score of the position after it, or of the position after the opponent's reply
in the game if that is lower (a search from in front of a move can miss its
refutation; the opponent may have shown it). When the last book move is worth
more than -(--bad) centipawns the game's opening was fine and nothing more is
searched, so most games cost two searches.

Otherwise it goes back through the engine's book moves, up to --back of them,
for the one to blame: a move worth --margin centipawns or more below the best
move of its position. It stops going back at a position whose best move was
still better than -(--bad). For every move it blames, the position's other
book moves are scored the same way, and the proposal is one of

    drop    give the move weight 0; the book goes on playing the others that
            are within --keep centipawns of the best move
    replace give every book move of the position weight 0 and add Stockfish's
            move, when none of the others is within --keep

The same move met in several games is one proposal. Each comes with a line
for suites/losses.epd. Nothing is changed without --apply, which writes
books/esper.bin and every preparation file that plays the move (a preparation
position left with no move is taken out, so the book answers there). Rebuild
the engine afterwards: the book is embedded.

Searches are kept in --cache, so a second run, and --apply, search nothing
again. Needs python-chess and Stockfish (--stockfish).
"""
import argparse, glob, json, os, sys, time, urllib.request
from collections import defaultdict

import chess, chess.engine, chess.polyglot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bookclean, bookgrow

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
START_FEN = chess.STARTING_FEN


def fetch(name, since_ms, limit, cache):
    """Download `name`'s games since `since_ms` to cache/NAME.ndjson."""
    path = os.path.join(cache, name + ".ndjson")
    url = (f"https://lichess.org/api/games/user/{name}?since={since_ms}&max={limit}"
           "&moves=true&opening=false&clocks=false&evals=false")
    req = urllib.request.Request(url, headers={"Accept": "application/x-ndjson", "User-Agent": "chess-prep-script"})
    with urllib.request.urlopen(req, timeout=900) as r, open(path + ".tmp", "wb") as f:
        while chunk := r.read(1 << 16):
            f.write(chunk)
    os.replace(path + ".tmp", path)
    time.sleep(2)


def read_games(cache, names, since_ms, losses):
    """The standard games of `names` (all cached accounts if none) since `since_ms`."""
    paths = [os.path.join(cache, n + ".ndjson") for n in names] or sorted(glob.glob(os.path.join(cache, "*.ndjson")))
    games, seen = [], set()
    for path in paths:
        me = os.path.basename(path)[:-len(".ndjson")].lower()
        if not os.path.exists(path):
            sys.exit(f"no games for {me} in {cache}: run without --no-fetch")
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            g = json.loads(line)
            if g.get("variant") != "standard" or g["id"] in seen or g.get("createdAt", 0) < since_ms:
                continue
            if g.get("initialFen", START_FEN) != START_FEN or g.get("status") in ("aborted", "noStart"):
                continue
            ids = {c: g["players"][c].get("user", {}).get("id", "") for c in ("white", "black")}
            if me not in ids.values():
                continue
            white = ids["white"] == me
            opp = g["players"]["black" if white else "white"].get("user", {})
            win = g.get("winner")
            result = "draw" if win is None else "win" if (win == "white") == white else "loss"
            if losses and result != "loss":
                continue
            seen.add(g["id"])
            games.append({"id": g["id"], "white": white, "me": me, "opp": opp.get("name", "?"),
                          "result": result, "speed": g.get("speed", "?"),
                          "date": time.strftime("%Y-%m-%d", time.gmtime(g.get("createdAt", 0) / 1000)),
                          "moves": g.get("moves", "").split()})
    return games


class Books:
    """The main book and the preparation files, read once each."""

    def __init__(self, book, prep_file, prep_dir):
        self.book, self.prep_file, self.prep_dir = book, prep_file, prep_dir
        self.files = {}  # path -> (entries, by_key) or None

    def load(self, path):
        if path not in self.files:
            self.files[path] = bookclean.read_book(path) if os.path.isfile(path) else None
        return self.files[path]

    def order(self, opp):
        """[(label, path)] in the order the engine asks them when playing `opp`."""
        name = opp.lower()
        own = os.path.join(self.prep_dir, name + ".bin")
        ok = name and all(c.isascii() and (c.isalnum() or c in "-_") for c in name)
        prep = own if ok and self.load(own) else self.prep_file
        return [("prep " + os.path.basename(prep), prep), ("book", self.book)]

    def entries(self, path, board):
        """{move: weight} of the position in one file (weight 0 moves included)."""
        loaded = self.load(path)
        if not loaded:
            return {}
        entries, by_key = loaded
        out = {}
        for i in by_key.get(chess.polyglot.zobrist_hash(board), ()):
            m = bookclean.to_move(board, entries[i][1])
            if m and m in board.legal_moves:
                out[m] = max(out.get(m, 0), entries[i][2])
        return out

    def played_from(self, opp, board, move):
        """(label, path, weight) of the first file the engine would have taken
        `move` from, or None if it is not a book move."""
        for label, path in self.order(opp):
            moves = self.entries(path, board)
            if move in moves:
                return label, path, moves[move]
        return None

    def candidates(self, opp, board, min_weight):
        """{move: weight} the engine may play here: from the first file that has
        the position with a move of weight above 0."""
        for _, path in self.order(opp):
            moves = {m: w for m, w in self.entries(path, board).items() if w > 0}
            if moves:
                top = max(moves.values())
                return {m: w for m, w in moves.items() if 100 * w >= min_weight * top}
        return {}


def book_moves(game, books):
    """The engine's book moves of a game, in order, up to its first move from
    outside the book: [{board, move, reply, label, path, weight, ply}]."""
    board, out = chess.Board(), []
    try:
        moves = [board.push_san(s) for s in game["moves"]]
    except ValueError:
        return []
    board = chess.Board()
    for i, m in enumerate(moves):
        if board.turn == (chess.WHITE if game["white"] else chess.BLACK):
            src = books.played_from(game["opp"], board, m)
            if not src:
                break
            out.append({"board": board.copy(), "move": m, "reply": moves[i + 1] if i + 1 < len(moves) else None,
                        "label": src[0], "path": src[1], "weight": src[2], "ply": i})
        board.push(m)
    return out


class Searcher:
    """Stockfish scores by position, kept in a cache file."""

    def __init__(self, args):
        self.args, self.eng, self.done, self.count = args, None, {}, 0
        if os.path.exists(args.cache):
            for line in open(args.cache):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r["depth"] >= args.depth:
                    self.done[r["epd"]] = r
        self.out = open(args.cache, "a")

    def score(self, board):
        """(centipawns for the side to move, best move in UCI or None)."""
        if board.is_game_over():
            r = board.result()
            return (0 if r == "1/2-1/2" else -10000), None
        key = bookclean.epd(board.fen())
        if key not in self.done:
            if self.eng is None:
                self.eng = chess.engine.SimpleEngine.popen_uci(self.args.stockfish)
                self.eng.configure({"Threads": self.args.threads, "Hash": self.args.hash})
            info = self.eng.analyse(board, chess.engine.Limit(depth=self.args.depth))
            r = {"epd": key, "depth": self.args.depth, "cp": bookclean.cp(info), "best": info["pv"][0].uci()}
            self.done[key] = r
            self.out.write(json.dumps(r) + "\n")
            self.out.flush()
            self.count += 1
        return self.done[key]["cp"], self.done[key]["best"]

    def worth(self, board, move, reply=None):
        """What `move` is worth to the side playing it."""
        after = board.copy()
        after.push(move)
        w = -self.score(after)[0]
        if reply is not None and not after.is_game_over():
            after.push(reply)
            w = min(w, self.score(after)[0])
        return w

    def close(self):
        if self.eng:
            self.eng.quit()
        self.out.close()


def pawns(cp):
    return f"{cp / 100:+.2f}"


def line_to(board):
    """The moves that led to `board`, in SAN with move numbers."""
    return chess.Board().variation_san(board.move_stack) if board.move_stack else "(start)"


def review(games, books, sf, args, say):
    """{(epd, move uci): proposal}, and counts of what the games showed."""
    found, tally = {}, defaultdict(int)
    for n, g in enumerate(games, 1):
        bm = book_moves(g, books)
        tally["games"] += 1
        if not bm:
            tally["no book move"] += 1
            continue
        last = bm[-1]
        exit_worth = sf.worth(last["board"], last["move"], last["reply"])
        if n % 25 == 0:
            say(f"  {n} of {len(games)} games, {sf.count} searches, {len(found)} proposals")
        if exit_worth > -args.bad:
            tally["fine"] += 1
            continue
        tally["bad out of the book"] += 1
        blamed = False
        for step in reversed(bm[-args.back:]):
            board, move = step["board"], step["move"]
            worth = sf.worth(board, move, step["reply"])
            best_cp, best_uci = sf.score(board)
            best = max(best_cp, worth)
            if best - worth >= args.margin:
                blamed = True
                key = (bookclean.epd(board.fen()), move.uci())
                p = found.get(key)
                if p is None:
                    p = found[key] = {"board": board, "move": move, "worth": worth, "best_cp": best,
                                      "best": chess.Move.from_uci(best_uci), "label": step["label"],
                                      "weight": step["weight"], "ply": step["ply"], "games": [], "opp": g["opp"]}
                else:
                    p["worth"] = min(p["worth"], worth)
                p["games"].append(g)
            if best_cp > -args.bad:
                break
        if not blamed:
            tally["bad, no one move to blame"] += 1
    for p in found.values():
        board = p["board"]
        others = {}
        for m in books.candidates(p["opp"], board, args.min_weight):
            if m != p["move"]:
                others[m] = sf.worth(board, m)
        for m in books.candidates("", board, args.min_weight):
            if m != p["move"] and m not in others:
                others[m] = sf.worth(board, m)
        p["best_cp"] = max([p["best_cp"]] + list(others.values()))
        p["others"] = others
        p["keep"] = {m: w for m, w in others.items() if p["best_cp"] - w <= args.keep}
        p["weak"] = {m: w for m, w in others.items() if p["best_cp"] - w >= args.margin}
        p["fixed"] = p["weight"] == 0
    return found, tally


def describe(i, p):
    board, san = p["board"], p["board"].san
    num = f"{board.fullmove_number}{'.' if board.turn else '...'}"
    out = [f"[{i}] {num}{san(p['move'])} after {line_to(board)}"]
    out.append(f"    played from the {p['label']} (weight {p['weight']}); worth {pawns(p['worth'])}, "
               f"best is {san(p['best'])} {pawns(p['best_cp'])}")
    res = defaultdict(int)
    for g in p["games"]:
        res[g["result"]] += 1
    out.append("    games: " + ", ".join(f"{res[k]} {k}" for k in ("loss", "draw", "win") if res[k]) + "  " +
               " ".join(f"https://lichess.org/{g['id']}" for g in p["games"][:4]))
    others = ", ".join(f"{san(m)} {pawns(w)}" for m, w in sorted(p["others"].items(), key=lambda x: -x[1]))
    if p["keep"]:
        out.append(f"    proposal: drop {san(p['move'])}" +
                   "".join(f" and {san(m)}" for m in p["weak"]) +
                   f"; the book keeps {', '.join(san(m) for m in p['others'] if m not in p['weak'])}  ({others})")
    else:
        out.append(f"    proposal: replace with {san(p['best'])}" + (f"  (other book moves: {others})" if others else ""))
    g = p["games"][0]
    out.append(f"    # {g['id']} ({g['speed']}, {g['date']}, as {'White' if g['white'] else 'Black'} vs {g['opp']}): "
               f"the book's {num}{san(p['move'])} is worth {pawns(p['worth'])}; Stockfish at depth "
               f"{ARGS.depth}: {san(p['best'])} {pawns(p['best_cp'])}.")
    out.append(f"    {bookclean.epd(board.fen())} bm {san(p['best'])}; am {san(p['move'])}; id \"{g['id']}.{p['ply']}\";")
    return "\n".join(out)


def apply(chosen, books, args, say):
    """Write the chosen proposals to the book and the preparation files."""
    paths = [args.book, args.prep_file] + sorted(glob.glob(os.path.join(args.prep_dir, "*.bin")))
    for path in paths:
        loaded = books.load(path)
        if not loaded:
            continue
        entries, by_key = loaded
        is_book, changed, gone = path == args.book, 0, set()
        for p in chosen:
            board = p["board"]
            key = chess.polyglot.zobrist_hash(board)
            drop = {p["move"]} | set(p["weak"]) | (set() if p["keep"] else
                                                   {bookclean.to_move(board, entries[i][1]) for i in by_key.get(key, ())})
            add = None if p["keep"] else p["best"]
            drop.discard(add)
            idx = list(by_key.get(key, ()))
            for i in idx:
                if bookclean.to_move(board, entries[i][1]) in drop and entries[i][2] > 0:
                    entries[i][2] = 0
                    changed += 1
            if is_book and add is not None:
                raw = bookgrow.encode(board, add)
                have = [i for i in idx if entries[i][1] == raw]
                if have:
                    changed += entries[have[0]][2] == 0
                    entries[have[0]][2] = entries[have[0]][2] or 10000
                else:
                    entries.append([key, raw, 10000, 0])
                    by_key[key].append(len(entries) - 1)
                    changed += 1
            # A position with nothing left to play must go: a lone weight-0 move would still be played.
            if by_key.get(key) and all(entries[i][2] == 0 for i in by_key[key]) and changed:
                gone.add(key)
        if changed:
            bookgrow.write_book(path, [tuple(e) for e in entries if e[0] not in gone])
            del books.files[path]
            say(f"  {os.path.relpath(path, ROOT)}: {changed} entries changed" +
                (f", {len(gone)} positions taken out" if gone else ""))


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="the engine's own Lichess accounts")
    ap.add_argument("--days", type=float, default=7, help="how far back to look")
    ap.add_argument("--max", type=int, default=2000, help="games to download per account")
    ap.add_argument("--losses", action="store_true", help="only the games the engine lost")
    ap.add_argument("--no-fetch", action="store_true", help="use the games already in --games")
    ap.add_argument("--games", default=os.path.join(ROOT, "training", "lichess", "review"))
    ap.add_argument("--book", default=os.path.join(ROOT, "books", "esper.bin"))
    ap.add_argument("--prep-file", default=os.path.join(ROOT, "esper-prep.bin"))
    ap.add_argument("--prep-dir", default=os.path.join(ROOT, "prep"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "training", "lichess", "review", "searches.jsonl"))
    ap.add_argument("--stockfish", default="stockfish")
    ap.add_argument("--depth", type=int, default=24)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--hash", type=int, default=2048, help="MB")
    ap.add_argument("--bad", type=int, default=40, help="a book exit worth this many centipawns below 0 is looked into")
    ap.add_argument("--margin", type=int, default=40, help="a move this far below its position's best is blamed")
    ap.add_argument("--keep", type=int, default=20, help="other book moves this close to the best stay")
    ap.add_argument("--back", type=int, default=8, help="the engine's last book moves to go back through")
    ap.add_argument("--min-weight", type=int, default=10, help="the engine's BookMinWeight")
    ap.add_argument("--apply", default="", help="proposal numbers to make, as 1,3,4, or all")
    ARGS = args = ap.parse_args()

    def say(s):
        print(s, flush=True)

    since = int((time.time() - args.days * 86400) * 1000)
    os.makedirs(args.games, exist_ok=True)
    if not args.no_fetch:
        if not args.names:
            sys.exit("name the accounts to download, or use --no-fetch")
        for name in args.names:
            say(f"downloading {name}")
            fetch(name, since, args.max, args.games)
    games = read_games(args.games, args.names, since, args.losses)
    say(f"{len(games)} games from the last {args.days:g} days")
    books, sf = Books(args.book, args.prep_file, args.prep_dir), Searcher(args)
    try:
        found, tally = review(games, books, sf, args, say)
    finally:
        sf.close()
    say("  ".join(f"{k}: {v}" for k, v in tally.items()) + f"  ({sf.count} new searches)")
    todo = sorted((p for p in found.values() if not p["fixed"]),
                  key=lambda p: (-sum(g["result"] == "loss" for g in p["games"]), -len(p["games"]), p["worth"]))
    fixed = [p for p in found.values() if p["fixed"]]
    if fixed:
        say(f"\nalready weight 0 in the book ({len(fixed)}): " +
            "; ".join(f"{p['board'].san(p['move'])} in {p['games'][0]['id']}" for p in fixed))
    say(f"\n{len(todo)} proposals" + (":" if todo else ""))
    for i, p in enumerate(todo, 1):
        say("\n" + describe(i, p))
    if args.apply:
        want = range(1, len(todo) + 1) if args.apply == "all" else [int(x) for x in args.apply.split(",")]
        bad = [i for i in want if not 1 <= i <= len(todo)]
        if bad:
            sys.exit(f"no proposal {bad[0]}")
        say("\napplying " + ", ".join(str(i) for i in want))
        apply([todo[i - 1] for i in want], books, args, say)
        say("rebuild the engine: the book is embedded")


if __name__ == "__main__":
    main()
