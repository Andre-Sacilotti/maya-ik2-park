"""tools/ik2_draft_vocab.py - the drafter's vocabulary: the N tokens most frequent in a corpus of code and prose, for
maya-ik2's IK2_DRAFT_VOCAB=FILE (the drafter's head and Markov term over those rows only, not the 201,024 - the
drafts only: the target's verification is the same, the output too).

    python tools/ik2_draft_vocab.py OUT.txt --n 32768 DIR_OR_FILE [...] [--max-mb 60] [--jobs 14]

Walks the paths for source and text files (no node_modules / .git / virtualenvs, nothing minified or over 1 MiB),
tokenizes them with the model's tokenizer, and writes the N most frequent ids (a multiple of 64) - every special token
(ids from 199,998 up) always among them - one comma-separated line, most frequent first.
"""
import argparse
import collections
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strata_tokenizer as ST  # noqa: E402

EXT = {".py", ".c", ".h", ".cc", ".cpp", ".hpp", ".cu", ".cuh", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".svelte", ".go",
       ".rs", ".java", ".kt", ".rb", ".php", ".cs", ".swift", ".sh", ".lua", ".sql", ".html", ".css", ".scss", ".json",
       ".yaml", ".yml", ".toml", ".md", ".txt", ".rst", ".cmake", ".jinja", ".vue"}
SKIP_DIRS = {"node_modules", ".git", ".venv", "venv", "__pycache__", "dist", "build", ".next", "site-packages", "vendor"}
TOK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "Inkling-2-Mini", "maya-ik2",
                       "tokenizer")
_tok = None


def files_of(paths, max_bytes):
    out, total = [], 0
    for p in paths:
        walk = [(os.path.dirname(p), [], [os.path.basename(p)])] if os.path.isfile(p) else os.walk(p)
        for root, dirs, names in walk:
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            for n in sorted(names):
                f = os.path.join(root, n)
                if os.path.splitext(n)[1].lower() not in EXT or n.endswith((".min.js", ".min.css", "-lock.json")):
                    continue
                try:
                    sz = os.path.getsize(f)
                except OSError:
                    continue
                if sz == 0 or sz > 1 << 20:
                    continue
                out.append(f)
                total += sz
                if total >= max_bytes:
                    return out, total
    return out, total


def count(files):
    global _tok
    if _tok is None:
        _tok = ST.Tokenizer.from_dir(TOK_DIR)
    c = collections.Counter()
    for f in files:
        try:
            t = open(f, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        lines = t.count("\n") + 1
        if len(t) / lines > 300:   # (minified, or data)
            continue
        c.update(_tok.encode(t))
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--n", type=int, default=32768)
    ap.add_argument("--max-mb", type=float, default=60, help="bytes read from each path at most")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--n-vocab", type=int, default=200058)
    a = ap.parse_args()
    files = []
    for p in a.paths:
        fs, total = files_of([p], int(a.max_mb * 2**20))
        print(f"{p}: {len(fs)} files, {total / 2**20:.1f} MiB", flush=True)
        files += fs
    chunks = [files[i::a.jobs * 4] for i in range(a.jobs * 4)]
    total = collections.Counter()
    with ProcessPoolExecutor(a.jobs) as ex:
        for c in ex.map(count, chunks):
            total.update(c)
    n_tok = sum(total.values())
    special = list(range(199998, a.n_vocab))
    n = a.n // 64 * 64
    ids = special + [t for t, _ in total.most_common() if t not in set(special)][:n - len(special)]
    covered = sum(total[t] for t in ids)
    print(f"{n_tok} tokens, {len(total)} distinct; the {len(ids)} kept cover {covered / n_tok * 100:.2f}% of them")
    if len(ids) < n:
        print(f"only {len(ids)} ids seen - the rest by id order")
        seen = set(ids)
        ids += [t for t in range(a.n_vocab) if t not in seen][:n - len(ids)]
    with open(a.out, "w") as f:
        f.write(",".join(map(str, ids)) + "\n")
    print(f"{a.out}: {len(ids)} ids")


if __name__ == "__main__":
    main()
