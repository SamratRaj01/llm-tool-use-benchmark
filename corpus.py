"""Swappable document sets and the keyword search behind the `search_docs` tool.

A document set is just a folder:
    corpora/<name>/docs/*.txt or *.md    one file per document; the file name is its title
    corpora/<name>/questions.json        the lookup questions for those documents

To swap documents, make another folder and pass its name:  python experiment.py --corpus <name>
Check a set before using it:                               python corpus.py <name>
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

CORPORA = Path(__file__).parent / "corpora"
PASSAGE_WORDS = 150
TOP_K = 3
_STOP = set("a an and are as at be by did do does for from had has have how in is it its of on or that the "
            "this to was were what when where which who whom whose why will with".split())


def tokenize(text: str) -> list[str]:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())
    return [w for w in re.findall(r"[^\W_]+", text) if w not in _STOP]


def split_passages(text: str, max_words: int = PASSAGE_WORDS) -> list[str]:
    """Pack whole sentences into passages of at most max_words (a longer sentence stays whole)."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    passages, current, size = [], [], 0
    for s in sentences:
        n = len(s.split())
        if current and size + n > max_words:
            passages.append(" ".join(current))
            current, size = [], 0
        current.append(s.strip())
        size += n
    if current:
        passages.append(" ".join(current))
    return passages


class Corpus:
    """BM25 keyword search: rare query words count more, long passages are penalized."""

    def __init__(self, name: str, root: Path = CORPORA, k1: float = 1.5, b: float = 0.75):
        self.name, self.path, self.k1, self.b = name, root / name, k1, b
        files = sorted(p for p in (self.path / "docs").glob("*") if p.suffix in (".txt", ".md"))
        if not files:
            raise FileNotFoundError(f"no .txt or .md documents in {self.path / 'docs'}")
        self.passages = [{"title": f.stem, "text": t}
                         for f in files for t in split_passages(f.read_text(encoding="utf-8"))]
        self._tf = [Counter(tokenize(p["title"] + " " + p["text"])) for p in self.passages]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 1
        self._df = Counter(w for tf in self._tf for w in tf)

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        words, n = set(tokenize(str(query))), len(self.passages)
        scored = []
        for i, tf in enumerate(self._tf):
            score = 0.0
            for w in words & tf.keys():
                idf = math.log(1 + (n - self._df[w] + 0.5) / (self._df[w] + 0.5))
                norm = self.k1 * (1 - self.b + self.b * self._len[i] / self._avg)
                score += idf * tf[w] * (self.k1 + 1) / (tf[w] + norm)
            if score > 0:
                scored.append((-score, i))
        return [self.passages[i] for _, i in sorted(scored)[:k]]

    def search_docs(self, query: str) -> str:
        """The tool function the model calls."""
        return json.dumps({"results": self.search(query)}, ensure_ascii=False)

    def questions(self) -> list[dict]:
        return json.loads((self.path / "questions.json").read_text(encoding="utf-8"))


def check(corpus: Corpus) -> bool:
    """Is every question answerable from one passage, and does searching its own text find that passage?"""
    ok = True
    for q in corpus.questions():
        exists = any(q["evidence"] in p["text"] for p in corpus.passages)
        found = any(q["evidence"] in p["text"] for p in corpus.search(q["prompt"]))
        ok &= exists and found
        print(f"{'ok  ' if exists and found else 'FAIL'} {q['id']:<4} evidence={'yes' if exists else 'MISSING'} "
              f"top{TOP_K}={'yes' if found else 'NO'}  {q['prompt']}")
    return ok


if __name__ == "__main__":
    c = Corpus(sys.argv[1] if len(sys.argv) > 1 else "wiki")
    print(f"{c.name}: {len({p['title'] for p in c.passages})} documents, {len(c.passages)} passages")
    sys.exit(0 if check(c) else 1)
