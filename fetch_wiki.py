"""Download Wikipedia articles as plain text into a document set (run once, not during experiments).

    python fetch_wiki.py wiki                       # download the titles in corpora/wiki/titles.txt
    python fetch_wiki.py space "Apollo 11" Sputnik  # start a new set

Saves the revision ids in sources.json, so the report can cite the exact versions.
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from corpus import CORPORA

API = "https://en.wikipedia.org/w/api.php?"
END_SECTIONS = r"\n==+ (?:See also|References|Notes|Further reading|External links|Bibliography|Citations|Sources) ==+"


def fetch(title: str) -> tuple[str, str, int]:
    query = urllib.parse.urlencode({
        "action": "query", "prop": "extracts|revisions", "explaintext": 1, "rvprop": "ids",
        "redirects": 1, "titles": title, "format": "json", "formatversion": 2})
    req = urllib.request.Request(API + query, headers={"User-Agent": "wiki-corpus-fetch/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                page = json.load(r)["query"]["pages"][0]
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 4:
                raise
            retry = e.headers.get("Retry-After", "")
            wait = max(int(retry) if retry.isdigit() else 0, 20 * (attempt + 1))
            print(f"rate limited, waiting {wait}s", flush=True)
            time.sleep(wait)
    if page.get("missing") or not page.get("extract"):
        raise ValueError(f"no article text for {title!r}")
    text = re.split(END_SECTIONS, page["extract"])[0]
    text = re.sub(r"\n==+ .*? ==+", "\n", text)  # drop headings
    return page["title"], text.strip() + "\n", page["revisions"][0]["revid"]


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    folder = CORPORA / sys.argv[1]
    titles_file = folder / "titles.txt"
    titles = sys.argv[2:] or [t for t in titles_file.read_text().splitlines() if t.strip()]
    (folder / "docs").mkdir(parents=True, exist_ok=True)
    titles_file.write_text("\n".join(titles) + "\n")
    sources_file = folder / "sources.json"
    sources = json.loads(sources_file.read_text()) if sources_file.exists() else {}
    done = {s["requested"] for s in sources.values()}
    for t in titles:
        if t in done:  # resume; delete sources.json to download fresh copies
            continue
        title, text, rev = fetch(t)
        (folder / "docs" / (title.replace("/", "-") + ".txt")).write_text(text, encoding="utf-8")
        sources[title] = {"requested": t, "revision": rev, "url": f"https://en.wikipedia.org/w/index.php?oldid={rev}"}
        print(f"{title}: {len(text.split())} words")
        sources_file.write_text(json.dumps(sources, indent=2, ensure_ascii=False))
        time.sleep(4)


if __name__ == "__main__":
    main()
