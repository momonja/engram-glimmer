#!/usr/bin/env python3
"""Fetch plain-text Wikipedia articles (CC BY-SA) as a small development corpus.

Also writes two held-out sets of a different kind of text than the training data:
eval_books_ja.txt (Japanese Wikibooks textbooks, CC BY-SA) and, with --docs-dir, eval_docs_en.txt
(the Markdown files of a directory, e.g. llama.cpp/docs).
"""

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

TITLES = {
    "ja": ["東京都", "富士山", "夏目漱石", "織田信長", "明治維新", "新幹線", "寿司", "源氏物語", "北海道", "京都市",
           "量子力学", "人工知能", "太陽系", "日本国憲法", "江戸時代", "俳句", "相撲", "トヨタ自動車", "任天堂", "黒澤明",
           "DNA", "相対性理論", "インターネット", "地震", "琵琶湖", "奈良時代", "坂本龍馬", "手塚治虫", "将棋", "味噌"],
    "en": ["Tokyo", "Mount Fuji", "Albert Einstein", "World War II", "Photosynthesis", "Transformer (deep learning architecture)",
           "Roman Empire", "William Shakespeare", "Quantum mechanics", "DNA", "Pacific Ocean", "Linux", "Jazz", "Apollo 11",
           "Black hole", "French Revolution", "Python (programming language)", "Great Wall of China", "Charles Darwin", "Chess",
           "Internet", "Plate tectonics", "Leonardo da Vinci", "Industrial Revolution", "Amazon River", "Marie Curie",
           "Solar System", "Printing press", "Olympic Games", "Coffee"],
}


# held-out articles: never used for training
EVAL_TITLES = {
    "ja": ["大阪市", "徳川家康", "宮沢賢治", "鎌倉時代", "ノーベル賞", "コンピュータ", "桜", "阪神・淡路大震災", "歌舞伎", "火山"],
    "en": ["Kyoto", "Isaac Newton", "Renaissance", "Evolution", "Moon", "Ludwig van Beethoven", "Volcano", "Byzantine Empire",
           "Machine learning", "Nile"],
}


# Japanese Wikibooks: long pages under these title prefixes (school textbooks, law, cooking)
BOOK_PREFIXES = ["中学校社会", "高等学校日本史", "高等学校世界史", "高等学校理科", "民法", "料理本"]
BOOK_PAGES_PER_PREFIX = 4


def api(site: str, **params) -> dict:
    query = urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(f"https://{site}/w/api.php?{query}", headers={"User-Agent": "corpus-fetch/0.1"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as err:
            if err.code != 429:
                raise
            time.sleep(float(err.headers.get("Retry-After") or 5 * (attempt + 1)))
    raise IOError(f"rate limited: {site}")


def fetch(lang: str, title: str, project: str = "wikipedia") -> str:
    pages = api(f"{lang}.{project}.org", action="query", prop="extracts", explaintext=1, redirects=1, titles=title)
    return next(iter(pages["query"]["pages"].values())).get("extract", "")


def fetch_books(out_path: str) -> None:
    texts = []
    for prefix in BOOK_PREFIXES:
        listed = api("ja.wikibooks.org", action="query", list="allpages", apprefix=prefix, apminsize=30000,
                     apnamespace=0, apfilterredir="nonredirects", aplimit=BOOK_PAGES_PER_PREFIX)
        for page in listed["query"]["allpages"]:
            text = fetch("ja", page["title"], "wikibooks")
            print(f"  wikibooks {page['title']}: {len(text)} chars")
            texts.append(text)
            time.sleep(1.5)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(texts))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir")
    ap.add_argument("--docs-dir", help="directory whose *.md files become eval_docs_en.txt")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    books = os.path.join(args.out_dir, "eval_books_ja.txt")
    if not os.path.exists(books):
        fetch_books(books)
    docs = os.path.join(args.out_dir, "eval_docs_en.txt")
    if args.docs_dir and not os.path.exists(docs):
        names = sorted(n for n in os.listdir(args.docs_dir) if n.endswith(".md"))
        with open(docs, "w", encoding="utf-8") as f:
            f.write("\n\n".join(open(os.path.join(args.docs_dir, n), encoding="utf-8").read() for n in names))
    jobs = [(f"wiki_{lang}.txt", lang, titles) for lang, titles in TITLES.items()]
    jobs += [(f"eval_wiki_{lang}.txt", lang, titles) for lang, titles in EVAL_TITLES.items()]
    for name, lang, titles in jobs:
        path = os.path.join(args.out_dir, name)
        if os.path.exists(path):
            print("have", path)
            continue
        texts = []
        for title in titles:
            texts.append(fetch(lang, title))
            time.sleep(1.5)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(t for t in texts if t))
        print(path, sum(map(len, texts)), "chars from", sum(1 for t in texts if t), "articles")


if __name__ == "__main__":
    main()
