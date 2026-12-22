#!/usr/bin/env python3
"""Fetch plain-text Wikipedia articles (CC BY-SA) as a small development corpus."""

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


def fetch(lang: str, title: str) -> str:
    query = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "format": "json",
                                    "redirects": 1, "titles": title})
    req = urllib.request.Request(f"https://{lang}.wikipedia.org/w/api.php?{query}", headers={"User-Agent": "engram-glimmer-dev"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                pages = json.load(resp)["query"]["pages"]
            return next(iter(pages.values())).get("extract", "")
        except urllib.error.HTTPError as err:
            if err.code != 429:
                raise
            time.sleep(float(err.headers.get("Retry-After") or 5 * (attempt + 1)))
    raise IOError(f"rate limited: {lang} {title}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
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
