"""arXiv search via the public arxiv.org/search/advanced page (fallback: the export API
used by paper_search.py returned HTTP 429 for every query on 2026-11-30).
All terms are ANDed over the abstract field, relevance order, top 50, 2012+ filter applied
locally. Writes search_raw/web_<n>.json and appends to search_raw/web_log.tsv.
Usage: python -I arxiv_web_search.py <queries.tsv>  (one query per line, terms separated by ' && ')
"""
import html, json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

OUT = Path(__file__).parent / "search_raw"
lines = [l.strip() for l in open(sys.argv[1]) if l.strip()]
for n, q in enumerate(lines, int(sys.argv[2]) if len(sys.argv) > 2 else 1):
    terms = [t.strip() for t in q.split("&&")]
    params = [("advanced", "")]
    for i, t in enumerate(terms):
        params += [(f"terms-{i}-operator", "AND"), (f"terms-{i}-term", t), (f"terms-{i}-field", "abstract")]
    params += [("classification-include_cross_list", "include"), ("date-filter_by", "all_dates"),
               ("abstracts", "hide"), ("size", "50"), ("order", "")]
    url = "https://arxiv.org/search/advanced?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "research-script/0.1"})
    try:
        s = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "ignore")
    except Exception as e:  # noqa
        print(n, "ERR", e); time.sleep(10); continue
    m = re.search(r"of ([0-9,]+) results", s)
    total = int(m.group(1).replace(",", "")) if m else 0
    items = []
    for blk in s.split('<li class="arxiv-result">')[1:]:
        aid = re.search(r"arxiv.org/abs/([0-9.]+)", blk)
        tit = re.search(r'<p class="title is-5 mathjax">(.*?)</p>', blk, re.S)
        yr = re.search(r"originally announced</span>\s*(\w+ \d{4})", blk)
        items.append(dict(id=aid.group(1) if aid else None,
                          title=html.unescape(re.sub(r"<.*?>", "", tit.group(1))).strip() if tit else None,
                          announced=yr.group(1) if yr else None))
    items = [it for it in items if it["announced"] and int(it["announced"][-4:]) >= 2012]
    json.dump(dict(query=q, url=url, total=total, items=items), open(OUT / f"web_{n}.json", "w"), indent=1)
    with open(OUT / "web_log.tsv", "a") as f:
        f.write(f"{n}\t{time.strftime('%Y-%m-%d %H:%M')}\t{total}\t{len(items)}\t{q}\n")
    print(n, total, len(items), q)
    for it in items[:8]:
        print("   ", it["id"], it["announced"], "|", (it["title"] or "")[:110])
    time.sleep(4)
