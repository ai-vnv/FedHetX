"""
Verify every references.bib entry against live external APIs (CrossRef + arXiv).

For each entry we take the declared title and ask CrossRef for the closest
bibliographic match. We report:
  - the best-match title found upstream and a similarity score
  - the authoritative DOI / year
  - whether the declared year matches the upstream year
Entries that do not match anything upstream are FLAGGED as unverified: they may
be fabricated, mis-titled, or simply not indexed (books/arXiv-only preprints).

This is a *detection* tool, not a fixer. Anything flagged must be opened by hand.
"""
from __future__ import annotations
import re, sys, time, json
import requests
from difflib import SequenceMatcher

BIB = "../references.bib"
CROSSREF = "https://api.crossref.org/works"
ARXIV = "http://export.arxiv.org/api/query"
UA = {"User-Agent": "FedHetX-refcheck/1.0 (mailto:anonymous@example.org)"}


def parse_bib(path):
    txt = open(path, encoding="utf-8").read()
    entries = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,]+),(.*?)\n\}", txt, re.S):
        kind, key, body = m.group(1), m.group(2).strip(), m.group(3)
        def field(name):
            f = re.search(name + r"\s*=\s*[{\"](.+?)[}\"],?\s*\n", body, re.S)
            if not f:
                f = re.search(name + r"\s*=\s*\{(.+?)\}", body, re.S)
            return re.sub(r"\s+", " ", f.group(1)).strip() if f else None
        entries.append(dict(kind=kind, key=key,
                            title=field("title"), author=field("author"),
                            year=field("year"), doi=field("doi"),
                            journal=field("journal") or field("booktitle")))
    return entries


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", (s or "").lower())


def sim(a, b):
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def crossref_lookup(title):
    try:
        r = requests.get(CROSSREF, params={"query.bibliographic": title, "rows": 3},
                         headers=UA, timeout=25)
        if r.status_code != 200:
            return None
        items = r.json()["message"]["items"]
        best, bs = None, 0.0
        for it in items:
            t = (it.get("title") or [""])[0]
            s = sim(title, t)
            if s > bs:
                best, bs = it, s
        if not best:
            return None
        yr = None
        for k in ("published-print", "published-online", "issued"):
            if best.get(k, {}).get("date-parts", [[None]])[0][0]:
                yr = best[k]["date-parts"][0][0]; break
        return dict(title=(best.get("title") or [""])[0], doi=best.get("DOI"),
                    year=yr, score=bs)
    except Exception as e:
        return dict(error=str(e)[:60])


def arxiv_lookup(title):
    try:
        r = requests.get(ARXIV, params={"search_query": f'ti:"{title}"', "max_results": 1},
                         headers=UA, timeout=25)
        if r.status_code != 200:
            return None
        t = re.search(r"<entry>.*?<title>(.*?)</title>", r.text, re.S)
        i = re.search(r"<id>(http[^<]+)</id>", r.text.split("<entry>")[-1]) if "<entry>" in r.text else None
        if not t:
            return None
        return dict(title=re.sub(r"\s+", " ", t.group(1)).strip(),
                    id=i.group(1) if i else None, score=sim(title, t.group(1)))
    except Exception:
        return None


if __name__ == "__main__":
    entries = parse_bib(BIB)
    print(f"Parsed {len(entries)} entries from references.bib\n")
    print(f"{'key':28s} {'CR':>5s} {'aX':>5s}  verdict")
    print("-" * 96)
    flagged, ok = [], 0
    report = []
    for e in entries:
        if not e["title"]:
            print(f"{e['key']:28s} {'--':>5s} {'--':>5s}  NO TITLE FIELD"); flagged.append(e["key"]); continue
        cr = crossref_lookup(e["title"]) or {}
        ax = None
        crs = cr.get("score", 0) or 0
        if crs < 0.85:
            ax = arxiv_lookup(e["title"]) or {}
        axs = (ax or {}).get("score", 0) or 0
        best = max(crs, axs)
        if best >= 0.85:
            src = "CrossRef" if crs >= axs else "arXiv"
            yr_up = cr.get("year")
            yr_ok = (str(yr_up) == str(e["year"])) if (yr_up and e["year"]) else None
            verdict = f"VERIFIED via {src}"
            if src == "CrossRef" and cr.get("doi"):
                verdict += f"  doi:{cr['doi']}"
            if yr_ok is False:
                verdict += f"  [YEAR MISMATCH: bib={e['year']} upstream={yr_up}]"
            ok += 1
        else:
            verdict = "*** UNVERIFIED — open by hand ***"
            flagged.append(e["key"])
        print(f"{e['key']:28s} {crs:5.2f} {axs:5.2f}  {verdict}")
        report.append(dict(key=e["key"], title=e["title"], cr=cr, ax=ax, verdict=verdict))
        time.sleep(0.4)
    print("-" * 96)
    print(f"\nVERIFIED: {ok}/{len(entries)}    FLAGGED: {len(flagged)}")
    if flagged:
        print("Flagged keys:", ", ".join(flagged))
    json.dump(report, open("../results/ref_verification.json", "w"), indent=2)
