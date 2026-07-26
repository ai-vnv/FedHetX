"""Verify every entry in references.bib against CrossRef, arXiv and doi.org.

Fabricated or mis-attributed citations are a real failure mode. This resolves
each bib entry against live metadata and reports, per key, whether the title,
first author and year agree with an authoritative record.

Usage:
    python fedhetx/verify_refs.py                 # writes results/ref_verification.json
    python fedhetx/verify_refs.py --offline       # re-summarise the stored run only

Verdicts:
    OK        title, first author and year all matched
    REVIEW    matched a record, but a field disagrees -- open it by hand
    NO_MATCH  nothing authoritative found -- open it by hand
    NO_NET    the lookup could not run (no network)

Network failures are never silently treated as verification: a key that could
not be checked is reported as NO_NET, and the exit status is non-zero unless
every key reaches OK.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
BIB = os.path.join(ROOT, "Paper", "references.bib")
OUT = os.path.join(ROOT, "results", "ref_verification.json")
UA = {"User-Agent": "FedHetX-refcheck/1.0 (mailto:anonymous@example.org)"}
TIMEOUT = 20


# ----------------------------------------------------------------- bib parsing
def parse_bib(path):
    """Return [{key, type, title, author, year, doi, journal, ...}]."""
    text = open(path, encoding="utf-8", errors="replace").read()
    entries = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,]+),", text):
        etype, key = m.group(1).lower(), m.group(2).strip()
        # The regex already consumed the entry's opening brace, so we start
        # inside the entry at depth 1 and scan for the brace that closes it.
        i, depth = m.end(), 1
        while i < len(text) and depth:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body = text[m.end():i]
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*", body):
            j = fm.end()
            if j < len(body) and body[j] == "{":
                d, k = 1, j + 1
                while k < len(body) and d:
                    d += (body[k] == "{") - (body[k] == "}")
                    k += 1
                fields[fm.group(1).lower()] = body[j + 1:k - 1].strip()
            else:
                fields[fm.group(1).lower()] = body[j:].split(",")[0].strip().strip('"')
        fields.update(key=key, type=etype)
        entries.append(fields)
    return entries


def norm(s):
    s = re.sub(r"\{|\}|\\[a-zA-Z]+|[^\w\s]", " ", (s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def title_match(a, b):
    A, B = set(norm(a).split()), set(norm(b).split())
    if not A or not B:
        return 0.0
    return len(A & B) / max(len(A), len(B))


def first_surname(author_field):
    if not author_field:
        return ""
    first = re.split(r"\band\b", author_field)[0].strip()
    return norm(first.split(",")[0].split()[-1] if "," not in first
                else first.split(",")[0])


# ------------------------------------------------------------------- lookups
def _get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read().decode("utf-8", "replace")


def crossref(entry):
    """Prefer the DOI when present; otherwise search by title."""
    doi = (entry.get("doi") or "").strip()
    if doi and not doi.lower().startswith("10.48550"):
        try:
            j = json.loads(_get("https://api.crossref.org/works/" + urllib.parse.quote(doi)))
            return j["message"]
        except Exception:
            pass
    try:
        q = urllib.parse.urlencode({"query.bibliographic": entry.get("title", ""), "rows": 3})
        j = json.loads(_get("https://api.crossref.org/works?" + q))
        items = j["message"]["items"]
    except Exception:
        return None
    best, score = None, 0.0
    for it in items:
        t = (it.get("title") or [""])[0]
        s = title_match(entry.get("title", ""), t)
        if s > score:
            best, score = it, s
    # A loose threshold here produces confident-looking matches against entirely
    # unrelated papers (CrossRef's bibliographic search always returns its best
    # guess), so require a strong title overlap before trusting the record.
    return best if score >= 0.85 else None


def arxiv(entry):
    # Try the exact-phrase form first, then an unquoted all-fields query: the
    # phrase form misses titles containing punctuation arXiv normalises away.
    title = norm(entry.get("title", ""))
    xml = ""
    for sq in ('ti:"%s"' % title, "all:%s" % title):
        try:
            q = urllib.parse.urlencode({"search_query": sq, "max_results": 5})
            xml = _get("http://export.arxiv.org/api/query?" + q)
        except Exception:
            continue
        if "<entry>" in xml:
            break
    if "<entry>" not in xml:
        return None
    best, score = None, 0.0
    for m in re.finditer(r"<entry>(.*?)</entry>", xml, re.S):
        blk = m.group(1)
        t = re.search(r"<title>(.*?)</title>", blk, re.S)
        pub = re.search(r"<published>(\d{4})", blk)
        au = re.search(r"<name>(.*?)</name>", blk, re.S)
        idm = re.search(r"<id>(.*?)</id>", blk, re.S)
        if not t:
            continue
        s = title_match(entry.get("title", ""), t.group(1))
        if s > score:
            best, score = dict(title=t.group(1).strip(), year=pub.group(1) if pub else None,
                               author=au.group(1).strip() if au else "",
                               id=idm.group(1).strip() if idm else ""), s
    return best if score >= 0.85 else None


def check(entry):
    """Resolve one entry and produce a verdict."""
    rec = dict(key=entry["key"], title=entry.get("title", ""))
    year = re.search(r"\d{4}", entry.get("year", "") or "")
    year = year.group(0) if year else None

    cr = crossref(entry)
    src, up_title, up_year, up_author = None, None, None, None
    if cr:
        src = "crossref"
        up_title = (cr.get("title") or [""])[0]
        parts = cr.get("issued", {}).get("date-parts", [[None]])
        up_year = str(parts[0][0]) if parts and parts[0] and parts[0][0] else None
        auths = cr.get("author") or []
        up_author = norm(auths[0].get("family", "")) if auths else ""
        rec["doi"] = cr.get("DOI", "")
    else:
        ax = arxiv(entry)
        if ax:
            src = "arxiv"
            up_title, up_year = ax["title"], ax["year"]
            up_author = norm(ax["author"].split()[-1]) if ax["author"] else ""
            rec["arxiv_id"] = ax["id"]

    if src is None:
        rec.update(source=None, verdict="NO_MATCH",
                   detail="no authoritative record found")
        return rec

    notes = []
    if title_match(entry.get("title", ""), up_title) < 0.85:
        notes.append(f"title differs (upstream: {up_title!r})")
    mine = first_surname(entry.get("author") or entry.get("editor", ""))
    if mine and up_author and mine not in up_author and up_author not in mine:
        notes.append(f"first author differs (bib: {mine!r}, upstream: {up_author!r})")
    # arXiv reports the latest revision year; a newer upstream year on a preprint
    # is a versioning artifact, not a mismatch.
    if year and up_year and year != up_year and not (src == "arxiv" and up_year > year):
        notes.append(f"year differs (bib: {year}, upstream: {up_year})")

    rec.update(source=src, upstream_title=up_title, upstream_year=up_year,
               verdict="OK" if not notes else "REVIEW",
               detail="; ".join(notes) or "title, author and year all agree")
    return rec


def main(argv):
    if "--offline" in argv:
        if not os.path.exists(OUT):
            print("no stored run at", OUT)
            return 1
        rows = json.load(open(OUT))
    else:
        entries = parse_bib(BIB)
        print(f"checking {len(entries)} entries from {os.path.relpath(BIB, ROOT)}\n")
        rows = []
        for e in entries:
            try:
                r = check(e)
            except Exception as exc:                      # noqa: BLE001
                r = dict(key=e["key"], title=e.get("title", ""), source=None,
                         verdict="NO_NET", detail=f"lookup failed: {exc}")
            rows.append(r)
            print(f"  {r['key']:32s} {r['verdict']:9s} {r['detail'][:60]}")
            time.sleep(0.4)                               # be polite to the APIs
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump(rows, open(OUT, "w"), indent=2)

    tally = {}
    for r in rows:
        tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
    print("\nsummary: " + ", ".join(f"{v} {k}" for k, v in sorted(tally.items())))
    bad = [r for r in rows if r["verdict"] != "OK"]
    for r in bad:
        print(f"  -> {r['key']}: {r['verdict']} -- {r['detail']}")
    print(f"\nwrote {os.path.relpath(OUT, ROOT)}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
