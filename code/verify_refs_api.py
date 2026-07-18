"""Verify every references.bib DOI against the live CrossRef / DataCite API."""
import re, json, urllib.request, urllib.parse, urllib.error, time
from collections import Counter

txt = open('references.bib', encoding='utf-8').read()
entries = re.split(r'\n@', txt)

def field(block, name):
    m = re.search(name + r'\s*=\s*\{(.+?)\}\s*,?\s*\n', block, re.S)
    if not m:
        m = re.search(name + r'\s*=\s*"(.+?)"\s*,?\s*\n', block, re.S)
    return re.sub(r'\s+', ' ', m.group(1)).strip() if m else None

def clean(s):
    if not s:
        return ''
    s = re.sub(r'[{}\\]', '', s)
    s = s.replace('``', '').replace("''", '')
    return re.sub(r'\s+', ' ', s).strip().lower()

recs = []
for e in entries:
    if '=' not in e:
        continue
    km = re.match(r'\w+\{([^,]+),', e)
    recs.append(dict(key=km.group(1) if km else '?', doi=field(e, 'doi'),
                     title=field(e, 'title'), author=field(e, 'author'), year=field(e, 'year')))

def crossref(doi):
    url = 'https://api.crossref.org/works/' + urllib.parse.quote(doi) + '?mailto=verify@example.org'
    req = urllib.request.Request(url, headers={'User-Agent': 'refcheck/1.0 (mailto:verify@example.org)'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)['message']

def datacite(doi):
    url = 'https://api.datacite.org/dois/' + urllib.parse.quote(doi)
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)['data']['attributes']

print("Verifying %d entries...\n" % len(recs))
results = []
for rec in recs:
    doi, key = rec['doi'], rec['key']
    if not doi:
        results.append((key, 'NO_DOI', '', rec['title']))
        print("[ -- ]  %-32s no DOI (conf/arXiv preprint)" % key)
        continue
    src = 'crossref'
    try:
        try:
            m = crossref(doi)
            ct = clean(' '.join(m.get('title', [''])))
            ca = m.get('author', [])
            cfam = clean(ca[0].get('family', '')) if ca else ''
            cyear = ''
            for k in ('published-print', 'published-online', 'published', 'issued'):
                if k in m and m[k].get('date-parts'):
                    cyear = str(m[k]['date-parts'][0][0]); break
        except urllib.error.HTTPError as he:
            if he.code == 404 and doi.lower().startswith('10.48550'):
                src = 'datacite'; a = datacite(doi)
                ct = clean((a.get('titles') or [{}])[0].get('title', ''))
                cr = a.get('creators') or []
                cfam = clean((cr[0].get('familyName') or cr[0].get('name', '')) if cr else '')
                cyear = str(a.get('publicationYear', ''))
            else:
                raise
        bt = clean(rec['title'])
        first_fam = clean(re.split(r' and ', rec['author'])[0].split(',')[0]) if rec['author'] else ''
        bt_tok = set(re.findall(r'[a-z0-9]+', bt))
        ct_tok = set(re.findall(r'[a-z0-9]+', ct))
        overlap = len(bt_tok & ct_tok) / max(len(bt_tok), 1)
        ok_t = 'OK' if overlap > 0.6 else 'CHECK(%.2f)' % overlap
        ff = first_fam.split()[-1] if first_fam else ''
        ok_a = 'OK' if ff and cfam and (ff in cfam or cfam.split()[-1] in first_fam) else 'CHECK(%s|%s)' % (first_fam, cfam)
        ok_y = 'OK' if rec['year'] == cyear else 'CHECK(%s|%s)' % (rec['year'], cyear)
        status = 'OK' if ok_t == 'OK' and ok_a == 'OK' and ok_y == 'OK' else 'REVIEW'
        results.append((key, status, doi, "title:%s author:%s year:%s [%s]" % (ok_t, ok_a, ok_y, src)))
        print("[%-6s] %-32s %s" % (status, key, doi))
        print("         title:%s  author:%s  year:%s  [%s]" % (ok_t, ok_a, ok_y, src))
    except Exception as ex:
        results.append((key, 'ERROR', doi, str(ex)[:90]))
        print("[ERROR ] %-32s %s  %s" % (key, doi, str(ex)[:90]))
    time.sleep(0.6)

print("\n=== SUMMARY ===")
print(dict(Counter(r[1] for r in results)))
print("\nNeeds attention:")
for key, st, doi, info in results:
    if st not in ('OK', 'NO_DOI'):
        print("  [%s] %s  %s" % (st, key, info))
json.dump([dict(key=k, status=s, doi=d, info=i) for k, s, d, i in results],
          open('results/ref_api_verification.json', 'w'), indent=2)
