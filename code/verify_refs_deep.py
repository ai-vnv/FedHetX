"""Resolve the title-flag DOIs and confirm the no-DOI entries are real papers."""
import re, json, urllib.request, urllib.parse, time

def get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'refcheck/1.0 (mailto:verify@example.org)'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)

print("=== (1) Actual CrossRef titles for the two title-flagged DOIs ===")
for doi in ['10.1145/2939672.2939778', '10.1145/3375627.3375830']:
    m = get('https://api.crossref.org/works/' + urllib.parse.quote(doi))['message']
    print("DOI", doi)
    print("   title:", (m.get('title') or ['?'])[0])
    print("   author1:", (m.get('author') or [{}])[0].get('family', '?'),
          "| year:", (m.get('issued', {}).get('date-parts', [['?']])[0][0]))
    time.sleep(0.5)

print("\n=== (2) No-DOI entries: CrossRef title-search to confirm each is real ===")
noDOI = {
 'mcmahan2017communication': 'Communication-Efficient Learning of Deep Networks from Decentralized Data',
 'li2020federated': 'Federated Optimization in Heterogeneous Networks',
 'zhao2018federated': 'Federated Learning with Non-IID Data',
 'caldas2018leaf': 'LEAF: A Benchmark for Federated Settings',
 'lundberg2017unified': 'A Unified Approach to Interpreting Model Predictions',
 'sundararajan2017axiomatic': 'Axiomatic Attribution for Deep Networks',
 'sundararajan2020many': 'The Many Shapley Values for Model Explanation',
 'covert2021improving': 'Improving KernelSHAP: Practical Shapley Value Estimation Using Linear Regression',
 'krishna2022disagreement': 'The Disagreement Problem in Explainable Machine Learning',
 'tursucular2026crossclient': 'Federated Learning of Nonlinear Temporal Dynamics with Graph Attention',
}
expected_author = {
 'mcmahan2017communication':'mcmahan','li2020federated':'li','zhao2018federated':'zhao',
 'caldas2018leaf':'caldas','lundberg2017unified':'lundberg','sundararajan2017axiomatic':'sundararajan',
 'sundararajan2020many':'sundararajan','covert2021improving':'covert','krishna2022disagreement':'krishna',
 'tursucular2026crossclient':'tursucular',
}
for key, title in noDOI.items():
    q = urllib.parse.quote(title)
    try:
        r = get('https://api.crossref.org/works?query.bibliographic=' + q + '&rows=3&mailto=verify@example.org')
        items = r['message']['items']
        found = None
        for it in items:
            t = (it.get('title') or [''])[0].lower()
            tok_q = set(re.findall(r'[a-z0-9]+', title.lower()))
            tok_t = set(re.findall(r'[a-z0-9]+', t))
            if len(tok_q & tok_t) / max(len(tok_q), 1) > 0.6:
                found = it; break
        if found:
            fam = (found.get('author') or [{}])[0].get('family', '?').lower()
            yr = found.get('issued', {}).get('date-parts', [['?']])[0][0]
            auth_ok = expected_author[key] in fam or fam in expected_author[key]
            print("[FOUND%s] %-28s -> '%s' (%s, %s)" % (
                '' if auth_ok else '?AUTH', key, (found.get('title') or ['?'])[0][:60], fam, yr))
        else:
            print("[NOTFND] %-28s  (arXiv-only or not indexed in CrossRef; check arXiv)" % key)
    except Exception as ex:
        print("[ERR   ] %-28s  %s" % (key, str(ex)[:70]))
    time.sleep(0.8)
