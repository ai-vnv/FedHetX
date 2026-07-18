"""Confirm the 6 canonical no-DOI conference papers via arXiv title search."""
import urllib.request, urllib.parse, re, time

queries = {
 'mcmahan2017communication': ('Communication-Efficient Learning of Deep Networks Decentralized', 'McMahan', '2016'),
 'li2020federated': ('Federated Optimization in Heterogeneous Networks', 'Li', '2018-2020'),
 'lundberg2017unified': ('A Unified Approach to Interpreting Model Predictions', 'Lundberg', '2017'),
 'sundararajan2017axiomatic': ('Axiomatic Attribution for Deep Networks', 'Sundararajan', '2017'),
 'sundararajan2020many': ('The many Shapley values for model explanation', 'Sundararajan', '2019-2020'),
 'covert2021improving': ('Improving KernelSHAP Practical Shapley Value Estimation Linear Regression', 'Covert', '2020-2021'),
}

def search(q):
    url = 'http://export.arxiv.org/api/query?search_query=' + urllib.parse.quote('ti:"%s"' % q) + '&max_results=3'
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode('utf-8', 'replace')

for key, (title, auth, yr) in queries.items():
    try:
        xml = search(title)
        entries = re.findall(r'<entry>(.*?)</entry>', xml, re.S)
        hit = None
        for blk in entries:
            t = re.sub(r'\s+', ' ', re.search(r'<title>(.*?)</title>', blk, re.S).group(1)).strip()
            tq = set(re.findall(r'[a-z0-9]+', title.lower()))
            tt = set(re.findall(r'[a-z0-9]+', t.lower()))
            if len(tq & tt) / max(len(tq), 1) > 0.55:
                hit = (t, re.findall(r'<name>(.*?)</name>', blk), re.search(r'<id>.*?abs/(\S+?)</id>', blk))
                break
        if hit:
            t, authors, idm = hit
            first = authors[0] if authors else '?'
            a_ok = auth.lower() in first.lower()
            print("[%-6s] %-28s" % ('OK' if a_ok else 'REVIEW', key))
            print("         arXiv: %s | %s | %s" % ((idm.group(1) if idm else '?'), t[:55], first))
        else:
            print("[NOTFND] %-28s  (not surfaced by arXiv title search)" % key)
    except Exception as ex:
        print("[ERROR ] %-28s  %s" % (key, str(ex)[:70]))
    time.sleep(1.5)
