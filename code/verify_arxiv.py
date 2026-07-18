"""Verify arXiv IDs cited in references.bib against the live arXiv API."""
import urllib.request, re, time

ids = {
    '1806.00582': ('zhao2018federated', 'Federated Learning with Non-IID Data', 'Zhao'),
    '1812.01097': ('caldas2018leaf', 'LEAF: A Benchmark for Federated Settings', 'Caldas'),
    '2202.01602': ('krishna2022disagreement', 'The Disagreement Problem in Explainable Machine Learning', 'Krishna'),
    '2411.05874': ('lopezramos2024interplay', 'Interplay between Federated Learning and Explainable', 'Lopez-Ramos'),
    '2602.13485': ('tursucular2026crossclient', 'Federated Learning of Nonlinear Temporal Dynamics', 'Tursucular'),
}

def fetch(arxiv_id):
    url = 'http://export.arxiv.org/api/query?id_list=' + arxiv_id
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode('utf-8', 'replace')

for aid, (key, exp_title, exp_auth) in ids.items():
    try:
        xml = fetch(aid)
        entry = re.search(r'<entry>(.*?)</entry>', xml, re.S)
        if not entry or ('http://arxiv.org/abs/' + aid) not in xml:
            print("[MISSING] %-28s arXiv:%s -> NO SUCH PREPRINT (or ID differs)" % (key, aid))
            time.sleep(1); continue
        blk = entry.group(1)
        title = re.sub(r'\s+', ' ', re.search(r'<title>(.*?)</title>', blk, re.S).group(1)).strip()
        authors = re.findall(r'<name>(.*?)</name>', blk)
        first = authors[0] if authors else '?'
        tq = set(re.findall(r'[a-z0-9]+', exp_title.lower()))
        tt = set(re.findall(r'[a-z0-9]+', title.lower()))
        ov = len(tq & tt) / max(len(tq), 1)
        a_ok = exp_auth.split('-')[0].lower() in first.lower()
        status = 'OK' if ov > 0.6 and a_ok else 'REVIEW'
        print("[%-6s] %-28s arXiv:%s" % (status, key, aid))
        print("         arXiv title : %s" % title[:70])
        print("         arXiv author: %s  (expected first: %s)  title-overlap %.2f" % (first, exp_auth, ov))
    except Exception as ex:
        print("[ERROR ] %-28s arXiv:%s  %s" % (key, aid, str(ex)[:70]))
    time.sleep(1.2)
