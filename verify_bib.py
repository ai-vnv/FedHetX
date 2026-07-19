import urllib.request, json, re, time, urllib.parse, sys
sys.stdout.reconfigure(encoding='utf-8')

with open('references.bib', 'r', encoding='utf-8') as f:
    bib = f.read()

entries = re.findall(r'@(\w+)\s*\{\s*([^,]+),(.*?)\n\}', bib, re.DOTALL)
print(f'Found {len(entries)} entries across references.bib.')

def check_crossref(doi):
    url = f'https://api.crossref.org/works/{urllib.parse.quote(doi)}'
    req = urllib.request.Request(url, headers={'User-Agent': 'FedHetX-Check/1.0 (mailto:test@example.com)'})
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read().decode('utf-8'))['message']
        title = data.get('title', [''])[0]
        year = data.get('issued', {}).get('date-parts', [[None]])[0][0]
        journal = data.get('container-title', [''])[0] if data.get('container-title') else data.get('publisher', '')
        return title, year, journal

def check_datacite(doi):
    url = f'https://api.datacite.org/dois/{urllib.parse.quote(doi)}'
    req = urllib.request.Request(url, headers={'User-Agent': 'FedHetX-Check/1.0 (mailto:test@example.com)'})
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read().decode('utf-8'))['data']['attributes']
        title = data.get('titles', [{'title': ''}])[0].get('title', '')
        year = data.get('publicationYear', '')
        journal = data.get('publisher', 'DataCite')
        return title, year, journal

for entry_type, key, fields_str in entries:
    doi_match = re.search(r'doi\s*=\s*[\{\"]([^\}\"]+)', fields_str, re.IGNORECASE)
    title_match = re.search(r'title\s*=\s*[\{\"]([^\}\"]+)', fields_str, re.IGNORECASE)
    title = title_match.group(1).replace('{','').replace('}','') if title_match else 'NO_TITLE'
    doi = doi_match.group(1).strip() if doi_match else None
    
    if doi:
        try:
            t, y, j = check_crossref(doi)
            print(f'[OK CrossRef] {key} | DOI: {doi} | Year: {y} | Venue: {j[:35]} | Title: {t[:45]}')
        except Exception:
            try:
                t, y, j = check_datacite(doi)
                print(f'[OK DataCite] {key} | DOI: {doi} | Year: {y} | Venue: {j[:35]} | Title: {t[:45]}')
            except Exception as e:
                print(f'[FAIL DOI] {key} | DOI: {doi} | Error: {e}')
    else:
        # Check OpenAlex for exact title match
        try:
            url = f'https://api.openalex.org/works?search={urllib.parse.quote(title)}&mailto=test@example.com'
            req = urllib.request.Request(url, headers={'User-Agent': 'FedHetX-Check/1.0 (mailto:test@example.com)'})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                results = data.get('results', [])
                if results:
                    best = results[0]
                    t = best.get('display_name', '')
                    y = best.get('publication_year', '')
                    d = best.get('doi', '')
                    venue = best.get('primary_location', {}).get('source', {})
                    v_name = venue.get('display_name', '') if venue else 'Preprint/Unknown'
                    print(f'[OpenAlex Match] {key} | Year: {y} | Venue: {v_name[:30]} | DOI: {d} | Title: {t[:45]}')
                else:
                    print(f'[No OpenAlex Match] {key} | Title: {title[:50]}')
        except Exception as e:
            print(f'[FAIL Search] {key} | Error: {e}')
    time.sleep(0.3)
