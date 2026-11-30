import json,sys,urllib.request,urllib.parse,re
for doi in sys.argv[1:]:
    u="https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&query=DOI:%22"+urllib.parse.quote(doi)+"%22"
    d=json.load(urllib.request.urlopen(u,timeout=60))
    r=d['resultList']['result']
    if not r: print(doi,"NOT IN EPMC"); continue
    r=r[0]; print("==",doi,r.get('pmcid'),r.get('title'))
    print("ABS:",re.sub('<[^>]+>','',r.get('abstractText',''))[:3000])
    if r.get('pmcid'):
        x=urllib.request.urlopen(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{r['pmcid']}/fullTextXML",timeout=120).read().decode('utf-8','ignore')
        t=re.sub(r'\s+',' ',re.sub('<[^>]+>',' ',x))
        open(doi.replace('/','_')+'.txt','w',encoding='utf-8').write(t); print("FULLTEXT chars",len(t))
