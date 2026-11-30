import json,sys,urllib.request,urllib.parse
dois=sys.argv[1:]
for d in dois:
    try:
        r=urllib.request.urlopen(urllib.request.Request("https://api.crossref.org/works/"+urllib.parse.quote(d),headers={"User-Agent":"audit-check/1.0 (mailto:none)"}),timeout=30)
        m=json.load(r)["message"]
        au="; ".join(f"{a.get('family','')}, {a.get('given','')}" for a in m.get("author",[]))
        print("DOI",d,"|",m.get("type"),"|",(m.get("title") or [""])[0],"|",(m.get("container-title") or [""])[0],"|vol",m.get("volume"),"|iss",m.get("issue"),"|pp",m.get("page"),"|art",m.get("article-number"),"|yr",(m.get("issued",{}).get("date-parts") or [[None]])[0])
        print("   AU:",au)
    except Exception as e: print("DOI",d,"ERR",e)
