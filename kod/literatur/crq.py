import json,sys,urllib.request,urllib.parse
for q in sys.argv[1:]:
    u="https://api.crossref.org/works?rows=3&query.bibliographic="+urllib.parse.quote(q)
    m=json.load(urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"audit-check/1.0"}),timeout=30))["message"]["items"]
    print("Q:",q)
    for it in m:
        au="; ".join(f"{a.get('family','')}, {a.get('given','')}" for a in it.get("author",[]))
        print("  ",it["DOI"],"|",(it.get("title") or [""])[0],"|",(it.get("container-title") or [""])[0],"|pp",it.get("page"),"|yr",(it.get("issued",{}).get("date-parts") or [[None]])[0]);print("     AU:",au)
