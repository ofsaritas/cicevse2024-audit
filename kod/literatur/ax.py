import sys,urllib.request,urllib.parse,re,time
for q in sys.argv[1:]:
    u="http://export.arxiv.org/api/query?max_results=2&search_query="+urllib.parse.quote('ti:"'+q+'"')
    x=urllib.request.urlopen(u,timeout=60).read().decode()
    print("Q:",q)
    for e in re.findall(r"<entry>(.*?)</entry>",x,re.S):
        g=lambda t:re.sub(r"\s+"," ",(re.search(f"<{t}>(.*?)</{t}>",e,re.S) or [None,""])[1]).strip()
        print("  ",g("id"),"|",g("title"),"|",g("published")[:10]);print("   AU:",re.findall(r"<name>(.*?)</name>",e));print("   AB:",g("summary")[:1600])
    time.sleep(3)
