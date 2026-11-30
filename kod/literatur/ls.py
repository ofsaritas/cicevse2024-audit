import re,sys,urllib.request,urllib.parse,html
base=sys.argv[1]
def ls(u,d=0):
    if d>4: return
    try: t=urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=60).read().decode('utf-8','ignore')
    except Exception as e: print('  '*d,'ERR',u,e); return
    rows=re.findall(r'<a href="([^"]+)">[^<]*</a>\s*</td>\s*<td[^>]*>([^<]*)</td>\s*<td[^>]*>([^<]*)</td>',t)
    if not rows:
        rows=[(h,m.strip(),s.strip()) for h,m,s in re.findall(r'<a href="([^"]+)">[^<]*</a>\s+(\S+ \S+)\s+(\S+)',t)]
    for h,m,s in rows:
        if h.startswith('?') or h.startswith('/'): continue
        name=html.unescape(urllib.parse.unquote(h))
        print('  '*d+name, '|', m.strip(), '|', s.strip())
        if h.endswith('/'): ls(u+h,d+1)
ls(base)
