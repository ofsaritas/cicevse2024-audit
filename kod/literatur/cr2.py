import json,sys,urllib.request,urllib.parse
qs=["Securing IoT-enabled Electric Vehicle Charging Stations: a Deep Learning-based Intrusion Detection System","forensic analysis of cyberattacks in electric vehicle charging systems","Anomaly Detection in Electric Vehicle Charging Stations Using Federated Learning","CICEVSE2024 intrusion detection","CICEV2023 electric vehicle charging DDoS dataset"]
for q in qs:
    u="https://api.crossref.org/works?rows=2&mailto=x@example.org&query.bibliographic="+urllib.parse.quote(q)
    try: d=json.load(urllib.request.urlopen(u,timeout=60))
    except Exception as e: print("ERR",q,e); continue
    print("Q:",q)
    for it in d['message']['items']:
        au=", ".join((a.get('given','')+' '+a.get('family','')).strip() for a in it.get('author',[])[:6])
        y=(it.get('issued',{}).get('date-parts') or [[None]])[0][0]
        print("   ",it.get('DOI'),"|",(it.get('title') or [''])[0][:110],"|",(it.get('container-title') or [''])[0][:70],"|",y,"|",au,"| vol",it.get('volume'),"p",it.get('page'),it.get('article-number'))
