"""Follow Inkling's actual player selections through native kick contact and first possession."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys
from attribute_native_offside_touches import replay_touches
from compare_passing_target_matches import OUT
from match_store import load_match,save


def trace(path):
    g=load_match(path);rs=g["decisions"];cases=[]
    for i,r in enumerate(rs[:-1]):
        tag=r.get("target_comparison",{})
        if "options" in tag and r["reply"] in tag["options"]:
            n=tag["options"][r["reply"]]
            cases.append(dict(tick=i,passer=r["state"]["active"],shirt=n,
                         higher=n==next(iter(tag["options"].values())),next=rs[i+1]["reply"]))
    if not cases:return []
    raw=replay_touches(path,g,{c["tick"] for c in cases},True)
    options={};touches=defaultdict(list)
    for line in raw:
        t=line.split()
        if t[0]=="P":options[t[2],t[3],t[4]]=int(t[8])
        if t[0]=="T" and t[6]=="0":
            touches[int(t[1])].append((int(t[3]),int(t[4]),int(t[5]),options.get((t[2],t[3],t[4]))))
    for c in cases:
        i=c["tick"];state=rs[i]["state"];sender=c["passer"];kick=None
        c.update(seed=g["seed"],selected=False,kicked=False,received=False,kept=False)
        if c["next"]!="p":continue
        for j in range(i+1,min(i+20,len(rs)-1)):
            s=rs[j]["state"]
            if s["mode"]!="normal" or s["score"]!=state["score"] or s["possession"][0]==1:break
            contact=next((t for t in touches[j] if t[:2]==(0,sender) and t[2] in (4,5,6,8)),None)
            if contact:
                if contact[2]==4:kick=j;c["kicked"]=True;c["selected"]=contact[3]==c["shirt"]
                break
        if kick is None:continue
        for j in range(kick+1,min(kick+60,len(rs)-10)):
            s=rs[j]["state"];team,who=s["possession"]
            if s["mode"]!="normal" or s["score"]!=state["score"] or team==1:break
            if team==0 and who!=sender:
                c["received"]=who==c["shirt"]
                if c["received"] and c["selected"]:
                    c["kept"]=True
                    for t in range(j,j+11):
                        z=rs[t]["state"]
                        if z["score"][0]>state["score"][0]:break
                        if z["mode"]!="normal" or z["score"]!=state["score"] or z["possession"][0]==1:
                            c["kept"]=False;break
                        if any(v[0]==0 and v[2]==8 for v in touches[t]):break
                break
            if any(v[0]==1 or (v[:2]==(0,sender) and v[2] in (4,5,6,8)) for v in touches[j]):break
    return cases


def audit(stage,arm):
    ps=sorted((OUT/stage/"medium"/arm).glob("match-*.json"));assert len(ps)==20
    with ProcessPoolExecutor(max_workers=3) as pool:rs=[r for group in pool.map(trace,ps) for r in group]
    totals={}
    for label,items in (("all",rs),("higher",[v for v in rs if v["higher"]]),("alternative",[v for v in rs if not v["higher"]])):
        c=Counter(turns=len(items),short_requested=sum(v["next"]=="p" for v in items))
        for v in items:c.update({k:v[k] for k in ("kicked","selected","received","kept")})
        totals[label]=c
    save(OUT/stage/(arm+"-pass-receipts.json"),dict(counts=totals,events=rs));print(arm,totals,flush=True)


if __name__=="__main__":audit(sys.argv[1],sys.argv[2])
