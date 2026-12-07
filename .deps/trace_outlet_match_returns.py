"""Compare possession and goals at fixed times after the first changed early pass, through full time."""
from audit_pre_receipt_motion import groups
from measure_early_outlet_coverage import OUT as ARCH
from play_early_ground_outlet import OUT
from match_store import load_match,save
from play_crowded_warning import read
HORIZONS=(30,150,300,600)
def difference(old,new):
    a,b=[load_match(p) for p in (old,new)]
    rows=[[*g["decisions"],dict(state=g["final_state"])] for g in (a,b)]
    t=next((i for i,(r,z) in enumerate(zip(a["decisions"],b["decisions"],strict=True)) if r["reply"]!=z["reply"]),None)
    if t is None:
        assert a["score"]==b["score"]
        return
    s=rows[0][t]["state"];assert s==rows[1][t]["state"] and rows[1][t]["early_ground_outlet"]
    score=s["score"];orig=rows[0][t]["state"];side=orig["possession"][0];assert side==0
    metrics=[]
    for rs in rows:
        first_goal=next((i-t for i in range(t+1,len(rs)) if rs[i]["state"]["score"][1]>score[1]),None)
        outcomes={}
        for length in HORIZONS:
            stop=min(t+length,len(rs)-1);end=rs[stop]["state"]["score"];outcomes[str(length)]=[v-u for v,u in zip(end,score)]
        outcomes["full"]=[v-u for v,u in zip(rs[-1]["state"]["score"],score)]
        loss=outlet=False;first_other=None
        for i in range(t+1,min(t+31,len(rs))):
            z=rs[i]["state"]
            if z["mode"]!="normal" or z["score"]!=score:break
            side,n=z["possession"]
            if side==1:
                first_other=first_other or ["opponent",n,i-t]
                loss=z["ball"][0]<0;break
            if side==0 and n!=orig["active"]:
                outlet=True;first_other=first_other or ["teammate",n,i-t]
        metrics.append(dict(score_windows=outcomes,first_concession_after=first_goal,loss=loss,outlet=outlet,first_other=first_other))
    return dict(seed=a["seed"],tick=t,start=score,original=a["score"],early=b["score"],arms=metrics)
def summarize(pairs):
    rs=[r for p,q in pairs if (r:=difference(p,q))]
    if not rs:return {}
    summary={}
    for i,label in enumerate(("current","early")):
        summary[label]=dict(goal_windows={str(h):[sum(r["arms"][i]["score_windows"][str(h)][k] for r in rs) for k in (0,1)] for h in (*HORIZONS,"full")},
             first_three_seconds={k:sum(r["arms"][i][k] for r in rs) for k in ("loss","outlet")})
    return dict(changed=len(rs),summary=summary,rows=rs)
def main():
    d=read(OUT/"design.json");live=[]
    for i,seeds in enumerate(d["cohorts"]["screen"],1):
        p=OUT/f"screen-{i}"
        live.extend((p/"current"/f"match-{s}.json",p/"early_pass"/f"match-{s}.json") for s in seeds)
    result={"prospective":summarize(live)}
    if (ARCH/"result.json").exists():
        ps=groups();arch=[]
        for g,lst in ps.items():
            for p in lst:
                q=ARCH/"matches"/g/p.name
                if q.is_file():arch.append((p,q))
        result["archived"]=summarize(arch)
    save(OUT/"goal-timing.json",result)
    print({k:v["summary"] for k,v in result.items()},flush=True)
if __name__=="__main__":main()
