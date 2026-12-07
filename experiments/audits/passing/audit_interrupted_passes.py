"""Find when a defensive pass reaches foot contact only after opponents have touched the ball."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from compare_clean_defenses import frozen_json
from match_store import load_match,save
from trace_native_concessions import OUT as NATIVE,source

OUT=NATIVE/"interrupted-passes"
BUTTON={"short pass":"p","long pass":"l","high pass":"h"}
GROUPS=("official","test_new","training_early","training_later","development","confirmation")


def sample(job):
    group,p=job;g=load_match(p);rows=g["decisions"];native=json.loads((NATIVE/group/p.name).read_text())
    ts=native["touches"];goals=native["conceded"];links=[];c=Counter()
    for j,e in enumerate(ts):
        if e["team"] or not e["shirt"] or e["action"] not in BUTTON or e["type"]!="kicked":continue
        end=e["tick"];s=rows[end]["state"];n=e["shirt"];k=BUTTON[e["action"]]
        if s["mode"]!="normal" or s["ball"][0]>=0:continue
        c["own_half_kicks"]+=1
        begin=None
        for i in range(end,max(-1,end-26),-1):
            r=rows[i];z=r["state"]
            if z["score"]!=s["score"] or z["mode"]!="normal" or z["active"]!=n:break
            if r["reply"] in ("s","l","h","p"):
                if r["reply"]==k and z["possession"]==[0,n]:begin=i
                break
        if begin is None:continue
        c["attributed_kicks"]+=1
        prior=[t for t in ts[:j] if t["tick"]>=begin]
        opponent=[t for t in prior if t["team"]==1]
        if not opponent:continue
        if any(t["team"]==0 for t in prior if t["ms"]>opponent[-1]["ms"]):continue
        theirs=[t for t in range(begin+1,end+1) if rows[t]["state"]["possession"][0]==1]
        if not theirs:continue
        following=None
        for t in range(end+1,min(len(rows),end+131)):
            z=rows[t]["state"]
            if z["score"]!=s["score"]:
                if t in goals:following=t
                break
            if z["mode"]!="normal":break
        links.append(dict(seed=g["seed"],request=begin,kick=end,shirt=n,button=k,
                          final_opponent_touch=opponent[-1],opponent_control_ticks=theirs,
                          ball_x=s["ball"][0],goal_against=following))
    return c,links


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(description="A native completed defensive kick by a controlled outfielder in normal play is linked to their nearest prior pass/shot request (maximum 25 ticks), only if the button matches the kick, the player had possession at request, and control stayed on that shirt until contact. For the interrupted subset require both opposing possession and a real native opponent touch between request and release, with no subsequent intervening touch by our team. Count distinct near-term goals up to 13 seconds before another stoppage. This measures association; it does not assign blame."))
    report={}
    for stage in GROUPS:
        ps=sorted(source(stage).glob("match-*.json"));assert len(ps)==20
        with ProcessPoolExecutor(max_workers=3) as pool:results=list(pool.map(sample,[(stage,p) for p in ps]))
        c=sum((z for z,_ in results),Counter());es=[e for _,v in results for e in v]
        report[stage]=dict(kicks=c,interrupted=len(es),goals=len({(e["seed"],e["goal_against"]) for e in es if e["goal_against"]}),events=es)
    assert len({p.name for stage in GROUPS for p in source(stage).glob("match-*.json")})==120
    assert any(e["seed"]==1291233906 and e["request"]==1157 and e["kick"]==1173 and e["goal_against"]==1197 for e in report["official"]["events"])
    save(OUT/"audit.json",report)
    print([(s,r["interrupted"],r["goals"]) for s,r in report.items()],flush=True)


if __name__=="__main__":main()
