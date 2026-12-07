"""Locate the approach to first controls that immediately precede goals against."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist,hypot
import json

from compare_clean_defenses import frozen_json
from match_store import load_match,save
from predict_challenged_kicks import GROUPS,TOUCHES,source
from review_loft_concessions import origin
from shot_preparation import metres

OUT=TOUCHES/"before-first-control"


def geometry(s,n):
    p=metres(s["ours"][n]);ball=metres(s["ball"])
    rival=min((dist(p,metres(q)),j) for j,(q,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if on)
    v=metres(s["ours_direction"][n]);b=metres(s["ball_direction"])
    return dict(distance=round(dist(ball,p),2),rival_distance=round(rival[0],2),rival=rival[1],
                speed=round(hypot(*v),2),heading=[round(z,2) for z in v],ball_speed=round(hypot(*b),2),
                ball_height=s["ball"][2],x=round(p[0],1),y=round(p[1],1),owner=s["possession"][0],
                controlled=s["active"]==n,sprint="sprint" in s["sticky"])


def scan(job):
    stage,path=job;g=load_match(path);rows=g["decisions"]+[dict(state=g["final_state"])]
    log=json.loads((TOUCHES/stage/path.name).read_text());ls=defaultdict(list)
    for t in log["conceded"]:
        o=origin(rows,t)
        if o["kind"]=="own_half_turnover":ls[o["tick"]].append(t)
    es=[];latest=None;episode=None
    for i,row in enumerate(rows):
        s=row["state"];side,n=s["possession"];touched=side>=0
        if s["mode"]!="normal" or (i and s["score"]!=rows[i-1]["state"]["score"]):
            latest=None;episode=None;continue
        if not touched:continue
        different=latest is None or latest[1:]!=(side,n)
        if different:
            if episode:
                episode.update(next_team=side,next_shirt=n,next_tick=i)
                episode=None
            if side==0 and n>0 and s["active"]==n and s["ball"][0]<0:
                prev=latest if latest and i-latest[0]<=50 else None
                kind=("teammate" if prev[1]==0 else "opponent") if prev else "unknown"
                e=dict(seed=g["seed"],start=i,shirt=n,previous=kind,prior_shirt=prev[2] if prev else None,
                       next_team=None,next_shirt=None,next_tick=None,goals=[],before={},geometry=geometry(s,n))
                for age in (2,4,6):
                    if i>=age and all(r["state"]["mode"]=="normal" and r["state"]["score"]==s["score"] for r in rows[i-age:i]):
                        e["before"][str(age)]=geometry(rows[i-age]["state"],n)
                es.append(e);episode=e
        if episode and i in ls:episode["goals"]+=ls[i]
        latest=(i,side,n)
    return es,sum(map(len,ls.values()))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="In all 120 baseline full matches, count distinct own-half controls by the controlled outfielder. Merge loose-ball frames until possession changes to a different shirt, team, or stoppage. Associate a goal only if this spell contains our last observed possession before the uninterrupted scoring attack. Record the source of the incoming ball and the visible controlled player, ball and opponent geometry 0.2, 0.4, and 0.6 s before receipt. For immediate turnovers count first possession by the rival within 1.2 s, before a teammate takes the ball."))
    all_es=[];all_own=0
    for stage in GROUPS:
        f=OUT/(stage+"-controls.json")
        if not f.exists():
            with ProcessPoolExecutor(max_workers=3) as pool:
                matches=list(pool.map(scan,[(stage,p) for p in sorted(source(stage).glob("match-*.json"))]))
            save(f,dict(controls=[r for es,_ in matches for r in es],own_half_origins=sum(z for _,z in matches)))
        d=json.loads(f.read_text());all_es.extend(d["controls"]);all_own+=d["own_half_origins"]
    counts={}
    for kind in ("all","teammate","opponent","unknown"):
        es=[e for e in all_es if kind=="all" or kind==e["previous"]]
        early=[e for e in es if e["next_team"]==1 and e["next_tick"]-e["start"]<=12]
        q=[e for e in early if e["goals"]]
        counts[kind]=dict(controls=len(es),early_losses=len(early),scoring_attacks=sum(len(e["goals"]) for e in es),
             early_scoring_attacks=sum(len(e["goals"]) for e in q),
             controlled_loose_four_ticks_before=sum(bool((b:=e["before"].get("4")) and b["controlled"] and b["owner"]==-1) for e in q))
    save(OUT/"summary.json",dict(matches=120,own_half_origins=all_own,groups=counts,scoring_cases=[e for e in all_es if e["goals"]]))
    print(all_own,counts,flush=True)


if __name__=="__main__":main()
