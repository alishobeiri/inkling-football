"""Check whether visible goalkeeper position predicts which half of our goal a shot travels toward."""
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
import json
import numpy as np
from compare_regain_first_headings import OUT
from match_store import load_match,save
from shot_preparation import metres
from trace_native_concessions import OUT as CONTACTS,source

GROUPS=("training_early","training_later","development","confirmation","official","test_new")


def read(job):
    stage,path=job;g=load_match(path);rows=g["decisions"]+[dict(state=g["final_state"])]
    log=json.loads((CONTACTS/stage/path.name).read_text())["touches"]
    shots=[e for e in log if e["team"]==1 and e["action"]=="shot" and e["type"]=="kicked"]
    result=[]
    for shot in shots:
        t=shot["tick"];s=rows[t]["state"];after=rows[t+1]["state"];n=shot["shirt"]
        if s["mode"]!="normal" or after["mode"]!="normal" or after["score"]!=s["score"]:continue
        bx,by=metres(s["ball"]);px,py=metres(after["ball"])
        vx,vy=metres(after["ball_direction"])
        if vx>=-.15 or bx< -52 or bx> -15:continue
        eta=(-54.4-px)/vx
        if not 0<eta<40:continue
        terminal=py+eta*vy
        kx,ky=metres(s["ours"][0]);ku,kv=metres(s["ours_direction"][0])
        if kx-bx>=-.3:continue
        ky_line=by+(ky-by)*(-54.4-bx)/(kx-bx)
        du,dv=metres(s["theirs_direction"][n])
        target=(0. if abs(ky_line)<.01 else -2.4 if ky_line>0 else 2.4)
        # The result of the shot is distinct from the direction immediately after contact.
        goal=False
        for j in range(t+1,min(len(rows),t+36)):
            z=rows[j]["state"]
            if z["score"]!=s["score"]:
                goal=z["score"][1]>s["score"][1];break
            if z["mode"]!="normal" or z["possession"][0]==0 or any(t<e["tick"]<=j for e in shots):break
        result.append(dict(seed=g["seed"],tick=t,goal=goal,y=terminal,away=target,
            x=[by/15,ky/4,ky_line/5,dv,kv,by*abs(by)/150,ky_line*abs(ky_line)/25,dv*by/10]))
    return result


def errors(rows,learned):
    y=np.array([r["y"] for r in rows]);a=np.array([r["away"] for r in rows])
    return dict(n=len(rows),centre_mae=float(np.mean(abs(y))),far_corner_mae=float(np.mean(abs(y-a))),
        learned_mae=float(np.mean(abs(y-learned))),far_corner_side=int(sum(y*a>0)),
        learned_side=int(sum(y*learned>0)))


if __name__=="__main__":
    data={}
    for stage in GROUPS:
        ps=sorted(source(stage).glob("match-*.json"));assert len(ps)==20
        with ProcessPoolExecutor(max_workers=2) as pool:
            data[stage]=[r for batch in pool.map(read,[(stage,p) for p in ps]) for r in batch]
    # Restrict the horizontal target to the actual mouth of the goal for this question.
    sets={s:[r for r in rs if abs(r["y"])<=3.66] for s,rs in data.items()}
    tr=sum((sets[k] for k in GROUPS[:3]),[]);test=sum((sets[k] for k in GROUPS[3:]),[])
    assert not {r["seed"] for r in tr}&{r["seed"] for r in test}
    arr=lambda rows:np.clip(np.array([r["x"] for r in rows]),-5,5)
    x=arr(tr);y=np.array([r["y"] for r in tr])
    weights=np.linalg.solve(x.T@x+15*np.eye(x.shape[1]),x.T@y)
    pred=(arr(test)@weights).clip(-3.66,3.66)
    is_goal=np.array([r["goal"] for r in test],bool)
    out=dict(method="Use native opponent shots in normal play. Estimate the horizontal crossing from ball position and velocity one step after contact; include directions inside the posts. Forecast before contact using the centre, opposite side from the keeper's line, or a ridge fit on 60 distinct earlier matches. Evaluate on 60 other matches. Horizontal projection does not account for height or later deflections.",training=len(tr),all=errors(test,pred),goal=errors([r for r in test if r["goal"]],pred[is_goal]),weights=weights.tolist())
    save(OUT/"shot-side-audit.json",out);print(out)
