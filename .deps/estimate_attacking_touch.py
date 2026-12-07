"""Estimate scoring after a controlled box approach using distance, body motion and defensive cover."""
from concurrent.futures import ProcessPoolExecutor
from math import dist, hypot
import json
import numpy as np

from compare_clean_defenses import frozen_json
from find_scoreless_square_passes import OUT as SQUARE, goal_angle, clearance
from fit_first_touch_danger import fit
from match_store import load_match, save
from play_first_touch_context import GROUPS, CONFIRM, OUT as PRIOR, source
from qualify_inkling import file_hash
from short_pass_projection import projected
from test_contact_refresh import LEDGER

OUT=SQUARE/"attacking-touch-value"


def geometry(state,n,lead_ticks=0):
    mx,my=projected(state,"ours",n,lead_ticks)
    nx,ny=projected(state,"ours",n,lead_ticks+1)
    dx,dy=nx-mx,ny-my
    depth=54.4-mx;distance=max(.1,hypot(depth,my));angle=goal_angle((mx,my))
    direction=(depth/distance,-my/distance)
    outfield=[projected(state,"theirs",j,lead_ticks) for j,on in enumerate(state["theirs_active"]) if on and j]
    gap=min(dist((mx,my),p) for p in outfield)
    keeper=projected(state,"theirs",0,lead_ticks)
    gap_keeper=dist((mx,my),keeper)
    screen=clearance((mx,my),(54.4,0),outfield)
    offset=abs((keeper[0]-mx)*direction[1]-(keeper[1]-my)*direction[0])
    across=abs(dx*direction[1]-dy*direction[0])
    toward=dx*direction[0]+dy*direction[1]
    role=state["ours_roles"][n]
    return [distance/25,abs(my)/20,angle,angle**2,depth/25,min(screen,8)/5,min(gap,10)/6,
            min(gap_keeper,24)/12,(54.4-keeper[0])/9,min(offset,6)/4,min(2,across),toward,hypot(dx,dy),
            min(gap,8)*angle,angle*min(screen,6),toward*angle,float(role in (8,9))]


def extract(path):
    game=load_match(path);rows=game["decisions"];out=[];last=-30;prior=None
    for i,row in enumerate(rows[:-90]):
        s=row["state"];n=s["active"];own=s["mode"]=="normal" and s["possession"]==[0,n] and n>0
        if not own:
            prior=None
            continue
        new=n!=prior
        prior=n
        if s["ball"][0]<.40 or i-last<8 or not new and i-last<28:
            continue
        last=i
        target=int(rows[i+90]["state"]["score"][0]>s["score"][0])
        out.append((geometry(s,n),target))
    return out


def prediction(model,x):
    v=np.asarray(x,dtype=float)
    z=np.clip((v-model["mean"])/model["scale"],-3,3)
    return 1/(1+np.exp(-np.clip(z@model["weights"]+model["bias"],-30,30)))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    archived=json.loads((SQUARE/"independent/design.json").read_text())["groups"]
    excluded={s for seeds in archived.values() for s in seeds}
    cutoff=min(excluded)
    old_source=source("usual")
    sha=file_hash(old_source/"features.json")
    candidates={}
    for verified in sorted(LEDGER.rglob("verified-decisions.json")):
        d=verified.parent;f=d/"features.json"
        if not f.is_file() or file_hash(f)!=sha:continue
        if json.loads((d/"settings.json").read_text())["scenario"]!="11_vs_11_hard_stochastic":continue
        for r in json.loads(verified.read_text()):
            if r["seed"]<cutoff and r["verified_decisions"]==3001:
                candidates.setdefault(r["seed"],d/f"match-{r['seed']}.json")
    held=[PRIOR/group/"coached"/f"match-{s}.json" for group,ss in {**GROUPS,**CONFIRM}.items() for s in ss]
    assert len(candidates)>=120 and len(held)==80
    frozen_json(OUT/"design.json",dict(train=sorted(candidates),evaluate=[p.name for p in held],
        method="Predict a goal for us within nine seconds after an outfielder controls in the final 30% of the pitch (x at least 0.40). All labels include subsequent play and restarts. Sample actual controls at least eight ticks apart on a new shirt, or every 28 ticks in extended possession. Train fixed-penalty logistic regressions on earlier distinct hard matches: distance/angle only versus additional player movement, keeper's line and defenders in the shooting lane. Evaluate both on eighty distinct recent fixtures. Report probability error and paired uncertainty resampling whole games. This is observational scoring probability given control, not pass completion or causal pass value."))
    with ProcessPoolExecutor(3) as pool:
        train=[r for batch in pool.map(extract,[candidates[k] for k in sorted(candidates)]) for r in batch]
        heldout=list(pool.map(extract,held))
    heads={"angle":fit([(x[:5],y) for x,y in train]),"body_and_defenders":fit(train)}
    rate=np.mean([y for x,y in train])
    per_game=[]
    p=[];labels=[]
    for rows in heldout:
        if not rows:continue
        X=np.asarray([x for x,y in rows]);y=np.asarray([v for x,v in rows]);labels.extend(y)
        probs=np.column_stack([np.full(len(y),rate),prediction(heads["angle"],X[:,:5]),prediction(heads["body_and_defenders"],X)])
        err=(probs-y[:,None])**2
        per_game.append([float(err[:,2].sum()-err[:,1].sum()),len(y)])
        p.extend(probs.tolist())
    p=np.asarray(p);labels=np.asarray(labels)
    brier=np.mean((p-labels[:,None])**2,axis=0)
    cluster=np.asarray(per_game)
    draws=cluster[np.random.default_rng(53083).integers(0,len(cluster),size=(4000,len(cluster)))].sum(axis=1)
    interval=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist()
    report=dict(train_fixtures=len(candidates),train_touches=len(train),held_fixtures=len(held),held_touches=len(labels),
                held_scoring_windows=int(labels.sum()),brier=dict(zip(("constant","angle","body_and_defenders"),brier.tolist())),
                clustered_brier_difference_interval=interval,reliably_improves=bool(interval[1]<0))
    frozen_json(OUT/"models.json",heads)
    save(OUT/"score.json",report)
    print(report,flush=True)


if __name__=="__main__":
    main()
