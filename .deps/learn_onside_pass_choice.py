"""Learn which visible passing situations benefit from the short outlet in native paired trials."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from math import dist
from pathlib import Path
import json
import numpy as np

from compare_clean_defenses import frozen_json
from match_store import load_match,save
from moving_offside import projection
from onside_passing import margin
from passing_targets import held_key
from shot_preparation import metres
from test_progressive_onside_outlet import paths,plan
from trace_progressive_outlets import OUT as MECHANICS
from tactical_context import KEYS

OUT=MECHANICS/"learned-choice"
NAMES=("ball_x","ball_width","nearest_pressure","second_pressure","carrier_speed","ball_distance",
       "short_progress","short_length","lane_width","receiver_space","runner_margin","runner_margin_5",
       "runner_margin_10","outlet_margin","outlet_margin_5","relative_turn","runner_distance","runner_space",
       "receiver_speed","runner_speed","held_sprint","lateral_distance")


def features(s,e):
    n=s["active"];who=e["outlet"]["shirt"];r=e["runner"];o=e["outlet"]
    rivals=[metres(q) for q,on in zip(s["theirs"],s["theirs_active"]) if on]
    me=metres(s["ours"][n]);mate=metres(s["ours"][who]);runner=metres(s["ours"][r])
    gaps=sorted(dist(me,p) for p in rivals)
    h=abs(KEYS.index(held_key(s))-KEYS.index(o["aim"]))
    speed=lambda shirt:dist((0,0),metres(s["ours_direction"][shirt]))
    return [me[0],abs(me[1]),*gaps[:2],speed(n),dist(me,metres(s["ball"])),o["progress"],o["distance"],
            o["lane"],o["space"],margin(s,r),projection(s,r,5),projection(s,r,10),margin(s,who),
            projection(s,who,5),min(h,8-h),dist(me,runner),min(dist(runner,p) for p in rivals),
            speed(who),speed(r),"sprint" in s["sticky"],abs(mate[1]-me[1])]


def extract(job):
    path,events=job;g=load_match(path)
    return [(g["seed"],e["tick"],features(g["decisions"][e["tick"]]["state"],e)) for e in events]


def load(stage):
    es=plan(stage)
    jobs=[(p,[e for e in es if e["seed"]==int(p.stem[6:])]) for p in paths(stage)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        by_id={(s,i):x for group in pool.map(extract,[(p,ev) for p,ev in jobs if ev]) for s,i,x in group}
    ds=json.loads((MECHANICS/(stage+".json")).read_text())["events"]
    x=np.array([by_id[r["seed"],r["tick"]] for r in ds])
    return x,ds


def utility(a):
    return float(a["first"] in ("completed","goal"))-.25*(a["first"]=="offside")


def fit(x,y,penalty):
    mean=x.mean(axis=0);scale=x.std(axis=0).clip(.1)
    x=np.column_stack([np.ones(len(x)),np.clip((x-mean)/scale,-4,4)])
    reg=np.eye(x.shape[1])*penalty*len(x);reg[0,0]=0
    w=np.linalg.solve(x.T@x+reg,x.T@y)
    return dict(mean=mean.tolist(),scale=scale.tolist(),w=w.tolist())


def predict(x,m):
    w=np.asarray(m["w"])
    return w[0]+np.clip((x-m["mean"])/m["scale"],-4,4)@w[1:]


def measure(ds,choose_short):
    c=Counter();value=0.
    for r,short in zip(ds,choose_short,strict=True):
        a=r["outcomes"]["tap_then_aim" if short else "usual"]
        c["short"]+=int(short);c["completed"]+=a["first"]=="completed";c["offside"]+=a["first"]=="offside"
        value+=utility(a)
    return dict(c,utility=value)


def prepare():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Train a regularized regression for the paired difference in passing outcome from the same native state. A completed pass or direct goal is worth one point, a first offside costs 0.25, other outcomes score zero. Inputs are geometry and motion at the decision. Use archive A for fitting with five folds by match for penalty selection. At a predicted gain above zero choose the tapped short pass, otherwise retain the original long pass. Assess against always retaining or always tapping on archive B without tuning. Repeat descriptively on the four current medium cohorts. To use the model in a prompt require better utility than both unconditional choices on archive B, no fewer completions and no more offsides than always tapping there, and at least five choices of each action. Outcomes from diagnostic sequences only; scoring and concessions still require tests with hosted decisions and full matches."))


def main():
    prepare()
    train,ds=load("archive_a");y=np.array([utility(r["outcomes"]["tap_then_aim"])-utility(r["outcomes"]["usual"]) for r in ds])
    folds=np.array([int(sha256(str(r["seed"]).encode()).hexdigest()[:8],16)%5 for r in ds])
    losses=[]
    for penalty in (.03,.1,.3,1,3,10):
        val=np.empty(len(ds))
        for k in range(5):
            m=fit(train[folds!=k],y[folds!=k],penalty);val[folds==k]=predict(train[folds==k],m)
        losses.append((float(((y-val)**2).mean()),penalty))
    _,penalty=min(losses)
    model=fit(train,y,penalty);save(OUT/"model.json",dict(**model,fields=NAMES,penalty=penalty))
    groups={}
    for stage in ("archive_b","development","confirmation","official","test_new"):
        x,rs=load(stage);z=predict(x,model)
        groups[stage]={k:measure(rs,a) for k,a in (("usual",[False]*len(x)),("always_tap",[True]*len(x)),("predicted",z>0))}
    g=groups["archive_b"];r,a=g["predicted"],g["always_tap"]
    passed=(r["utility"]>max(a["utility"],g["usual"]["utility"]) and r["completed"]>=a["completed"] and r["offside"]<=a["offside"]
            and 5<=r["short"]<=a["short"]-5)
    save(OUT/"validation.json",dict(passed=passed,groups=groups,cv_squared_error=losses))
    print(passed,groups["archive_b"],flush=True)


if __name__=="__main__":main()
