"""Fit a pre-touch warning on separate Hard games and measure both lead time and false alarms."""
from concurrent.futures import ProcessPoolExecutor
from math import dist, hypot
from pathlib import Path

from compare_clean_defenses import frozen_json
from first_time_regain_outlet import approach
from hard_evals import check, identity, read, signature, verified_game
from hard_regain_evals import fixtures_events
from learn_interceptions_during_opponent_passes import fit
from match_store import save
from receiver_interception_risk import estimate
from score_regain_approach_warning import PARENT
from short_pass_projection import projected
from shot_preparation import metres


OUT = PARENT/"learned-approach-warning"


def inputs(s):
    side,owner = s["possession"]
    n = s["active"]
    if not n or side==0 or s["ball"][0]>=0 or s["mode"]!="normal":
        return
    ball = metres(s["ball"])
    here = metres(s["ours"][n])
    if dist(here,ball)>8 or s["ball"][2]>2.5:
        return
    rival = owner if side==1 else min((j for j,on in enumerate(s["theirs_active"]) if on),
                                      key=lambda j:dist(metres(s["theirs"][j]),ball))
    v = metres(s["ball_direction"] if side<0 else s["theirs_direction"][rival])
    x = [int(side<0), s["ball"][2], s["ball_direction"][2], hypot(*v), ball[0], abs(ball[1]),
         int("sprint" in s["sticky"]), hypot(*metres(s["ours_direction"][n]))]
    for t in (0,2,4):
        point = (ball[0]+t*v[0],ball[1]+t*v[1])
        player, other = projected(s,"ours",n,t),projected(s,"theirs",rival,t)
        x.extend((dist(point,player),dist(point,other),dist(player,other)))
    return x


def examples(path):
    g = verified_game(path.parent,int(path.stem[6:]))
    rs = g["decisions"]
    goals = {e["tick"]:e for e in fixtures_events(g)["regains"] if e["phase"]=="scoreless"}
    items = []
    for t,row in enumerate(rs[:-83]):
        s = row["state"]
        if s["score"] != [0,0]:
            break
        baseline = approach(rs,t) is not None
        x = inputs(s)
        if x is None and not baseline:
            continue
        target = None
        for j in range(t+1,t+5):
            z = rs[j]["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"] or z["active"]!=s["active"]:
                break
            if j in goals:
                target = j
                break
            if z["possession"][0]==0:
                break
        items.append(dict(tick=t,x=x,correct=target is not None,target=target,baseline=baseline))
    eligible = {t for t in goals if 4<=t<=len(rs)-83}
    return dict(seed=g["seed"],items=items,eligible=eligible,instant={t for t in eligible if goals[t]["lost"]==t+1})


def score(games, cut):
    alerts = hits = covered = instant = early_hits = 0
    for g in games:
        targets = set()
        previous = -5
        for r in g["items"]:
            if r["tick"]-previous<5:
                continue
            if not (r["baseline"] if cut is None else r["chance"]>=cut):
                continue
            previous = r["tick"]
            alerts += 1
            if r["correct"]:
                targets.add(r["target"])
                hits += 1
                early_hits += r["target"]-previous>=2
        covered += len(g["eligible"] & targets)
        instant += len(g["instant"] & targets)
    return dict(alerts=alerts,hits=hits,precision=hits/alerts if alerts else 0.,covered=covered,
                immediate_covered=instant,lead_at_least_02s=early_hits)


def main():
    study = PARENT.parents[1]
    source = read(study/"learned-goalward-exits/design.json")["fixtures"]
    groups = dict(train=source["train"][:80], tune=source["train"][80:],
                  public=[m["trace"] for m in read(PARENT/"public.json")], archived=source["held"])
    paths = [Path(f) for files in groups.values() for f in files]
    check(len({p.stem for p in paths})==len(paths)==200,"Training and diagnostic match seeds overlap")
    check(all(identity(d)==identity(study/"players/current") for d in {p.parent for p in paths}),"Different player profile")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(fixtures=groups,evaluator=signature(Path(__file__)),
        method="Use only observations available before the ball is recovered. Fit a regularized logistic model "
        "on 80 games, tune the cutoff on 20 other games to maximize correctly forecast regains at least 0.2 s "
        "ahead under the original alert budget. Freeze the cutoff before scoring the 40 public and 60 archived "
        "matches. On each require higher precision, strictly more such early warnings and at least as many "
        "one-tick losses covered, while staying within 110 percent of the original notification count."))
    reports = {}
    with ProcessPoolExecutor(2) as pool:
        for name,files in groups.items():
            games = list(pool.map(examples,map(Path,files)))
            if name=="train":
                model = fit([r for g in games for r in g["items"] if r["x"] is not None])
                continue
            for g in games:
                for r in g["items"]:
                    r["chance"] = estimate(r["x"],model) if r["x"] is not None else -1
            a = score(games,None)
            if name=="tune":
                candidates = [(cut/100,score(games,cut/100)) for cut in range(1,101)]
                within = [(cut,m) for cut,m in candidates if m["alerts"]<=a["alerts"]]
                model["cut"] = max(within,key=lambda item:(item[1]["lead_at_least_02s"],item[1]["precision"]))[0]
                frozen_json(OUT/"model.json",model)
            else:
                expected = read(PARENT/"approach-warning/results.json")["sets"][name]
                check(all(a[k]==expected[k] for k in ("hits","alerts","covered","immediate_covered")),
                      "Reference approach warnings differ from the full scorecard")
            b = score(games,model["cut"])
            passed = (b["precision"]>a["precision"] and b["lead_at_least_02s"]>a["lead_at_least_02s"]
                      and b["immediate_covered"]>=a["immediate_covered"] and b["alerts"]<=1.1*a["alerts"])
            reports[name] = dict(original=a,learned=b,passed=passed)
            save(OUT/"results.json",reports)
            print(name,reports[name],flush=True)
    save(OUT/"decision.json",dict(advance=all(reports[k]["passed"] for k in ("public","archived"))))


if __name__=="__main__":
    main()
