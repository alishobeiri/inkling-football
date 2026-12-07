"""Estimate the opposing carrier's next physical play from the defender's current observation."""
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import log
from pathlib import Path
from time import sleep

from compare_clean_defenses import frozen_json
from defend_the_ball_carrier_at_the_box import opening
from hard_evals import check, read, signature, verified_game
from learn_interceptions_during_opponent_passes import fit
from match_store import save
from receiver_interception_risk import estimate
from replay_box_entry_choices import fixtures
from shot_preparation import facts
from trace_kicks_for_the_second_defender import OUT as KICKS


OUT=KICKS/"shot-or-pass"
WINDOW=12
LABELS=("other","pass","shot")


def play_label(rows,t,kicks,times):
    start=rows[t]["state"]
    carrier=start["possession"][1]
    stop=next((i for i in range(t+1,t+WINDOW) if rows[i]["state"]["score"]!=start["score"] or
               rows[i]["state"]["mode"]!="normal" or rows[i]["state"]["possession"] not in ([-1,-1],[1,carrier])),t+WINDOW)
    idx=bisect_left(times,t)
    if idx<len(kicks) and kicks[idx]["tick"]<stop:
        e=kicks[idx]
        if e["team"]==1 and e["shirt"]==carrier:
            if e["action"]==8:
                return "shot",e["tick"]
            if e["action"] in (4,5,6):
                return "pass",e["tick"]
    return "other",None


def depth_index(x):
    return sum(x[1]>cut for cut in (12,20,30))


def extract(job):
    group,p=job
    source=KICKS/group/p.name
    dest=OUT/group/p.name
    hashes=[signature(source),signature(p)]
    if dest.is_file():
        packet=read(dest)
        check(packet["sources"]==hashes,"Different pre-kick source")
        return packet["events"]
    game=verified_game(p.parent,int(p.stem[6:]))
    rows=game["decisions"]
    trace=read(source)
    check(trace["seed"]==game["seed"] and trace["source"]==hashes[1],"Different contact source")
    kicks=trace["kicks"]
    times=[e["tick"] for e in kicks]
    memory={}
    events=[]
    for t,row in enumerate(rows[:len(rows)-WINDOW+1]):
        s=row["state"]
        if s["score"][1]:
            break
        entry=opening(memory,t,s)
        if t%5 and not entry:
            continue
        x=facts(rows,t)
        if x is None:
            continue
        label,kick=play_label(rows,t,kicks,times)
        events.append(dict(seed=game["seed"],tick=t,x=x,label=label,kick=kick,entry=entry,grid=t%5==0))
    save(dest,dict(sources=hashes,events=events))
    return events


def proportions(rows):
    c=Counter(r["label"] for r in rows)
    return [(c[k]+1)/(len(rows)+len(LABELS)) for k in LABELS]


def train(rows):
    baseline=[proportions([r for r in rows if depth_index(r["x"])==i]) for i in range(4)]
    def train_binary(examples,positive):
        return fit([dict(x=r["x"],correct=positive(r["label"])) for r in examples])
    release=train_binary(rows,lambda y:y!="other")
    shot=train_binary([r for r in rows if r["label"]!="other"],lambda y:y=="shot")
    return dict(depth=baseline,release=release,shot=shot)


def predict(x,model):
    release=estimate(x,model["release"])
    shot=release*estimate(x,model["shot"])
    return [1-release,release-shot,shot]


def summarize(rows,model):
    c=Counter(r["label"] for r in rows)
    result=dict(opportunities=len(rows),observed=c,distinct_physical_shots=len({(r["seed"],r["kick"]) for r in rows if r["label"]=="shot"}))
    for method in ("distance","forecast"):
        losses=[]
        briers=[]
        expected=[0.,0.,0.]
        for r in rows:
            y=LABELS.index(r["label"])
            p=model["depth"][depth_index(r["x"])] if method=="distance" else predict(r["x"],model)
            losses.append(-log(max(1e-9,p[y])))
            briers.append(sum((v-int(k==y))**2 for k,v in enumerate(p)))
            for i,v in enumerate(p):
                expected[i]+=v
        result[method]=dict(log_loss=sum(losses)/len(rows),brier=sum(briers)/len(rows),expected=dict(zip(LABELS,expected)))
    return result


def main():
    OUT.mkdir(exist_ok=True)
    groups=fixtures()
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),kick_design=signature(KICKS/"design.json"),
        features=signature(Path(facts.__code__.co_filename)),window=WINDOW,method="On every fifth retained observation, "
        "predict a deliberate shot, pass or other outcome by the current opponent within 1.2 seconds. End the link "
        "at another player's control, another deliberate kick, a score or a stoppage. Train on 80 fixtures. "
        "Compare against smoothed frequencies in four goal-line distance bands fitted on the same 80. Examine "
        "20 tuning, 40 public and 60 separate fixtures. Also score every evaluable box-entry alert even when it "
        "falls between sampled ticks. Use in coaching only when log loss and multiclass Brier improve on both "
        "public and separate fixture groups at ordinary samples and box-entry decisions."))
    with ProcessPoolExecutor(2) as pool:
        for group in ("train","tune","public","archived"):
            (OUT/group).mkdir(exist_ok=True)
            paths=list(groups[group])
            events=[]
            while paths:
                ready=[p for p in paths if (KICKS/group/p.name).is_file()]
                if not ready:
                    sleep(3)
                    continue
                events.extend(e for game in pool.map(extract,[(group,p) for p in ready]) for e in game)
                paths=[p for p in paths if p not in ready]
            events.sort(key=lambda r:(r["seed"],r["tick"]))
            ordinary=[e for e in events if e["grid"]]
            if group=="train":
                model=train(ordinary)
                frozen_json(OUT/"model.json",model)
            report={key:summarize(z,model) for key,z in (("ordinary",ordinary),("box entry",[e for e in events if e["entry"]]))}
            passed=all(r["forecast"][k]<r["distance"][k] for r in report.values() for k in ("log_loss","brier"))
            save(OUT/(group+"-result.json"),dict(groups=report,passed=passed))
            print(group,[(k,v["opportunities"],v["observed"],round(v["distance"]["brier"],3),
                          round(v["forecast"]["brier"],3)) for k,v in report.items()],passed,flush=True)


if __name__=="__main__":
    main()
