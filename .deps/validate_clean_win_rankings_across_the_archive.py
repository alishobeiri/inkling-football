"""Check if a frozen state value ranks eventual clean wins across distinct earlier Hard kickoffs."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from check_clean_win_value_on_other_policies import OUT as PREVIOUS
from compare_clean_defenses import frozen_json
from hard_evals import HARD,TRIALS,check,first_difference,read,signature,verified_game
from learn_clean_win_value_from_the_next_scoreboard import OUT as MODEL,at
from match_store import save
from qualify_inkling import ROOT


OUT=MODEL/"separate-development-archive"
PROTECTED=("fresh","reliability","confirm","held","qualif","test","valid","holdout")


def pairs():
    forbidden={int(Path(p).stem[6:]) for series in read(MODEL/"design.json")["groups"].values() for p in series}
    forbidden.update(int(Path(a).stem[6:]) for a,b in read(PREVIOUS/"design.json")["sources"])
    for f in TRIALS.glob("*/design.json"):
        plan=read(f)
        forbidden.update(s for phase in ("confirmation","reliability") for block in plan.get(phase,[]) for s in block)
    archive=ROOT/"runs/hard-development"
    stages=defaultdict(lambda:defaultdict(list))
    for proof in sorted(archive.rglob("verified-decisions.json")):
        parts=proof.relative_to(archive).parts
        if any(p.startswith(PROTECTED) for p in parts) or not any(
                p in ("screen","development","training","train") or p.startswith("screen-") for p in parts):
            continue
        settings=proof.with_name("settings.json")
        if not settings.is_file():
            continue
        cfg=read(settings)
        if (cfg.get("scenario"),cfg.get("view"),cfg.get("interval"))!=(HARD,12,1):
            continue
        for row in read(proof):
            seed=row["seed"]
            if seed not in forbidden and row["verified_decisions"]==3001:
                path=proof.with_name(f"match-{seed}.json")
                if path.is_file():
                    stages[proof.parent.parent][seed].append(str(path.relative_to(ROOT)))
    candidates=defaultdict(list)
    for stage in stages.values():
        for seed,paths in stage.items():
            candidates[seed].extend(combinations(sorted(paths),2))
    def key(pair):
        return sha256(("fixed clean-win pair/"+"|".join(pair)).encode()).digest()
    return [list(min(choices,key=key)) for seed,choices in sorted(candidates.items()) if choices]


def inspect(paths):
    pa,pb=(ROOT/p for p in paths)
    seed=int(pa.stem[6:])
    check(pa.stem==pb.stem,"Different kickoffs")
    a,b=(verified_game(p.parent,seed) for p in (pa,pb))
    record=dict(seed=seed)
    try:
        t=first_difference(a,b)
    except ValueError as exc:
        if "Unmatched native state before first changed action" not in str(exc):
            raise
        return dict(record,status="native histories differed before a changed button")
    if t is None:
        return dict(record,status="identical actions")
    if t+150>=len(a["decisions"]):
        return dict(record,status="insufficient follow-up")
    j=t+150
    states=[g["decisions"][j]["state"] for g in (a,b)]
    if states[0]["score"]!=states[1]["score"]:
        return dict(record,status="already different score")
    delta=int(b["score"][0]>b["score"][1]==0)-int(a["score"][0]>a["score"][1]==0)
    if delta==0:
        return dict(record,status="same terminal outcome")
    cfg=read(MODEL/"selection.json")
    def territory(s):
        return 54.4*s["ball"][0]+{0:10,1:-10,-1:0}[s["possession"][0]]
    estimates=[at(g,j,cfg["model"],cfg["horizon"],cfg["strength"]) for g in (a,b)]
    return dict(record,status="eligible",tick=t,score=states[0]["score"],outcome=delta,
                value=estimates[1]-estimates[0],territory=territory(states[1])-territory(states[0]))


def main():
    OUT.mkdir(exist_ok=True)
    selected=pairs()
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),model=signature(MODEL/"selection.json"),
        pairs=selected,method="Use every available distinct earlier Hard kickoff with two fully verified players "
        "under the same explicit development or screening stage. Exclude all 400 prior model fixtures, the "
        "78 fixtures in the previous transfer test and all prospective suite confirmation and reliability seeds. "
        "Choose one policy pair per kickoff by a hash of both paths before reading scores. Confirm that native "
        "states match through the first different action. On matches with the same scoreboard 15 seconds later "
        "but different clean-win outcomes, compare the frozen model's ranking with ball territory plus possession. "
        "Count abstentions and use the same fixtures for both methods. Require at least 20 comparable predictions, "
        "at least 60% correct and more correct than territory to pass this additional check."))
    with ProcessPoolExecutor(2) as pool:
        cases=list(pool.map(inspect,selected))
    counts=Counter(r["status"] for r in cases)
    both=[r for r in cases if r["status"]=="eligible" and min(abs(r["value"]),abs(r["territory"]))>1.e-8]
    good=np.array([[r[k]*r["outcome"]>0 for k in ("value","territory")] for r in both],dtype=float)
    tally=dict(compared=len(both))
    if len(both):
        tally.update(value_correct=int(good[:,0].sum()),territory_correct=int(good[:,1].sum()))
        diffs=good[:,0]-good[:,1]
        rng=np.random.default_rng(130799)
        boot=rng.choice(diffs,size=(5000,len(diffs))).mean(axis=1)
        tally["accuracy_gain_interval"]=np.quantile(boot,[.025,.975]).tolist()
    passed=(len(both)>=20 and tally["value_correct"]>=.6*len(both) and tally["value_correct"]>tally["territory_correct"])
    save(OUT/"result.json",dict(matches=len(cases),counts=counts,ranking=tally,passed=passed,cases=cases))
    print(len(cases),counts,tally,passed,flush=True)


if __name__=="__main__":
    main()
