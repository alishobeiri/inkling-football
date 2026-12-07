"""Test the frozen state value against the ultimate winner on independently played policy pairs."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import sleep

from compare_clean_defenses import frozen_json
from fit_clean_win_value import STUDY, COMPARED
from hard_evals import check, first_difference,read, signature, verified_game
from learn_clean_win_value_from_the_next_scoreboard import OUT as MODEL, at
from match_store import save
from qualify_inkling import ROOT


OUT = MODEL/"other-paired-policies"


def pairs():
    excluded={Path(p).stem for paths in read(MODEL/"design.json")["groups"].values() for p in paths}
    chosen={}
    for root,arm in ((STUDY/"full-matches","warning"),(STUDY/"opening-tactics/prospective","option"),
                     (COMPARED,"warning")):
        for path in root.glob("screen-*/"+arm+"/match-*.json"):
            if path.stem in excluded:
                continue
            identity=sha256(str(path.relative_to(ROOT)).encode()).digest()
            if path.stem not in chosen or identity<chosen[path.stem][0]:
                chosen[path.stem]=(identity,path.parent.parent/"current"/path.name,path)
    return [(a,b) for _,a,b in sorted(chosen.values(),key=lambda x:x[2].name)]


def main():
    OUT.mkdir(exist_ok=True)
    matches=pairs()
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),model_design=signature(MODEL/"design.json"),
        sources=[[str(a.relative_to(ROOT)),str(b.relative_to(ROOT))] for a,b in matches],
        method="Freeze the state value on its dedicated training and tuning matches. Select earlier paired "
        "Hard games from three policy comparisons, excluding every seed in the 400-game model study and using "
        "at most one pair per kickoff. Compare at a fixed 15 seconds after the first different native action. "
        "On same-score states with different eventual clean-win outcomes, compare the frozen value's ordering "
        "against the simple rule favoring the team further upfield, with ten metres of credit for possession. "
        "Report abstentions. This external check may reject the value as a reward, but never rescues a failure "
        "in its prespecified development or held-out tests."))
    while not (MODEL/"selection.json").exists():
        sleep(4)
    cfg=read(MODEL/"selection.json")
    model,h,strength=(cfg[k] for k in ("model","horizon","strength"))
    counts=Counter()
    cases=[]
    for pa,pb in matches:
        seed=int(pa.stem[6:])
        a,b=(verified_game(p.parent,seed) for p in (pa,pb))
        t=first_difference(a,b)
        counts["matches"]+=1
        if t is None or t+150>=len(a["decisions"]):
            continue
        j=t+150
        s,z=(g["decisions"][j]["state"] for g in (a,b))
        counts["changed_with_followup"]+=1
        if s["score"]!=z["score"]:
            continue
        outcome=int(b["score"][0]>b["score"][1]==0)-int(a["score"][0]>a["score"][1]==0)
        if not outcome:
            continue
        counts["same_score_decisive"]+=1
        def progress(state):
            side=state["possession"][0]
            return state["ball"][0]*54.4+{0:10,1:-10,-1:0}[side]
        changes=dict(value=at(b,j,model,h,strength)-at(a,j,model,h,strength),territory=progress(z)-progress(s))
        for k,v in changes.items():
            if abs(v)>1.e-8:
                counts[k+"_predictions"]+=1
                counts[k+"_correct"]+=int(v*outcome>0)
        if all(abs(v)>1e-8 for v in changes.values()):
            counts["both_predicted"]+=1
            counts["paired_value_correct"]+=int(changes["value"]*outcome>0)
            counts["paired_territory_correct"]+=int(changes["territory"]*outcome>0)
        cases.append(dict(seed=seed,tick=t,score=s["score"],outcome=outcome,estimates=changes))
    passed=(counts["both_predicted"]>=10 and counts["paired_value_correct"]>=.6*counts["both_predicted"] and
            counts["paired_value_correct"]>counts["paired_territory_correct"])
    save(OUT/"result.json",dict(counts=counts,passed=passed,model=signature(MODEL/"selection.json"),cases=cases))
    print(dict(counts),passed,flush=True)


if __name__=="__main__":
    main()
