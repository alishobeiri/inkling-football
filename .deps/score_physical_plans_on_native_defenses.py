"""Compare a physical-control ranking and two controls against native replay outcomes."""
from pathlib import Path
from time import sleep

import numpy as np

from box_entry_read import SYSTEM,observation
from collect_hard_context_examples import OUT as TEACHER
from compare_clean_defenses import frozen_json
from demonstration_scout import weights
from evaluate_inkling import DecisionCache
from hard_demonstration_read import logits,predict
from hard_evals import CACHE,check,read,signature
from learn_which_control_changes_the_run import HOLD,OUT as STUDY,context,duplicates,merge
from match_store import load_match,save
from mirrored_scout import REMAP
from player_context import ACTION_KEYS
from qualify_inkling import ROOT
from replay_box_entry_choices import fixtures
from replay_defensive_footwork_at_box_entry import OUT as NATIVE
from offer_a_different_run_in_the_box import PLAYER
from train_box_entry_footwork import counts


OUT=STUDY/"native-movements"


def policy(game,t,usual,legal,fs,model):
    rows=game["decisions"]
    s=rows[t]["state"]
    oldcfg=read(TEACHER/"model.json")
    scout=fs["demonstration_scout"]
    sp=oldcfg["spatial"]
    old=logits(rows,t,scout,sp,oldcfg)
    x,base,flip,mask=context(s,rows[max(0,t-4):t],weights(scout["path"],scout["sha256"]),weights(sp["path"],sp["sha256"]))
    fresh=np.where(mask,predict(x,base,model),-1000.)
    if flip:
        fresh=fresh[REMAP]
    dup=duplicates(s)
    allowed=[ACTION_KEYS.index(k) for k in legal if k in ACTION_KEYS]
    def pick(scores):
        idx=max(allowed,key=lambda i:scores[i])
        return usual if idx==HOLD and usual in [ACTION_KEYS[i] for i in dup] else ACTION_KEYS[idx]
    return dict(original=usual,previous=pick(old),pooled=pick(merge(old,dup)),learned=pick(fresh))


def main():
    OUT.mkdir(exist_ok=True)
    while not (STUDY/"result.json").is_file():
        sleep(3)
    design=read(STUDY/"design.json")
    forbidden={s for seeds in design["seeds"].values() for s in seeds}
    result=read(STUDY/"result.json")
    mp=STUDY/"physical-actions.npz"
    check(result["model"]==signature(mp),"Wrong physical plan model")
    fs=read(PLAYER/"features.json")
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),model=signature(mp),
        method="Exclude every demonstration, tuning and imitation-test fixture. Grade physical recommendations "
        "on native five-second, first-input counterfactuals from both 40 public and 60 separate Hard games. "
        "Compare the incumbent, original imitation, and pooling its existing output without retraining. "
        "Require fewer conceded on both cohorts with preserved goals scored, secure regains and penalties, "
        "plus superior held-out imitation, before asking hosted Inkling to choose on these menus."))
    groups=fixtures()
    model=weights(str(mp),signature(mp))
    pending={}
    passes=result["qualified"]
    for name in ("public","archived"):
        paths=[p for p in groups[name] if int(p.stem[6:]) not in forbidden]
        cases=[]
        for p in paths:
            data=read(NATIVE/name/p.name)
            check(data["source"]==signature(p),"Different recorded position")
            if not data["events"]:
                continue
            g=load_match(p)
            for e in data["events"]:
                t=e["tick"]
                picks=policy(g,t,e["usual"],list(e["arms"]),fs,model)
                cases.append(dict(seed=g["seed"],tick=t,usual=e["usual"],outcomes=e["arms"],picks=picks,
                                  state=g["decisions"][t]["state"]))
        grades={k:counts(cases,[r["picks"][k] for r in cases]) for k in ("original","previous","pooled","learned")}
        a,b=grades["original"],grades["learned"]
        passes &= b["ga"]<a["ga"] and b["gf"]>=a["gf"] and b["regains"]>=a["regains"] and b["penalties"]<=a["penalties"]
        pending[name]=cases
        save(OUT/(name+".json"),dict(matches=len(paths),excluded=len(groups[name])-len(paths),totals=grades,
            choices=[dict(seed=r["seed"],tick=r["tick"],picks=r["picks"]) for r in cases]))
        print(name,len(paths),grades,flush=True)
    if passes:
        cache=DecisionCache(CACHE,SYSTEM,(PLAYER/"sampler-checkpoint.txt").read_text().strip())
        try:
            for name,cases in pending.items():
                picks=[]
                for r in cases:
                    u,alt=r["usual"],r["picks"]["learned"]
                    k=u if u==alt else cache.choose(observation(r["state"],(u,alt),fs["defend_wide_delivery"]["approach_model"]))
                    check(k in (u,alt),"Unknown live button")
                    picks.append(k)
                a=counts(cases,[r["usual"] for r in cases])
                b=counts(cases,picks)
                passes &= b["ga"]<a["ga"] and b["gf"]>=a["gf"] and b["regains"]>=a["regains"] and b["penalties"]<=a["penalties"]
                save(OUT/(name+"-inkling.json"),dict(current=a,hosted=b,picks=picks))
        finally:
            cache.db.close()
    save(OUT/"decision.json",dict(advance_to_full_matches=bool(passes)))


if __name__=="__main__":
    main()
