"""Compare whole-pitch turnover rates and football results within real pairs on the same seeds."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from audit_last_control import losses
from calibrate_defensive_pass_power import OUT as POWER
from match_store import load_match,save
from possession_endings import endings,rates
from replay_scoring_regains import LATEST
from test_archived_tactics_together import OUT as LEAGUE
from test_exposed_recovery import OUT as FIRST
from test_moving_offside import OUT as OFFSIDE
from test_outlet_windup import OUT as WIND
from test_wing_cutback import OUT as WING


def measure(path):
    g=load_match(path)
    c=endings(g)
    assert g["finished"] and len(g["decisions"])==3001
    assert c["giveaways"]+c["after_shot"]==sum(1 for _ in losses(g))
    return dict(seed=g["seed"],counts=c,gf=g["score"][0],ga=g["score"][1])


def delta(a,b):
    return dict(goals_for=a["gf"]-b["gf"],goals_against=a["ga"]-b["ga"],
                clean_wins=int(a["gf"]>0 and a["ga"]==0)-int(b["gf"]>0 and b["ga"]==0),
                wins=int(a["gf"]>a["ga"])-int(b["gf"]>b["ga"]))


if __name__=="__main__":
    series={"first touch":(FIRST,"field"),"coached first touch":(FIRST/"coach-review","coached"),
            "fleeting first touch":(FIRST/"fleeting-control","warn"),"cutback":(WING,"cutback"),
            "release offside":(OFFSIDE,"forecast"),"contact wording":(OFFSIDE/"contact-first","forecast"),
            "hold direction":(WIND,"hold"),"direction decisions":(WIND/"direction-decisions","hold")}
    # These first six regular groups plus the 84 previously played with the same frozen player form the 204-game audit.
    directories=[LATEST,LEAGUE/"development/offside",LEAGUE/"confirmation/offside"]
    paths={p for d in directories for p in d.glob("match-*.json")}
    paired=[]
    base_paths=list(paths)
    for index,(label,(folder,m)) in enumerate(series.items()):
        d=folder/"development"
        fixtures=sorted((d/m).glob("match-*.json"))
        assert len(fixtures)==20
        for p in fixtures:
            b=d/"regular"/p.name
            paired.append((label,p,b))
            paths.update((p,b))
            if index<6:
                base_paths.append(b)
    assert len({p.name for p in base_paths})==len(base_paths)==204
    assert len({p.name for _,p,_ in paired})==len(paired)
    ordered=sorted(paths)
    with ProcessPoolExecutor(max_workers=3) as pool:
        cache=dict(zip(ordered,pool.map(measure,ordered)))
    total=Counter()
    for p in base_paths:
        total.update(cache[p]["counts"])
    comparisons=[]
    tied=0
    for label,p,b in paired:
        new,old=cache[p],cache[b]
        a,c=new["counts"],old["counts"]
        cross=a["giveaways"]*c["possessions"]-c["giveaways"]*a["possessions"]
        if cross==0:
            tied+=1
            continue
        low,high=(new,old) if cross<0 else (old,new)
        comparisons.append(dict(seed=low["seed"],trial=label,**delta(low,high)))
    rng=np.random.default_rng(19067)
    indices=rng.integers(0,len(comparisons),(3000,len(comparisons)))
    result={}
    for key in ("goals_for","goals_against","clean_wins","wins"):
        x=np.asarray([r[key] for r in comparisons])
        result[key]=dict(sum=int(x.sum()),mean=float(x.mean()),lower=int((x<0).sum()),higher=int((x>0).sum()),
                         equal=int((x==0).sum()),match_bootstrap_95pct=np.quantile(x[indices].mean(1),[.025,.975]).tolist())
    save(POWER/"possession-and-results.json",dict(baseline_games=204,baseline_counts=total,per_100=rates(total),
         matches_compared=len(paired),tied_rates=tied,different_rates=len(comparisons),lower_rate_player=result,
         method="For two completed games with different prompts and identical opponent seed, orient the pair "
         "by fewer open-play non-shot giveaways per 100 open-play possessions. Report outcomes of the lower "
         "rate arm minus the other arm. Count tied rates separately. Group by full match for uncertainty. "
         "The tactic also changes other actions and produces the possession and score outcomes together; "
         "these comparisons are descriptive. Stoppages end spells separately. A shot classification means "
         "the last carrier requested a shot within 1.2 s of the last controlled tick.",pairs=comparisons))
    print("baseline",total,rates(total),"paired",len(paired),tied,result,flush=True)
