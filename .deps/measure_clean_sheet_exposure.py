"""Count first goals against per time spent at 0–0 or in front on the paired hard fixtures."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from time import sleep

from confirm_hard_recovery_final import OUT as FINAL
from learn_hard_defensive_examples import OUT
from match_store import load_match, save
from play_crowded_warning import read
from play_hard_defensive_examples import OUT as FIRST
from replicate_hard_recovery import OUT as REPEAT
from review_loft_concessions import origin


def match(path):
    g=load_match(path)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    c=Counter()
    for i,row in enumerate(rows[:-1]):
        us,them=row["state"]["score"]
        if them:
            break
        phase="level" if us==0 else "ahead"
        c[phase+"_ticks"]+=1
        if rows[i+1]["state"]["score"][1]:
            c[phase+"_first_goal"]+=1
            if origin(rows,i+1)["kind"]=="own_half_turnover":
                c[phase+"_after_home_loss"]+=1
            break
    assert c["level_first_goal"]+c["ahead_first_goal"]==int(g["score"][1]>0)
    c.update(matches=1,clean_win=g["score"][0]>0 and g["score"][1]==0,
             scoreless_draw=g["score"]==[0,0])
    return c


def report(folders):
    result={}
    for arm in ("current","factual"):
        paths=[]
        for root,stage in folders:
            for j in (1,2):
                folder=root/f"{stage}-{j}"/arm
                verified=read(folder/"verified-decisions.json")
                assert len(verified)==20 and all(g["verified_decisions"]==3001 for g in verified)
                paths.extend(folder/f"match-{g['seed']}.json" for g in verified)
        assert len({p.name for p in paths})==len(paths)
        with ProcessPoolExecutor(2) as pool:
            counted=sum(pool.map(match,paths),Counter())
        stats=dict(counted)
        for phase in ("level","ahead"):
            stats[phase+"_first_goals_per_90_minutes_at_risk"]=round(
                counted[phase+"_first_goal"]*3000/counted[phase+"_ticks"],3)
        result[arm]=stats
    return result


def main():
    archived=[(FIRST,"first"),(REPEAT,"first"),(REPEAT,"second")]
    old=report(archived)
    save(OUT/"first-goal-by-score-prior.json",old)
    print("Prior",old,flush=True)
    while not (FINAL/"decision.json").is_file():
        sleep(5)
    result=dict(prior=old)
    if read(FINAL/"decision.json")["tested"]:
        result["final"]=report([(FINAL,"new-a"),(FINAL,"new-b")])
    save(OUT/"first-goal-by-score.json",result)


if __name__=="__main__":
    main()
