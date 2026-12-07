"""Test extending the defensive prompt across a short threat and showing a broader attacking shape."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from concession_risk import messages as baseline
from match_shape_context import messages
from match_store import save
from match_analysis import score_totals
from test_concession_briefings import OUT as RISK,briefing,simulate

OUT=RISK/"score-and-shape"
VARIANTS={"risk":(False,False,False),"hold-cover":(False,True,False),
          "look-for-goal":(True,False,False),"both":(True,True,False),"after-conceding":(True,False,True)}


def configure(name):
    initial=json.loads((RISK/"confirmation.json").read_text())
    winner=next(k for k in initial if k!="original")
    game,answer=briefing(winner)
    assert game["features"]==json.loads((RISK/"frozen/features.json").read_text())
    if name!="risk":
        attack,persist,only_after=VARIANTS[name]
        game["features"]["match_shape"]=dict(attack=attack,persist=persist,only_after_conceding=only_after)
    return game,answer


def play(job):
    seed,name=job
    path=OUT/name/f"seed-{seed}.json"
    if path.is_file():return json.loads(path.read_text())["score"]
    game,answer=configure(name)
    score=simulate(seed,game,answer,baseline if name=="risk" else messages,history_steps=6)
    save(path,dict(seed=seed,score=score,frames=3001))
    return score


if __name__=="__main__":
    screen=list(range(6801,6825));holdout=list(range(6825,6873))
    for name in VARIANTS:(OUT/name).mkdir(parents=True,exist_ok=True)
    save(OUT/"design.json",dict(screen=screen,holdout=holdout,variants=VARIANTS,
        comparison="While protecting a clean lead, optionally keep defensive field detail for up to six ticks as risk drops. "
                   "When tied or behind, optionally show full-field attacking options in controlled possessions in the opponent half. "
                   "Compare full-time clean wins, then goals against, wins and goals scored, with real hosted replies."))
    def quality(q):return q["clean_wins"],-q["goals_against"],q["wins"],q["goals_for"]
    variants=list(VARIANTS)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for label,seeds in (("screen",screen),("confirmation",holdout)):
            jobs=[(s,v) for s in seeds for v in variants]
            played=list(pool.map(play,jobs))
            scores={v:[score for (_,k),score in zip(jobs,played) if k==v] for v in variants}
            if "after-conceding" in variants:
                assert all(a==b for a,b in zip(scores["risk"],scores["after-conceding"]) if a[1]==0 or b[1]==0)
            result={k:score_totals(ss) for k,ss in scores.items()}
            save(OUT/f"{label}.json",result);print(label,result,flush=True)
            if label=="screen":
                best=max(variants[1:],key=lambda k:quality(result[k]))
                variants=["risk",best]
    if quality(result[best])>quality(result["risk"]):
        folder=OUT/"frozen";folder.mkdir(exist_ok=True)
        game,_=configure(best)
        save(folder/"features.json",game["features"])
        for name in ("tactics.txt","sampler-checkpoint.txt"):shutil.copyfile(RISK/"frozen"/name,folder/name)
