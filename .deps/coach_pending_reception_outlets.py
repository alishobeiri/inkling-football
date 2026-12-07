"""Coach and independently score Inkling's choice when two kick requests compete."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from time import monotonic,sleep
import sys

from dotenv import load_dotenv
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from confirm_outlet_each_reception import OUT as FRESH
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from pending_outlet_read import SYSTEM,offer
from play_crowded_warning import read
from play_outlet_each_reception import OUT as MATCH
from probe_pending_reception_outlets import OUT as STUDY
from sampling_protocol import MENU_SUFFIX

NATIVE=STUDY/"native-aim-comparison"
OUT=STUDY/"coaching"
METRICS=("gf","ga","own_half_loss","outlet","advanced")


def samples(group,keep_games=False):
    root,stage=(MATCH,"screen") if group=="archive" else (FRESH,"fresh")
    values=[];games=[]
    for p in sorted(root.glob(stage+"-*/value/match-*.json")):
        data=read(NATIVE/("aim-"+group)/p.name.replace("match-","seed-"))["records"]
        if not data:continue
        game=load_match(p)
        if keep_games and len(games)<2:games.append(game)
        for r in data:
            text,tag=offer(game["decisions"],r["tick"],"h")
            assert tag==r["tag"] and r["chosen"]=="6"
            arms={k:{m:v[m] for m in METRICS} for k,v in r["arms"].items()}
            values.append(dict(seed=r["seed"],tick=r["tick"],text=text,h=arms["current"],**{"6":arms["read"]}))
    return values,games


def draft():
    from football_loop import coach
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Give Astra and Fable the same archived physical kick counts and paired actual thirty-second outcomes, including the distribution and examples where preserving aim helped, hurt or tied. Neither coach sees the independent replication positions or outcomes. Compare standalone Fable-reviewed tactics with the simple factual wording using actual hosted Inkling button choices on both datasets. Require at least five changes on fresh states, no extra turnovers or goals conceded, at least equal goal difference and a strict turnover or goal difference improvement before a whole-match test."))
    path=OUT/"fable.txt"
    if path.exists():return
    rows,games=samples("archive",True);groups=Counter();examples=[]
    for r in rows:
        a,b=r["h"],r["6"]
        reward=lambda v:v["gf"]-v["ga"]-.25*v["own_half_loss"]+.125*v["advanced"]
        diff=reward(b)-reward(a);kind="better_aim" if diff>0 else "worse_aim" if diff<0 else "tie"
        groups[kind]+=1
        if groups[kind]<=3:examples.append(dict(observation=r["text"],request_loft=a,aim_prior=b))
    evidence=dict(native_kicks=read(MATCH/"screen-pending-kicks.json")["groups"],paired=read(NATIVE/"archive.json"),
                  categories=groups,examples=examples)
    frozen_json(OUT/"evidence.json",evidence)
    task=("Write one standalone instruction of at most 65 words for THIS two-button decision. It occurs when Inkling has "
          "requested a short or long pass whose release is still uncertain. The model now chooses 6 (aim the pending pass "
          "straight upfield) or h (request a new loft while holding its current direction). A previous kick can still execute. "
          "Describe how to compare the likely ground receiver, his space, the lane, and the potential loft receiver. "
          "Use both literal keys. Base advice on the following real counterfactuals. Return only the instruction. "+json.dumps(evidence))
    path.write_text(coach(games,OUT,task).strip()+"\n")
    print("Saved Astra and Fable coaching",flush=True)


def evaluate():
    instructions=(OUT/"fable.txt").read_text().strip()
    assert "6" in instructions and "h" in instructions and len(instructions.split())<190
    updated="You control @, in our half. "+instructions+MENU_SUFFIX
    cache=DecisionCache(CACHE,"",(MATCH/"player/sampler-checkpoint.txt").read_text().strip())
    try:
        for group in ("archive","fresh"):
            timeout=monotonic()+900
            while not (NATIVE/(group+".json")).is_file():
                if monotonic()>timeout:raise TimeoutError("Native paired buttons are still missing")
                sleep(3)
            rows,_=samples(group)
            def sample(r):
                return {k:cache.choose(r["text"],v) for k,v in (("factual",SYSTEM),("coached",updated))}
            with ThreadPoolExecutor(4) as pool:decisions=list(pool.map(sample,rows))
            arms={a:Counter() for a in ("original","factual","coached")}
            changes=0;switched=0
            for r,d in zip(rows,decisions,strict=True):
                assert set(d.values())<={"h","6"}
                changes+=d["factual"]!=d["coached"];switched+=d["coached"]=="6"
                for name,k in dict(d,original="h").items():arms[name].update(r[k])
            def improves(a,b):
                delta=(b["gf"]-b["ga"])-(a["gf"]-a["ga"])
                return delta>=0 and b["ga"]<=a["ga"] and b["own_half_loss"]<=a["own_half_loss"] and (
                    delta>0 or b["own_half_loss"]<a["own_half_loss"])
            passed=switched>=5 and changes>=5 and improves(arms["original"],arms["coached"]) and improves(arms["factual"],arms["coached"])
            report=dict(n=len(rows),changed_from_factual=changes,selected_aim=switched,totals=arms,passed=bool(passed))
            save(OUT/(group+".json"),report);print(group,report,flush=True)
    finally:cache.db.close()


if __name__=="__main__":
    if "--draft" in sys.argv:draft()
    else:evaluate()
