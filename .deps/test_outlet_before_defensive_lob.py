"""Offer a named forward ground pass when a central defender proposes a backward-facing lob."""
from math import dist
from pathlib import Path
import json
import sys
from concurrent.futures import ProcessPoolExecutor

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from compare_interrupted_clearance import OUT as LATEST
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from passing_targets import held_key,receivers
from phase_controls import keys_for
from probe_moving_short_target import engine
from progressive_onside_outlet import supporting_lane
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres
from test_recover_challenged_pass import files as prior_files

OUT = LATEST/"ground-outlet-before-lob"
SYSTEM = ("You control @ and defend the left goal. In front of your own box, turn toward an open teammate "
          "for a ground pass if you have time. A high pass can strike a nearby opponent while you're "
          "turning. Choose one displayed button." + MENU_SUFFIX)


def offer(rows,i,key):
    if key != "h" or i < 1:
        return
    s = rows[i]["state"]
    shirt = s["active"]
    if not shirt or s["possession"] != [0,shirt] or s["mode"] != "normal" or held_key(s) not in ("1","4","7"):
        return
    x,y = metres(s["ball"])
    if x > -10 or abs(y) > 17:
        return
    # Avoid mistaking a repeat button in a continuing wind-up for the original decision.
    for r in reversed(rows[max(0,i-10):i]):
        z = r["state"]
        if z["possession"] != [0,shirt] or z["active"] != shirt or z["score"] != s["score"] or z["mode"] != "normal":
            break
        if r["reply"] in ("p","l","h","s"):
            return
    ball = metres(s["ball"])
    pressure = min(dist(ball,metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)
    if pressure > 6:
        return
    pitch = receivers(s,rows[i-1]["state"])
    routes = [lane for k in "639" if (lane:=supporting_lane(rows,i,k,pitch))]
    if not routes:
        return
    best = max(routes,key=lambda a:min(a["lane"],6)+.5*min(a["space"],8)+.15*a["progress"])
    aim = best["aim"]
    # Quantize distances for the language prompt while saving exact geometry for replay.
    distance = "under 2 m" if pressure < 2 else "2–4 m" if pressure < 4 else "4–6 m"
    text = (f"@ faces back toward our goal. A rival is {distance} away. "
            f"#{best['shirt']} is free on a forward ground lane. "
            f"{aim}=turn toward #{best['shirt']} for the short pass | h=lob now")
    return dict(key=key,aim=aim,target=best["shirt"],lane=best,text=text)


def opening(rows,i,key,event,ask):
    q = offer(rows,i,key)
    assert q and all(v==event[k] for k,v in q.items())
    return ask(SYSTEM,q["text"])


def follow(rows,start,i,key,event,ask):
    aim = event["aim"]
    s = rows[i]["state"]
    initial = rows[start]["state"]
    if rows[start]["reply"] != aim or any(r["state"]["possession"] != initial["possession"]
           or r["state"]["active"] != initial["active"] or r["state"]["score"] != initial["score"]
           or r["state"]["mode"] != "normal" for r in rows[start+1:i+1]):
        return key
    prior = [r["reply"] for r in rows[start+1:i]]
    if "p" in prior:
        if any(a != aim for a in prior[prior.index("p")+1:]) or key == aim:
            return key
        choice = aim
        instruction = f"keep the short pass aimed at #{event['target']} through contact"
    elif i-start <= 3 and all(a == aim for a in prior):
        choice = "p" if held_key(s) == aim else aim
        instruction = (f"play the ground pass to #{event['target']}" if choice == "p"
                       else f"finish turning toward #{event['target']}")
    else:
        return key
    lane = supporting_lane(rows,i,aim,receivers(s,rows[i-1]["state"]))
    if choice == key or not lane or lane["shirt"] != event["target"]:
        return key
    return ask(SYSTEM,f"#{lane['shirt']} is still open upfield. {choice}={instruction} | "
               f"{key}={keys_for(True,True,True)[key].replace('_',' ')}")


def files(stage):
    if stage=="latest":
        return sorted((LATEST/"development/medium/usual").glob("match-*.json"))
    return prior_files(stage)


def scan(path):
    g=load_match(path)
    rows=g["decisions"]
    return [dict(seed=g["seed"],tick=i,**e) for i,r in enumerate(rows[:-130]) if (e:=offer(rows,i,r["reply"]))]


def plan(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="When a defender in the central part of our half is facing backward and proposes a lob with a rival within six metres, offer a forward onside outfielder with a clear, short ground lane. After a turn, recheck that the lane is still open before offering the pass. Compare every opportunity, including successful original lobs. The latest batch supplied examples and is illustrative. Use separate development and confirmation cohorts to assess effects within 13 seconds. Count goals, shots allowed, possession of the first different teammate, and opponent-first touches. Advance if combined independent cases improve teammate completions with no more goals or shots conceded and no fewer goals scored."))
    f = OUT/(stage+"-positions.json")
    if not f.exists():
        with ProcessPoolExecutor(max_workers=3) as pool:
            save(f,[e for result in pool.map(scan,files(stage)) for e in result])
    return json.loads(f.read_text())


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    es = plan(stage)
    seeds = {e["seed"] for e in es}
    paths = [p for p in files(stage) if int(p.stem[6:]) in seeds]
    records = []
    if paths:
        db = DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
        try:
            records = collect(paths,stage,db,OUT,__file__)
        finally:
            db.db.close()
    assert len(records)==len(es)
    counts = {}
    for arm in ("usual","ground"):
        cases = [r["outcomes"][arm] for r in records]
        counts[arm] = dict(changed=sum(a["buttons"][0]!=r["event"]["key"] for a,r in zip(cases,records)),
                           completions=sum(a["first"][0]=="completed" for a in cases),
                           reached_named_shirt=sum(a["first"][0]=="completed" and a["first"][2]==r["event"]["target"]
                               for a,r in zip(cases,records)),
                           opponent_first=sum(a["first"][0]=="opponent" for a in cases),
                           goals_for=sum(a["gf"] for a in cases),goals_against=sum(a["ga"] for a in cases),
                           shots_against=sum(len(a["shots"]) for a in cases))
    save(OUT/(stage+".json"),dict(events=records,counts=counts))
    print(stage,len(records),counts,flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--engine":
        engine(Path(sys.argv[2]),sys.argv[3],opening=opening,follow=follow,output=OUT,variant="ground",measure_defense=True)
    elif sys.argv[1] == "scan":
        for stage in sys.argv[2:]:
            print(stage,len(plan(stage)),flush=True)
    else:
        for stage in sys.argv[1:]:
            run(stage)
