"""Reproduce goals, then compare marking the receiver against screening his lane on ordinary attacks."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys
import loose_rebound

from audit_attack_origins import origins
from branch_box_approach import CACHE, PARENT, ROOT, SCENARIO, groups
from branch_return_run import collect
from evaluate_inkling import DecisionCache, simulator_slot
from guard_receiver import openings, ranked_targets, situation
from match_store import load_match, save
from phase_controls import keys_for, native_controls, options
from player_context import messages_at
from sampling_protocol import policy_id

OUT = ROOT/"runs/tinker-imitation/concession-risk/guard-receiver"
FRESH = ROOT/"runs/staged-reliability/medium/20261202T214656769742Z"
SPAN = 120
MODES = ("usual","mark","screen")
LOOSE = OUT.parent/"outward-rebounds"
PLAYERS = OUT/"choose-marker"
COMPETING = PLAYERS/"two-runners"


def marking_points(rows,competing=False):
    points={}
    last=-SPAN
    for i in range(len(rows)-SPAN):
        if i-last<SPAN:
            continue
        options=ranked_targets(rows[i]["state"],range(1,11))
        if competing and options:
            options=[options[0],*(v for v in options[1:] if v["mark"]!=options[0]["mark"])][:2]
            if len(options)<2:
                continue
        if options:
            best=options[0]
            points[i]=dict(best,available=[v["runner"] for v in options])
            last=i
    return points


def probe_points(game,rebounds=False):
    rows = game["decisions"]
    result = {}
    goals=[i for i in range(1,len(rows)) if rows[i]["state"]["score"][1]>rows[i-1]["state"]["score"][1]]
    source={p["goal_tick"]:p["tick"] for p in origins(game)[0] if p["goal_tick"] is not None}
    for goal in goals:
        start=goal-90 if rebounds else max(source.get(goal,goal-90),goal-90)
        for i in reversed(range(max(1,start),min(goal,len(rows)-SPAN))):
            if rebounds and not loose_rebound.release(rows,i):
                continue
            info = (loose_rebound.chase if rebounds else situation)(rows[i]["state"])
            if info:
                result[i] = dict(info,goal=goal)
                break
    return result


def engine(path, stage):
    from football_loop import football,state
    game = load_match(path)
    rows,fs,seed = game["decisions"],game["features"],game["seed"]
    rebounds=stage.startswith("rebound-")
    competing=stage.startswith("competing-")
    players=stage.startswith("players-") or competing
    out=COMPETING if competing else PLAYERS if players else LOOSE if rebounds else OUT
    modes=("usual","first","second") if competing else ("usual","nine","three","any") if players else ("usual","meet","cover") if rebounds else MODES
    read=loose_rebound.chase if rebounds else situation
    find=loose_rebound.openings if rebounds else openings
    points = marking_points(rows,competing) if players else probe_points(game,rebounds) if stage.endswith("goals") else dict(find(rows,SPAN))
    if stage=="competing-example":
        assert seed==11113
        i=423
        options_at_tick=ranked_targets(rows[i]["state"],range(1,11))
        assert [v["runner"] for v in options_at_tick]==[3,10] and options_at_tick[0]["mark"]!=options_at_tick[1]["mark"]
        points={i:dict(options_at_tick[0],available=[3,10])}
    records = []
    if points:
        cp = (path.parent/"sampler-checkpoint.txt").read_text().strip()
        assert cp == (PARENT/"sampler-checkpoint.txt").read_text().strip()
        names,ids,_ = native_controls(*options(fs))
        keys = keys_for(*options(fs))
        db = sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
        @lru_cache(maxsize=8192)
        def choose(sysmsg,observation):
            hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,sysmsg),observation)).fetchone()
            if hit:
                return json.loads(hit[0])["key"]
            print(json.dumps([sysmsg,observation]),flush=True)
            return json.loads(input())
        with simulator_slot():
            env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
                game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
            try:
                raw=env.reset()[0]
                for i,r in enumerate(rows):
                    if i in points:
                        initial=state(raw,12,fs)
                        assert initial==r["state"]
                        snap=env.get_state()
                        outcomes={}
                        tried={}
                        for mode in modes:
                            target=None
                            if competing and mode!="usual":
                                target=points[i]["available"][0 if mode=="first" else 1]
                            elif players and mode!="usual":
                                shirts={"nine":(9,),"three":(7,8,9),"any":range(1,11)}[mode]
                                target=next((n for n in points[i]["available"] if n in shirts),None)
                                if target in tried:
                                    outcomes[mode]=outcomes[tried[target]].copy()
                                    continue
                            if players:
                                tried[target]=mode
                            env.set_state(snap)
                            hist=rows[max(0,i-100):i].copy()
                            s=initial
                            controlled=True
                            phase=True
                            received=box=regained=different=False
                            first=None
                            for j in range(SPAN):
                                hist.append(dict(state=s,frame=i+j))
                                if mode=="usual":
                                    key=rows[i+j]["reply"]
                                else:
                                    cue=None
                                    if controlled and j<10 and s["active"]==initial["active"]:
                                        cue=situation(s,target) if players else read(s)
                                    if cue:
                                        key=cue["mark" if players else mode]
                                    else:
                                        controlled=False
                                        a,b=messages_at(dict(game,decisions=hist),len(hist)-1)
                                        key=choose(a["content"],b["content"])
                                    if not different:
                                        assert s==rows[i+j]["state"]
                                        different=key!=rows[i+j]["reply"]
                                if j==0:
                                    first=key
                                hist[-1].update(reply=key,action=keys[key])
                                raw2,_,done,_=env.step(ids[keys[key]])
                                assert not done
                                s=state(raw2[0],12,fs)
                                if mode=="usual":
                                    assert s==rows[i+j+1]["state"]
                                if phase and s["mode"]=="normal" and s["score"]==initial["score"]:
                                    received|=s["possession"]==[1,points[i]["runner"]]
                                    box|=s["possession"][0]==1 and s["ball"][0]*54.4<=-37.9 and abs(s["ball"][1])*83.6<=20.16
                                    regained|=s["possession"][0]==0
                                    phase=not regained
                                else:
                                    phase=False
                            outcomes[mode]=dict(gf=s["score"][0]-initial["score"][0],ga=s["score"][1]-initial["score"][1],
                                received=received,box=box,regained=regained,changed=different,first=first)
                            if players:
                                outcomes[mode]["target"]=target
                        env.set_state(snap)
                        records.append(dict(seed=seed,tick=i,**points[i],outcomes=outcomes))
                    raw=env.step(ids[r["action"]])[0][0]
                assert state(raw,12,fs)==game["final_state"]
            finally:
                env.close()
                db.close()
    save(out/stage/path.name.replace("match-","seed-"),dict(records=records))


def main(rebounds=False,players=False):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    out=PLAYERS if players else LOOSE if rebounds else OUT
    modes=("usual","nine","three","any") if players else ("usual","meet","cover") if rebounds else MODES
    out.mkdir(exist_ok=True)
    sets=groups()
    paths=dict(goals=sorted(FRESH.glob("match-*.json")),development=sets["train"][:40],reserved=sets["test"])
    if players:
        paths=dict(development=sets["train"][40:80],reserved=sets["test"])
    design=("Probe the last reachable off-ball opportunity in the six reviewed goals. Assess on all eligible "
        "openings, with 12-second separation, in 40 independent development and 60 reserved matches. "
        "Compare normal play, running goal-side of the receiver and screening his passing lane for up to one "
        "second while the same outfielder can help. Resume the original hosted Inkling player. Advance only on "
        "fewer concessions, no fewer goals scored, and no more entries into our box. Repeat on reserved games.")
    if rebounds:
        design=("After a loose ball reverses away from goal in our box, compare intercepting the rebound with "
                "covering the nearest opponent and normal Inkling play. Only use previously visible states. "
                "Take the first eligible opportunity and separate cases by 12 seconds. Select on all eligible "
                "openings in forty games and verify on sixty others. Require fewer concessions, at least as "
                "many goals scored and no more box entries.")
    if players:
        design=("At the first reachable onside runner in each 12-second window, play all policies from the "
                "same state. Track #9 only, the best of #7/#8/#9 or the best of all active outfield opponents. "
                "Rank threats by goal distance, free passing lane, other cover and our defender's distance. "
                "If a policy has no reachable target, play normally. Each mark lasts up to one second. "
                "Advance a wider marking policy only with fewer concessions or strictly fewer box entries, "
                "no increase in either, and no loss of scoring against both usual and #9-only play. "
                "Check independently across sixty matches before a live prompt.")
    save(out/"design.json",dict(groups={k:[p.name for p in v] for k,v in paths.items()},horizon=SPAN,design=design))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    eligible=list(modes[1:])
    try:
        for stage,files in paths.items():
            label=("players-" if players else "rebound-" if rebounds else "")+stage
            rec=collect(files,label,cache,out,__file__)
            totals={}
            for mode in modes:
                count=Counter()
                for case in rec:
                    outcome=case["outcomes"][mode]
                    count.update({k:v for k,v in outcome.items() if k not in ("first","target")},cases=1)
                    if players and outcome.get("target") is not None:
                        count[f"marked_{outcome['target']}"]+=1
                totals[mode]=count
            save(out/(stage+".json"),dict(totals=totals,examples=rec if stage=="goals" else []))
            print(stage,totals,flush=True)
            if stage!="goals":
                base=totals["usual"]
                if players:
                    eligible=[m for m in eligible if m!="nine" and all(totals[m]["ga"]<=c["ga"]
                        and totals[m]["box"]<=c["box"] and totals[m]["gf"]>=c["gf"]
                        and (totals[m]["ga"]<c["ga"] or totals[m]["box"]<c["box"]) for c in (base,totals["nine"]))]
                else:
                    eligible=[m for m in eligible if totals[m]["ga"]<base["ga"] and totals[m]["gf"]>=base["gf"]
                              and totals[m]["box"]<=base["box"]]
                if not eligible:
                    save(out/"decision.json",dict(stopped=stage))
                    return
                eligible=[min(eligible,key=lambda m:(totals[m]["ga"],totals[m]["box"],-totals[m]["gf"]))]
        save(out/"decision.json",dict(selected=eligible[0]))
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main("--rebounds" in sys.argv,"--players" in sys.argv)
