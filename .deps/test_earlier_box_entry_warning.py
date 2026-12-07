"""Compare the timing of the same hosted defensive review from identical native attacks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from box_entry_read import SYSTEM, observation, opening, proposed
from compare_clean_defenses import frozen_json
from evaluate_inkling import DecisionCache, simulator_slot
from finish_ground_outlet_matches import setup
from hard_evals import CACHE, check, read, signature, verified_game
from match_store import save
from play_the_box_entry_comparison import TRIAL
from player_context import ACTION_KEYS
from replay_box_entry_choices import fixtures
from replay_defensive_footwork_at_box_entry import outcome


OUT = TRIAL / "earlier-warning"
WINDOW = 80


def early_opening(memory, t, s):
    # The existing six-tick test uses velocity only to project the ball's location.
    # Scaling that one input lets us change the horizon to fourteen ticks and keep every trigger rule identical.
    side, shirt = s["possession"]
    if side != 1:
        return opening(memory,t,s)
    speeds = s["theirs_direction"].copy()
    speeds[shirt] = [x*14/6 for x in speeds[shirt]]
    return opening(memory,t,dict(s,theirs_direction=speeds))


def windows(rows):
    cues = {"early":set(),"usual_time":set()}
    for name,detect in (("early",early_opening),("usual_time",opening)):
        memory = {}
        cues[name] = {t for t,r in enumerate(rows) if detect(memory,t,r["state"])}
    next_allowed = 0
    for start in sorted(cues["early"]|cues["usual_time"]):
        if start < next_allowed or start+WINDOW > len(rows):
            continue
        first = rows[start]["state"]
        relevant = {}
        for t in range(start,start+WINDOW):
            s = rows[t]["state"]
            if (s["score"] != first["score"] or s["mode"] != "normal" or
                    (s["possession"][0]>=0 and s["possession"]!=first["possession"])):
                break
            for name,indices in cues.items():
                if t in indices:
                    relevant.setdefault(name,t)
        yield start,relevant
        next_allowed = start+WINDOW


def offer_match(path,cache,config):
    seed = int(path.stem[6:])
    game = verified_game(path.parent,seed)
    rows = game["decisions"]
    fs = dict(game["features"],box_entry_read=config)
    events = []
    for t,triggers in windows(rows):
        choices = {}
        for at in set(triggers.values()):
            r = rows[at]
            usual = r["reply"]
            alt = proposed(rows,at,usual,fs) if usual in ACTION_KEYS else usual
            key = usual
            if alt != usual:
                key = cache.choose(observation(r["state"],(usual,alt),fs["defend_wide_delivery"]["approach_model"]))
            check(key in (usual,alt),"Unexpected hosted input")
            choices[at] = dict(tick=at,usual=usual,alternative=alt,key=key)
        events.append(dict(start=t,triggers={k:choices[v] for k,v in triggers.items()}))
    return events


def replay(job):
    from football_loop import state
    group, path, events = job
    dest = OUT/group/path.name
    src = signature(path)
    if dest.exists():
        record = read(dest)
        check(record["source"]==src and record["events"]==events,"Different warning or choices")
        return record
    game = verified_game(path.parent,int(path.stem[6:]))
    rows = game["decisions"]
    states = [r["state"] for r in rows]+[game["final_state"]]
    results = []
    by_start = {e["start"]:e for e in events}
    if events:
        with simulator_slot():
            env,keys,ids = setup(game,path)
            try:
                raw = env.reset()[0]
                for t in range(max(by_start)+1):
                    if t in by_start:
                        check(state(raw,game["view"],game["features"])==states[t],"Different native opening")
                        snap = env.get_state()
                        event = by_start[t]
                        original = tuple(ids[r["action"]] for r in rows[t:t+WINDOW])
                        tapes = {"incumbent":original}
                        for name in ("early","usual_time"):
                            tape = list(original)
                            at = event["triggers"].get(name)
                            if at is not None:
                                tape[at["tick"]-t] = ids[keys[at["key"]]]
                            tapes[name] = tuple(tape)
                        scores = {}
                        for tape in dict.fromkeys(tapes.values()):
                            def simulate():
                                env.set_state(snap)
                                return [state(env.step(k)[0][0],game["view"],game["features"]) for k in tape]
                            future = simulate()
                            exact = states[t+1:t+WINDOW+1] if tape==original else simulate()
                            check(future==exact,"Timed defensive intervention failed native reproduction")
                            scores[tape] = outcome(states[t],future)
                        results.append({k:scores[v] for k,v in tapes.items()})
                        env.set_state(snap)
                    raw = env.step(ids[rows[t]["action"]])[0][0]
            finally:
                env.close()
    record = dict(source=src,seed=game["seed"],events=events,results=results)
    save(dest,record)
    return record


def summarize(records):
    scores = {k:Counter(cases=0,ga=0,gf=0,regains=0,penalties=0) for k in ("incumbent","early","usual_time")}
    coverage = Counter()
    leads = []
    for r in records:
        for e,z in zip(r["events"],r["results"],strict=True):
            triggers = e["triggers"]
            for k,v in triggers.items():
                coverage[k]+=1
                coverage[k+"_changed"]+=int(v["key"]!=v["usual"])
            if len(triggers)==2:
                leads.append(triggers["usual_time"]["tick"]-triggers["early"]["tick"])
            for k,a in z.items():
                scores[k].update(cases=1,ga=int(a["conceded"]),gf=int(a["scored"]),regains=int(a["regain"] is not None),
                                 penalties=int(a["penalty"]))
    early = scores["early"]
    passed = all(early["ga"]<scores[k]["ga"] and early["gf"]>=scores[k]["gf"] and
                 early["penalties"]<=scores[k]["penalties"] for k in ("incumbent","usual_time"))
    return dict(matches=len(records),results=scores,triggers=coverage,lead_ticks=leads,passed=passed)


def main():
    import subprocess
    from qualify_inkling import ROOT
    groups = fixtures()
    OUT.mkdir(exist_ok=True)
    profile = TRIAL/"players/challenger"
    frozen_json(OUT/"design.json",dict(candidate=signature(profile/"features.json"),timing=signature(Path(__file__)),
        context=signature(Path(observation.__code__.co_filename)),method="Change only the carrier projection "
        "in the trigger from 0.6 to 1.4 s. Keep Inkling's prompt, model, alternative and comparison rule fixed. "
        "Include early-only and ordinary-only warnings. Start at the first warning from either clock and allow "
        "each arm one review during that carrier's uninterrupted attack. Grade the same eight seconds from "
        "the common start, with subsequent original inputs. Every counterfactual must repeat in native GRF. "
        "Use nonoverlapping windows. Require fewer concessions, retained goals for and no additional penalties "
        "against both the incumbent and ordinary timing before expanding from 20 tuning to 40 and 60 other games."))
    config = read(profile/"features.json")["box_entry_read"]
    cache = DecisionCache(CACHE,SYSTEM,(profile/"sampler-checkpoint.txt").read_text().strip())
    try:
        for group in ("tune","public","archived"):
            (OUT/group).mkdir(exist_ok=True)
            paths = groups[group]
            with ThreadPoolExecutor(3) as pool:
                offers = list(pool.map(lambda p:offer_match(p,cache,config),paths))
            save(OUT/(group+"-offers.json"),[dict(path=str(p),events=e) for p,e in zip(paths,offers,strict=True)])
            subprocess.run([str(ROOT/".football/bin/python"),__file__,"--replay",group],cwd=ROOT,check=True)
            result = read(OUT/(group+"-result.json"))
            print(group,result,flush=True)
            if not result["passed"]:
                save(OUT/"decision.json",dict(advance=False,stopped_at=group))
                return
        save(OUT/"decision.json",dict(advance=True))
    finally:
        cache.db.close()


if __name__=="__main__":
    import sys
    if sys.argv[1:2]==["--replay"]:
        group = sys.argv[2]
        jobs = [(group,Path(r["path"]),r["events"]) for r in read(OUT/(group+"-offers.json"))]
        with ProcessPoolExecutor(2) as pool:
            records = list(pool.map(replay,jobs))
        save(OUT/(group+"-result.json"),summarize(records))
    else:
        main()
