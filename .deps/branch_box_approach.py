"""Compare native responses to the same attacker approaching the box, then resume Inkling."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import re
from pathlib import Path
import sqlite3
import subprocess
import sys

from audit_running_balls import fixtures as archive
from box_approach import allowed, eligible, opening, release_due, support
from evaluate_inkling import DecisionCache, simulator_slot
from match_store import load_match, save
from phase_controls import keys_for, native_controls, options
from player_context import messages_at
from sampling_protocol import policy_id
from test_restart_flight import CACHE, ROOT, SCENARIO
from verify_switch_pressure import CONFIRM, PARENT

OUT = ROOT/"runs/tinker-imitation/concession-risk/box-approach"
LATEST = ROOT/"runs/staged-reliability/medium/20261202T163421775841Z/paired-switch-only"
HORIZON = 100
MODES = ("usual","keeper","press","slide")


def groups():
    train = archive()[:100]
    test = sorted(CONFIRM.glob("match-*.json")) + sorted(LATEST.glob("match-*.json"))
    assert len(train) == 100 and len(test) == 60 and len({p.name for p in train+test}) == 160
    return dict(train=train,test=test)


def destination(turns,helping,menu,follow=False):
    if follow:
        return OUT/"defender-turn"/"follow-through"
    if menu:
        return OUT/"defender-turn"/"original-menu"
    return OUT/"defender-turn" if turns else OUT/"support" if helping else OUT


def engine(path, group, turns=False, helping=False, menu=False, follow=False):
    from football_loop import football, state
    from carrier_turn import close_duel, kinematics
    from tactical_context import KEYS
    g = load_match(path)
    rows, cfg = g["decisions"], g["features"]
    seed = g["seed"]
    checkpoint = (path.parent/"sampler-checkpoint.txt").read_text().strip()
    assert checkpoint == (PARENT/"sampler-checkpoint.txt").read_text().strip()
    db = sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro", uri=True)

    @lru_cache(maxsize=8192)
    def choose(system, obs):
        q = db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?", (policy_id(checkpoint,system),obs)).fetchone()
        if q:
            return json.loads(q[0])["key"]
        print(json.dumps([system,obs]),flush=True)
        return json.loads(input())

    extended = dict(cfg,pressure={},keeper_rush={})
    name, ids, _ = native_controls(*options(extended))
    actions = keys_for(*options(extended))
    points = {i:c for i in range(len(rows)-HORIZON) if (c:=opening(rows,i)) is not None
              and (not (turns or follow) or close_duel(c))}
    if follow:
        from audit_duel_followthrough import first_turn,kept_heading,same_runner
        reversals={}
        for start,f in points.items():
            direction=rows[start]["reply"]
            if direction not in KEYS:
                continue
            age,j,steady=first_turn(rows,start)
            if steady and j<len(rows)-HORIZON:
                reversals[j]=dict(f,first_tick=start,first_direction=direction,age=age)
        points=reversals
    extras={}
    if menu:
        for i in points:
            query=messages_at(g,i)[1]["content"]
            keys=re.findall(r"(?:^|\s)([^\s=]+)=",query)
            extras[i]=[k for k in keys if k not in KEYS and k!=rows[i]["reply"]]
        points={i:c for i,c in points.items() if extras[i]}
    if helping:
        points = {i:dict(c,**f) for i,c in points.items()
                  if (f:=support(rows[i]["state"]))["helper_gap"]<=10 and c["active"]<=15}
    cases = []
    with simulator_slot():
        env = football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed, episode_number=seed%2, action_set=name,
            render_resolution_x=960, render_resolution_y=540))
        try:
            raw = env.reset()[0]
            for i, row in enumerate(rows):
                if i in points:
                    initial = state(raw,12,extended)
                    assert initial == row["state"]
                    snap = env.get_state()
                    results = {}
                    modes = ("usual",*KEYS) if turns else ("usual","tap_support","track_support") if helping else MODES
                    if menu:
                        modes=("usual",*extras[i])
                    if follow:
                        modes=("usual","one_more","three_more")
                    for mode in modes:
                        if not turns and not eligible(mode,points[i]):
                            continue
                        env.set_state(snap)
                        s = initial
                        history = rows[max(0,i-90):i].copy()
                        regained = None
                        phase = True
                        ga_phase = 0
                        sticky = {"keeper":"keeper_rush","press":"pressure","tap_support":"team_pressure",
                                  "track_support":"team_pressure"}.get(mode)
                        holding=follow and mode!="usual"
                        for j in range(HORIZON):
                            tick = i+j
                            if mode == "usual":
                                key = rows[tick]["reply"]
                            else:
                                history.append(dict(frame=tick,state=s))
                                if holding:
                                    holding=(j<(1 if mode=="one_more" else 3) and same_runner(initial,s)
                                             and kept_heading(rows[points[i]["first_tick"]]["state"],s))
                                if holding:
                                    key=points[i]["first_direction"]
                                elif j == 0 and not follow:
                                    key = mode if turns else "b" if helping else {"keeper":"g","press":"c","slide":"t"}[mode]
                                elif sticky in s["sticky"] and release_due(mode,j,initial,s):
                                    key = "B" if helping else "G" if mode == "keeper" else "C"
                                else:
                                    a,b = messages_at(dict(g,decisions=history),len(history)-1)
                                    key = choose(a["content"],b["content"])
                                history[-1].update(action=actions[key],reply=key)
                            new,_,done,_ = env.step(ids[actions[key]])
                            s = state(new[0],12,extended)
                            assert not done
                            if mode == "usual":
                                assert s == rows[tick+1]["state"]
                            if j == 0 and sticky and s["mode"] == "normal" and s["score"] == initial["score"]:
                                assert sticky in s["sticky"]
                            if phase:
                                if s["score"] != initial["score"] or s["mode"] != "normal":
                                    ga_phase = s["score"][1]-initial["score"][1]
                                    phase = False
                                elif s["possession"][0] == 0:
                                    regained, phase = j+1, False
                        results[mode] = dict(gf=s["score"][0]-initial["score"][0], ga=s["score"][1]-initial["score"][1],
                                             regain=regained, original_attack_goal=ga_phase)
                    env.set_state(snap)
                    record = dict(seed=seed,tick=i,observed=row["reply"],**points[i],outcomes=results)
                    if turns:
                        record["motion"] = kinematics(initial)
                    cases.append(record)
                raw = env.step(ids[row["action"]])[0][0]
            assert state(raw,12,extended) == g["final_state"]
        finally:
            env.close()
            db.close()
    save(destination(turns,helping,menu,follow)/group/path.name.replace("match-","seed-"),dict(seed=seed,records=cases))


def cohort(paths, group, cache, turns=False, helping=False, menu=False,follow=False):
    output = destination(turns,helping,menu,follow)
    (output/group).mkdir(exist_ok=True,parents=True)
    def run(p):
        dest = output/group/p.name.replace("match-","seed-")
        if not dest.exists():
            cmd = [str(ROOT/".football/bin/python"),"-u",__file__,"--engine",str(p),group]
            if turns:
                cmd.append("--turns")
            if menu:
                cmd.append("--menu")
            if follow:
                cmd.append("--follow")
            if helping:
                cmd.append("--support")
            with subprocess.Popen(cmd,
                                  cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
                for line in proc.stdout:
                    system,obs = json.loads(line)
                    proc.stdin.write(json.dumps(cache.choose(obs,system))+"\n")
                    proc.stdin.flush()
                if proc.wait():
                    raise RuntimeError(f"Native replay failed for {p}")
        return json.loads(dest.read_text())["records"]
    with ThreadPoolExecutor(max_workers=5) as pool:
        return [r for game in pool.map(run,paths) for r in game]


def compare(cases, mode, subset):
    count = Counter()
    seeds = set()
    for c in cases:
        if mode not in c["outcomes"] or not allowed(c,subset):
            continue
        seeds.add(c["seed"])
        count["positions"] += 1
        for name,k in (("usual","usual"),("treatment",mode)):
            v = c["outcomes"][k]
            count[name+"_ga"] += v["ga"]
            count[name+"_gf"] += v["gf"]
            count[name+"_attack_goal"] += v["original_attack_goal"]
            count[name+"_regain"] += v["regain"] is not None
    return dict(matches=len(seeds),**count)


def favorable(r,minimum):
    return (r.get("positions",0)>=minimum and r["treatment_ga"]<r["usual_ga"]
            and r["treatment_attack_goal"]<=r["usual_attack_goal"] and r["treatment_gf"]>=r["usual_gf"])


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    splits = groups()
    subsets = ("all","unscreened","in_support","chasing")
    save(OUT/"design.json",dict(groups={k:[str(p) for p in ps] for k,ps in splits.items()},
         horizon=HORIZON,subsets=subsets,method="Same native opening within 26 m of goal. Compare original with "
         "calling the keeper up to 1.2 seconds, applying player pressure up to 0.8 seconds, or a reachable slide. "
         "A diagnostic imposes the initial button and its release. All other decisions use the same hosted player. "
         "Select one response from 100 matches with at least 20 positions, fewer total concessions, no more original "
         "attack goals, and no fewer goals scored. Check that response on 60 reserved matches with at least 12 "
         "positions, then offer the button to Inkling in full medium fixtures."))
    cache = DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        cases = cohort(splits["train"],"train",cache)
        candidates = [(m,s,compare(cases,m,s)) for m in MODES[1:] for s in subsets]
        save(OUT/"training.json",dict(positions=len(cases),groups=candidates))
        eligible_pairs = [v for v in candidates if favorable(v[2],20)]
        if not eligible_pairs:
            save(OUT/"decision.json",dict(stopped="training"))
            print("training",len(cases),candidates,flush=True)
            return
        m,s,training = max(eligible_pairs,key=lambda v:(v[2]["usual_ga"]-v[2]["treatment_ga"],
                                                         v[2]["treatment_gf"]-v[2]["usual_gf"],v[2]["positions"]))
        save(OUT/"selected.json",dict(mode=m,subset=s,training=training))
        print("selected",m,s,training,flush=True)
        validation = compare(cohort(splits["test"],"test",cache),m,s)
        save(OUT/"decision.json",dict(mode=m,subset=s,validation=validation,advance=favorable(validation,12)))
        print("reserved",m,s,validation,flush=True)
    finally:
        cache.db.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],"--turns" in sys.argv,"--support" in sys.argv,"--menu" in sys.argv,"--follow" in sys.argv)
    else:
        main()
