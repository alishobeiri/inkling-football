"""Use the actual full-time result to score the first late defensive decision on paired pitches."""
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from confirm_spaced_clean_results import OUT as CONFIRM, SOURCE
from crowded_regain import choice
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from lead_contact_policy import decide
from match_analysis import score_totals
from match_store import load_match,save
from play_crowded_warning import read
from sampling_protocol import MENU_SUFFIX,defense_sampler,policy_id

OUT=SOURCE/"endgame-clock"
SYSTEM=("You control the outfielder marked @. Defend the left goal. Judge these two runs against the clock "
        "and score. While leading, protect the direct route to goal if you might lose the race. At 0-0, "
        "a clean recovery can start a winning attack. Prefer a reachable ball to retreating needlessly. "
        "Choose one displayed button."+MENU_SUFFIX)
FIRST=2100


def prompt(state,text):
    left=min(3000,max(0,state["steps_left"]))
    minutes,seconds=divmod(round(left*90*60/3000),60)
    return f"Match clock: {minutes}:{seconds:02d} left to play. "+text


def engine(path,stage):
    from football_loop import state
    g=load_match(path);rows=g["decisions"];fs=g["features"];seed=g["seed"]
    cfg=fs["lead_contact"]["crowded_warning"]
    assert cfg["minimum_warning_gap"]==300
    t=next((i for i in range(FIRST,len(rows)) if rows[i].get("crowded_warning")),None)
    result=dict(seed=seed,tick=t,current=g["score"],clock=g["score"],changed=False)
    if t is not None:
        saved=rows[t]["crowded_warning"];text,tag=choice(rows,t,saved["original"],cfg)
        assert tag==saved
        db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
        cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
        @lru_cache(maxsize=8192)
        def ask(system,message):
            policy=policy_id(defense_sampler(fs,system,cp),system)
            hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy,message)).fetchone()
            if hit:return json.loads(hit[0])["key"]
            print(json.dumps([system,message]),flush=True)
            return json.loads(input())
        def ordinary(pair):return ask(pair[0]["content"],pair[1]["content"])
        try:
            base=rows[t]["reply"];pick=ask(SYSTEM,prompt(rows[t]["state"],text))
            assert base in tag["options"] and pick in tag["options"]
            result.update(old_key=base,new_key=pick,changed=pick!=base,before=rows[t]["state"]["score"])
            if pick!=base:
                with simulator_slot():
                    env,keys,ids=setup(g,path)
                    try:
                        raw=env.reset()[0]
                        for row in rows[:t]:raw=env.step(ids[row["action"]])[0][0]
                        assert state(raw,g["view"],fs)==rows[t]["state"];snap=env.get_state()
                        history=rows[:t];actions=[];obs=raw
                        for i in range(t,len(rows)):
                            s=state(obs,g["view"],fs);r=dict(frame=i,state=s);history.append(r)
                            button=decide(dict(g,decisions=history),i,ordinary)
                            if i==t:
                                assert r["crowded_warning"]==saved and button==base
                                button=pick
                            r.update(reply=button,action=keys[button])
                            observations,_,done,_=env.step(ids[keys[button]]);obs=observations[0]
                            assert done==(i==len(rows)-1)
                            actions.append(button)
                        final=state(obs,g["view"],fs)
                        # Independently replay the complete changed sequence from the native snapshot.
                        env.set_state(snap)
                        for button in actions:obs=env.step(ids[keys[button]])[0][0]
                        assert state(obs,g["view"],fs)==final
                        env.set_state(snap);obs=raw
                        for r in rows[t:]:
                            assert state(obs,g["view"],fs)==r["state"]
                            obs=env.step(ids[r["action"]])[0][0]
                        assert state(obs,g["view"],fs)==g["final_state"]
                        result.update(clock=final["score"],final_hash=state_hash(final),actions="".join(actions))
                    finally:env.close()
        finally:db.close()
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=[result]))


def main(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(system=SYSTEM,first_tick=FIRST,method="Evaluate the first spaced defensive prompt in the last 27 match-clock minutes (90 simulation seconds). Give Inkling the exact time remaining and a score-dependent instruction once. If its button changes, restore the identical engine state and let the same spaced player choose every remaining button through full time. Replay both entire remaining sequences. Everybody else keeps their observed full score. No surrogate reward. Screen on 40 discovery seeds and independently repeat on 40 fresh seeds only if at least three matches change, wins and clean wins hold or improve, goals conceded do not increase, and clean wins or concessions improve strictly. Subsequent deployment requires another independent full-match confirmation."))
    if stage=="repeat":assert read(OUT/"discovery.json")["passed"]
    root,part=(SOURCE,"screen") if stage=="discovery" else (CONFIRM,"first")
    paths=sorted(root.glob(part+"-*/warning/match-*.json"));assert len(paths)==40
    for file in paths:
        checks=read(file.parent/"verified-decisions.json")
        assert any(r["seed"]==int(file.stem[6:]) and r["verified_decisions"]==3001 for r in checks)
    p=paths[0];cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    cfg=read(p.parent/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(k,{}).get("sampler"):
            sysmsg=cfg[k+"_system"];cache.specialists[sysmsg]=DecisionCache(CACHE,sysmsg,cfg[k]["sampler"])
    try:items=collect(paths,stage,cache,OUT,__file__)
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()
    a,b=[score_totals([r[key] for r in items]) for key in ("current","clock")]
    changed=sum(r["changed"] for r in items)
    passed=(changed>=3 and b["wins"]>=a["wins"] and b["clean_wins"]>=a["clean_wins"] and
            b["goals_against"]<=a["goals_against"] and (b["clean_wins"]>a["clean_wins"] or b["goals_against"]<a["goals_against"]))
    result=dict(current=a,clock=b,opportunities=sum(r["tick"] is not None for r in items),changed=changed,passed=passed)
    save(OUT/(stage+".json"),result);print(stage,result,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main("discovery")
        if read(OUT/"discovery.json")["passed"]:main("repeat")
