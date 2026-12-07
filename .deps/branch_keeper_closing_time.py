"""Replay keeper clearances with the hosted prompts from each identical starting state."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys

from audit_keeper_closing_time import OUT, events, extra_sets
from audit_running_balls import fixtures
from branch_box_approach import CACHE,PARENT,ROOT,SCENARIO,groups
from branch_return_run import collect
from evaluate_inkling import DecisionCache,simulator_slot
from keeper_closing_time import GUIDE
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options
from player_context import messages_at,system_prompt
from sampling_protocol import MENU_SUFFIX,policy_id

DEST = OUT/"replays"
FRESH = ROOT/"runs/staged-reliability/medium/20261202T211339396545Z"
MODES = ("original","step_aside","short_pass")
SYSTEM = system_prompt(12,SCENARIO,1,GUIDE)+MENU_SUFFIX


def engine(path,group):
    from football_loop import football,state
    g = load_match(path)
    rows,fs,seed = g["decisions"],g["features"],g["seed"]
    cp = (path.parent/"sampler-checkpoint.txt").read_text().strip()
    assert cp == (PARENT/"sampler-checkpoint.txt").read_text().strip()
    games = {m:dict(g,features=dict(fs,keeper_closing_time=dict(mode=m,system=SYSTEM))) for m in MODES[1:]}
    name,ids,_ = native_controls(*options(fs))
    keys = keys_for(*options(fs))
    db = sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def choose(a,b):
        q=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,a),b)).fetchone()
        if q:
            return json.loads(q[0])["key"]
        print(json.dumps([a,b]),flush=True)
        return json.loads(input())
    contact_test=group.startswith("contact-")
    probe=group.startswith("buttons-") or contact_test
    openings = {r["tick"]:r for r in events(path,contact_test)}
    results = []
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set=name,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for i,row in enumerate(rows):
                if i in openings:
                    initial=state(raw,12,fs)
                    assert initial==row["state"]
                    snap=env.get_state()
                    outcomes={}
                    n=openings[i]["rival"]
                    outward="8" if initial["theirs"][n][1]>=initial["ball"][1] else "2"
                    plans={"original":(), "ground":("p",), "drive":("s",), "long_ground":("l",),
                           "pass_aim":("p",outward), "turn_pass":(outward,"p"),
                           "carry_across":(outward,"5","5","5","p"), "stop_sprint":("R",outward,"p")}
                    if contact_test:
                        plans={name:plans[name] for name in ("original","ground","pass_aim","turn_pass")}
                    for mode in plans if probe else MODES:
                        env.set_state(snap)
                        s=initial
                        first,changed=None,False
                        hist=rows[max(0,i-90):i].copy()
                        buttons=[]
                        for j in range(120):
                            if mode=="original":
                                k=rows[i+j]["reply"]
                            else:
                                hist.append(dict(frame=i+j,state=s))
                                if (probe and j<len(plans[mode]) and s["mode"]=="normal" and s["active"]==0
                                        and (s["possession"]==[0,0] or contact_test and s["possession"][0]==-1)):
                                    k=plans[mode][j]
                                else:
                                    a,b=messages_at(dict(g if probe else games[mode],decisions=hist),len(hist)-1)
                                    k=choose(a["content"],b["content"])
                                if not changed:
                                    assert s==rows[i+j]["state"]
                                    changed=k!=rows[i+j]["reply"]
                                    if changed and not probe:
                                        assert a["content"]==SYSTEM
                                hist[-1].update(reply=k,action=keys[k])
                            if j<12:
                                buttons.append(k)
                            obs,_,done,_=env.step(ids[keys[k]])
                            s=state(obs[0],12,fs)
                            assert not done
                            if mode=="original":
                                assert s==rows[i+j+1]["state"]
                            if first is None:
                                if s["score"]!=initial["score"] or s["mode"]!="normal":
                                    first="goal against" if s["score"][1]>initial["score"][1] else "stoppage"
                                elif s["possession"][0]==1:
                                    first="opponent"
                                elif s["possession"][0]==0 and s["possession"][1]!=0:
                                    first="teammate"
                        outcomes[mode]=dict(gf=s["score"][0]-initial["score"][0],ga=s["score"][1]-initial["score"][1],
                            first=first,changed=changed,buttons=buttons)
                    env.set_state(snap)
                    results.append(dict(seed=seed,tick=i,outcomes=outcomes))
                raw=env.step(ids[row["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:
            env.close()
            db.close()
    save(DEST/group/path.name.replace("match-","seed-"),dict(records=results))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    DEST.mkdir(exist_ok=True)
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    if any(flag in sys.argv for flag in ("--buttons","--extra-buttons","--contact")):
        try:
            contact_test="--contact" in sys.argv
            if contact_test:
                sets=(("example",[FRESH/"match-873650829.json"]),("development",fixtures()),("reserved",groups()["test"]))
                save(DEST/"contact-design.json",dict(method="Start on a visible sharp deflection of the loose ball "
                     "within goalkeeper reach. Compare a ground pass, a pass aimed wide during wind-up, or turning "
                     "then passing. Exclude the example from selection. Require more completed outlets, no more "
                     "goals against, at least as many goals for, and improvement in at least one goal total. "
                     "Use the same outcome rule in the reserved positions before further match play."))
            elif "--extra-buttons" in sys.argv:
                sets=extra_sets().items()
                save(DEST/"extra-buttons-design.json",dict(method="Use only the extra fit matches to select one button "
                     "or sequence with fewer goals against, at least as many goals for and at least as many teammate "
                     "receptions at the next touch. Compare this selection once on the separate extra holdout using "
                     "the same requirements. The example and earlier goalkeeper trials are outside these fixtures."))
            else:
                sets=(("example",[FRESH/"match-873650829.json"]),("development",fixtures()),("reserved",groups()["test"]))
            for name,paths in sets:
                if name!="example":
                    label=("contact-" if contact_test else "")+name
                    found=json.loads((OUT/(label+"-opportunities.json")).read_text())["cases"]
                    seeds={r["seed"] for r in found}
                    paths=[p for p in paths if int(p.stem.split("-")[-1]) in seeds]
                group=("contact-" if contact_test else "buttons-")+name
                results=collect(paths,group,cache,DEST,__file__)
                total={}
                last={}
                for r in sorted(results,key=lambda r:(r["seed"],r["tick"])):
                    if r["tick"]-last.get(r["seed"],-120)<120:
                        continue
                    last[r["seed"]]=r["tick"]
                    for m,o in r["outcomes"].items():
                        total.setdefault(m,Counter()).update(gf=o["gf"],ga=o["ga"],teammate=o["first"]=="teammate",cases=1)
                save(DEST/(group+".json"),total)
                print(group,total,flush=True)
                if contact_test and name!="example":
                    b=total.get("original",Counter())
                    good=[m for m,v in total.items() if v["teammate"]>b["teammate"] and v["ga"]<=b["ga"]
                          and v["gf"]>=b["gf"] and (v["gf"]>b["gf"] or v["ga"]<b["ga"])]
                    if name=="development" and good:
                        selected=max(good,key=lambda m:(-total[m]["ga"],total[m]["gf"],total[m]["teammate"]))
                        save(DEST/"contact-selected.json",dict(mode=selected))
                    elif name=="development":
                        save(DEST/"contact-decision.json",dict(stopped=name))
                        return
                    else:
                        save(DEST/"contact-decision.json",dict(mode=selected,advance=selected in good))
                if name=="extra-fit":
                    b=total["original"]
                    valid=[m for m,v in total.items() if v["ga"]<b["ga"] and v["gf"]>=b["gf"] and v["teammate"]>=b["teammate"]]
                    if not valid:
                        save(DEST/"extra-buttons-decision.json",dict(stopped=name))
                        return
                    selected=max(valid,key=lambda m:(-total[m]["ga"],total[m]["gf"],total[m]["teammate"]))
                    save(DEST/"extra-buttons-selected.json",dict(mode=selected))
                elif name=="extra-holdout":
                    b,v=total["original"],total[selected]
                    save(DEST/"extra-buttons-decision.json",dict(mode=selected,
                         advance=v["ga"]<b["ga"] and v["gf"]>=b["gf"] and v["teammate"]>=b["teammate"]))
        finally:
            cache.db.close()
        return
    modes=list(MODES[1:])
    save(DEST/"design.json",dict(method="Keep ordinary controls available. Compare the unchanged keeper with a sideways "
         "touch and an early short pass. Require at least one prevented goal, no goals-scored regression, and at "
         "least as many first touches by our outfield teammates on development, then on separate reserved games. "
         "Exclude the latest observed clearance from selection. Count one opportunity per challenge by ignoring "
         "additional keeper touches within the following twelve seconds.",modes=modes))
    try:
        for name,paths in (("example",[FRESH/"match-873650829.json"]),("development",fixtures()),("reserved",groups()["test"])):
            if name!="example":
                seeds={r["seed"] for r in json.loads((OUT/(name+"-opportunities.json")).read_text())["cases"]}
                paths=[p for p in paths if int(p.stem.split("-")[-1]) in seeds]
            data=collect(paths,name,cache,DEST,__file__)
            totals={m:Counter() for m in MODES}
            last={}
            for r in sorted(data,key=lambda r:(r["seed"],r["tick"])):
                if r["tick"]-last.get(r["seed"],-120)<120:
                    continue
                last[r["seed"]]=r["tick"]
                for m,o in r["outcomes"].items():
                    totals[m].update(cases=1,gf=o["gf"],ga=o["ga"],teammate=o["first"]=="teammate",changed=o["changed"])
            save(DEST/(name+".json"),totals)
            print(name,totals,flush=True)
            if name=="example":
                continue
            b=totals["original"]
            valid=[m for m in modes if (v:=totals[m])["ga"]<b["ga"] and v["gf"]>=b["gf"] and v["teammate"]>=b["teammate"]]
            if not valid:
                save(DEST/"decision.json",dict(stopped=name))
                return
            modes=[max(valid,key=lambda m:(-totals[m]["ga"],totals[m]["gf"],totals[m]["teammate"]))]
        save(DEST/"decision.json",dict(advance=True,mode=modes[0]))
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
