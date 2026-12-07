"""Replay receiver-focused defending from identical game states before the ball arrives."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json,sqlite3,sys
from audit_final_receptions import OUT
from branch_return_run import collect
from compare_dribble_pursuit import ROOT,CACHE
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from pass_defender_assignment import read,SYSTEM,SWITCH_SYSTEM
from pass_review import decide
from phase_controls import native_controls,options,keys_for
from probe_contested_outlet import BASE
from sampling_protocol import policy_id
from tactical_context import xy
MODES=("usual","switch_only","switch_cover","cover_only")
TRACK=("usual","track_inside","cut_pass","meet_runner")
SECOND=("usual","screen_second","mark_second")
DELAY=("usual","wait_one","wait_two","retry_switch")
SPAN=100

def positions(g,model,track=False,second=False):
    rows=g["decisions"];found={}
    for i in range(1,len(rows)-SPAN):
        if found and i-next(reversed(found))<SPAN:continue
        info=read(rows,i,model)
        if not info:continue
        eligible=(not info["switch"] and info["start_shirt"]==info["shirt"]) if track else info["switch"]
        if second and eligible:
            from second_runner_cover import select
            eligible=select(rows[i]["state"],info,rows[i-1]["state"]["possession"][1]) is not None
        if eligible and not any(r.get("reply")=="w" for r in rows[max(0,i-6):i]):
            found[i]=info
    return found

def replay(path,group):
    from football_loop import football,state
    g=load_match(path);rows=g["decisions"];fs=g["features"]
    model=json.loads((OUT/"forecast.json").read_text());assert model["passed"]
    track=group.startswith("mark-");second=group.startswith("second-");delayed=group.startswith("delay-")
    modes=DELAY if delayed else SECOND if second else TRACK if track else MODES
    seed=g["seed"]
    if "goals" in group:
        found={}
        for e in json.loads((OUT/"scoring-pass-coverage.json").read_text())["events"]:
            v=e["forecast"];i=e["tick"]
            if e["file"]!=str(path) or not v or e["goal_delay"]>SPAN:continue
            if (track and (v["switch"] or v["start_shirt"]!=v["shirt"])) or (not track and not v["switch"]):continue
            if any(r.get("reply")=="w" for r in rows[max(0,i-6):i]):continue
            found[i]=v
    else:found=positions(g,model,track,second)
    dest=OUT/group/path.name.replace("match-","seed-")
    if not found:save(dest,dict(records=[]));return
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def cached(system,text):
        r=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if r:return json.loads(r[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def ask(pair):return cached(pair[0]["content"],pair[-1]["content"])
    scenario=json.loads((path.parent/"settings.json").read_text())["scenario"]
    name,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    records=[]
    with simulator_slot():
        env=football.create_environment(env_name=scenario,representation="raw",other_config_options=dict(action_set=name,
               game_engine_random_seed=seed,episode_number=seed%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for i,r in enumerate(rows):
                if i in found:
                    snap=env.get_state();s=r["state"];assert state(raw,12,fs)==s
                    info=found[i];outcomes={}
                    for mode in modes:
                        env.set_state(snap);h=rows[:i].copy();z=s
                        feature="delayed_pass_switch" if delayed else "pass_defender_assignment"
                        cfg={**fs,feature:dict(mode=mode,system=SYSTEM if track or second else SWITCH_SYSTEM,forecast=model)}
                        receipt=None;box=False;regain=None;run=0;in_attack=True;first_key=None;shirt=None;intervening=True
                        early_taps=[];shirts=[]
                        for j in range(i,min(len(rows),i+SPAN)):
                            if mode=="usual":k=rows[j]["reply"]
                            else:
                                h.append(dict(frame=j,state=z))
                                k=decide(dict(g,decisions=h,features=cfg if intervening else fs),j,ask)
                                h[-1].update(action=keys[k],reply=k)
                            z=state(env.step(ids[keys[k]])[0][0],12,fs)
                            if mode=="usual":assert z==(rows[j+1]["state"] if j+1<len(rows) else g["final_state"])
                            if first_key is None:first_key=k;shirt=z["active"]
                            if j-i<4:
                                shirts.append(z["active"])
                                if k=="w":early_taps.append(j-i)
                            if z["score"]!=s["score"]:break
                            side,num=z["possession"]
                            if z["mode"]!="normal" or side==0:in_attack=False;intervening=False
                            if side!=-1 and receipt is None:receipt=z["possession"]
                            if receipt is not None and side==-1:intervening=False
                            if in_attack and side==1 and z["ball"][0]<-.69 and abs(z["ball"][1])*83.6<20.2:box=True
                            run=run+1 if side==0 and z["mode"]=="normal" else 0
                            if run>=3 and regain is None:regain=j+1-i
                            if j-i>=30:intervening=False
                        outcomes[mode]=dict(first=first_key,shirt_after=shirt,received=receipt,entered_box=box,regain=regain,
                            gf=z["score"][0]-s["score"][0],ga=z["score"][1]-s["score"][1],early_taps=early_taps,shirts=shirts)
                    records.append(dict(seed=seed,tick=i,level=path.parents[1].name,info=info,outcomes=outcomes))
                    if "goals" in group:assert outcomes["usual"]["ga"]==1
                    env.set_state(snap)
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:env.close();db.close()
    save(dest,dict(records=records))

def stats(rs,mode):
    c=Counter(positions=len(rs),matches=len({(r["seed"],r["level"]) for r in rs}))
    for r in rs:
        o=r["outcomes"][mode];v=r["info"]
        c.update(gf=o["gf"],ga=o["ga"],entry=o["entered_box"],regain=o["regain"] is not None,
            ours_first=o["received"] is not None and o["received"][0]==0,requested=o["first"]=="w",
            changed_player=o["shirt_after"]!=v["start_shirt"],expected_player=o["shirt_after"]==v["shirt"])
        if "early_taps" in o:
            c.update(taps=len(o["early_taps"]),selected_by_four=v["shirt"] in o["shirts"])
    return c
def good(b,a):
    return (a["positions"]>=20 and a["matches"]>=8 and a["ga"]<=b["ga"] and a["gf"]>=b["gf"] and
            (a["ga"]<b["ga"] or (a["entry"]<b["entry"] and a["regain"]>=b["regain"])))
def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");assert json.loads((OUT/"forecast.json").read_text())["passed"]
    plan=dict(train="First 20 hard and 10 medium confirmation baseline matches (16245+).",reserve="20 hard and 10 medium from separate development baseline (16225+).",
        action="At the release of a pass toward a confidently forecast opponent, where another outfielder can reach the inside shoulder at least 3.3m sooner in projected distance, compare the usual decision, one request to switch, switching then covering, and covering with the original defender. Single player only. End the extra cues when the incoming ball changes owner and is released again. The paired outcome tracks scores to ten simulator seconds, plus opponent box possession and secure regains.",
        gate="On at least 20 positions over eight fixtures, no additional concessions or lost goals for. Require fewer conceded, or fewer box entries with at least as many secure recoveries. Choose the best once on training, repeat the gate on reserved games, then fresh full games.")
    track=stage.startswith("mark-");second=stage.startswith("second-");delayed=stage.startswith("delay-")
    modes=DELAY if delayed else SECOND if second else TRACK if track else MODES
    train=stage in ("train","mark-train","second-train","delay-train")
    if track:
        plan["action"]="Where @ is already the best placed defender, compare the usual policy, covering the inside shoulder, cutting across an incoming playable ball when reachable then covering, and going directly to the runner's projected first touch. Keep the same horizons, full-score gate and independent seeds."
    if second:
        plan.update(train="60 baseline confirmation fixtures.",reserve="60 different baseline fixtures from the two pass-aim development experiments.",
            action="With another defender better placed for the incoming pass, identify an open onside second runner. Compare screening the next passing lane or tracking that runner goal-side without switching. The new prompt follows the same runner and leaves the first duel to the teammate.")
    if delayed:
        plan["action"]="On the same eligible incoming passes, first observe whether the game automatically moves control to the desired defender. Offer a switch after one or two ticks only if it has not and the desired shirt still has a meaningful head start. A third variant switches immediately and offers one retry after a different defender is selected. Log native shirt transitions."
    p=OUT/("delay-branch-design.json" if delayed else "second-branch-design.json" if second else "mark-branch-design.json" if track else "branch-design.json")
    if p.exists():assert json.loads(p.read_text())==plan
    else:save(p,plan)
    cache=DecisionCache(CACHE,"",(BASE/"confirmation/medium/guard/sampler-checkpoint.txt").read_text().strip())
    rs=[]
    try:
        for l in ("medium","hard"):
            if "goals" in stage:
                events=json.loads((OUT/"scoring-pass-coverage.json").read_text())["events"]
                paths=sorted({Path(e["file"]) for e in events if e["level"]==l and e["forecast"] and e["forecast"]["switch"]!=track})
            elif second:
                if train:paths=sorted((BASE/"confirmation"/l/"guard").glob("match-*.json"))
                else:paths=[p for name in ("onside-aim-through-contact","onside-aim-agreement") for p in sorted((BASE.parent/name/"development"/l/"usual").glob("match-*.json"))]
            else:
                folder=BASE/("confirmation" if train else "development")/l/"guard"
                paths=sorted(folder.glob("match-*.json"))[:20 if l=="hard" else 10]
            rs+=collect(paths,stage+"-"+l,cache,OUT,__file__)
        totals={m:stats(rs,m) for m in modes};b=totals["usual"]
        if "goals" in stage:
            save(OUT/(stage+".json"),dict(totals=totals,selection="Only eligible known concessions. For mechanism review; selection and promotion use ordinary positions."))
            print(stage,totals,flush=True);return
        if train:
            candidates=[m for m in modes[1:] if good(b,totals[m])]
            selected=max(candidates,key=lambda m:(-totals[m]["ga"],totals[m]["gf"],-totals[m]["entry"],totals[m]["regain"])) if candidates else None
        else:selected=json.loads((OUT/("delay-train.json" if delayed else "second-train.json" if second else "mark-train.json" if track else "train.json")).read_text())["selected"]
        passed=selected is not None and good(b,totals[selected])
        save(OUT/(stage+".json"),dict(selected=selected,passed=passed,totals=totals,by_level={l:{m:stats([r for r in rs if r["level"]==l],m) for m in modes} for l in ("medium","hard")}))
        print(stage,selected,passed,totals,flush=True)
    finally:cache.db.close()
if __name__=="__main__":
    if sys.argv[1]=="--engine":replay(Path(sys.argv[2]),sys.argv[3])
    else:run(sys.argv[1])
