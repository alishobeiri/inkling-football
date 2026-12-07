"""Find the last chance to prevent a recorded goal using single-button forks and genuine Inkling follow-ups."""
from functools import lru_cache
from pathlib import Path
import json,sqlite3,sys
from math import dist
from branch_return_run import collect
from compare_leading_offsides import OUT as PROJECT
from compare_dribble_pursuit import ROOT,CACHE
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from phase_controls import native_controls,keys_for,options
from protect_lead_pass import decide
from sampling_protocol import policy_id
from tactical_context import xy

OUT=PROJECT/"goal-line-chase"
SCENARIO=ROOT/"runs/staged-reliability/medium/20261203T113232737000Z/match-1146300936.json"
TICKS=(1345,1352,1358,1363,1364,1371)
ARMS=("usual","2","3","6","R","s","t")
def engine(path,group="focal"):
    from football_loop import football,state
    g=load_match(path);rows=g["decisions"];fs=g["features"];seed=g["seed"]
    aset,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def ask(a,b):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,a),b)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([a,b]),flush=True);return json.loads(input())
    def choose(pair):return ask(pair[0]["content"],pair[1]["content"])
    if group=="focal":
        points=TICKS
        modes=ARMS
    else:
        points={r["tick"] for r in json.loads((OUT/(group+"-events.json")).read_text()) if r["seed"]==seed}
        modes=("usual","hosted")
    rs=[]
    with simulator_slot():
        env=football.create_environment(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",
            other_config_options=dict(action_set=aset,game_engine_random_seed=seed,episode_number=seed%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for i,row in enumerate(rows[:max(points)+1]):
                if i in points:
                    start=row["state"];assert state(raw,12,fs)==start;snap=env.get_state()
                    outcomes={}
                    for arm in modes:
                        env.set_state(snap);s=start;hist=rows[:i].copy();cleared=False
                        for j in range(i,min(i+90,len(rows))):
                            if arm=="usual":key=rows[j]["reply"]
                            else:
                                hist.append(dict(frame=j,state=s))
                                if j==i and arm=="hosted":
                                    from goal_line_clearance import SYSTEM
                                    key=decide(dict(g,decisions=hist,features=dict(fs,goal_line_clearance={"system":SYSTEM})),j,choose)
                                else:
                                    key=arm if j==i else decide(dict(g,decisions=hist),j,choose)
                                hist[-1].update(reply=key,action=keys[key])
                            if j==i:first_key=key
                            s=state(env.step(ids[keys[key]])[0][0],12,fs)
                            if arm=="usual":assert s==(rows[j+1]["state"] if j+1<len(rows) else g["final_state"])
                            if s["score"]!=start["score"]:break
                            if s["mode"]=="normal" and s["ball"][0]>-.59 and s["possession"][0]==0:cleared=True
                        outcomes[arm]=dict(conceded=s["score"][1]-start["score"][1],scored=s["score"][0]-start["score"][0],clear_with_possession=cleared,end=j+1,button=first_key)
                    if group=="focal":assert outcomes["usual"]["end"]==1379 and outcomes["usual"]["conceded"]==1
                    goal_distance=(1+start["ball"][0])*54.4;speed=xy(start["ball_direction"])
                    rs.append(dict(tick=i,depth_m=round(goal_distance,1),possession=start["possession"],ball_vx_m_per_tick=round(speed[0]*54.4,2),original=rows[i]["reply"],outcomes=outcomes))
                    env.set_state(snap)
                raw=env.step(ids[row["action"]])[0][0]
        finally:env.close();db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=rs))

def sample_chases():
    from collections import Counter
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    save(OUT/"hosted-design.json",dict(method="Apply the early first-time clearance, brake or continue menu to each distinct goalward chase in all 60 medium matches. Replay unchanged hosted follow-ups for nine seconds or a goal. Treat the qualification that supplied the discovery goal as exploratory. To advance to full games, require fewer goals conceded across the other 40 fixtures with no goals lost or reduction in the number of controlled exits."))
    cache=DecisionCache(CACHE,"",(SCENARIO.parent/"sampler-checkpoint.txt").read_text().strip())
    groups={}
    try:
        for group in ("development","fresh","qualification"):
            points=json.loads((OUT/(group+"-events.json")).read_text())
            paths=sorted({Path(r["path"]) for r in points})
            records=collect(paths,group,cache,OUT,__file__)
            assert len(records)==len(points)
            groups[group]={}
            for arm in ("usual","hosted"):
                v=[r["outcomes"][arm] for r in records]
                groups[group][arm]=dict(positions=len(v),conceded=sum(q["conceded"] for q in v),scored=sum(q["scored"] for q in v),
                        controlled_exits=sum(q["clear_with_possession"] for q in v),buttons=Counter(q["button"] for q in v))
            print(group,groups[group],flush=True)
    finally:cache.db.close()
    def delta(k):
        return sum(groups[g]["hosted"][k]-groups[g]["usual"][k] for g in ("development","fresh"))
    save(OUT/"hosted-outcomes.json",dict(passed=delta("conceded")<0 and delta("scored")>=0 and delta("controlled_exits")>=0,groups=groups))

def run():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(arms=ARMS,ticks=TICKS,seed=1146300936,method="At six exact pre-goal states, vary a single native button only. Then resume the frozen qualification player's usual hosted decisions for nine simulated seconds or until the next goal. The original replay must reproduce the concession at tick 1379. These are diagnostic forks of one goal, not a live-match policy or a success-rate estimate."))
    cache=DecisionCache(CACHE,"",(SCENARIO.parent/"sampler-checkpoint.txt").read_text().strip())
    try:rs=collect([SCENARIO],"focal",cache,OUT,__file__)
    finally:cache.db.close()
    report={str(r["tick"]):[k for k,o in r["outcomes"].items() if not o["conceded"]] for r in rs}
    save(OUT/"one-button-results.json",dict(survived_nine_seconds_or_scored=report,records=rs));print(report,flush=True)
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    elif sys.argv[1:2]==["hosted"]:sample_chases()
    else:run()
