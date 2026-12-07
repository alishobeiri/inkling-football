"""Compare movements over thirty seconds with Inkling reacting on each counterfactual branch."""
from functools import lru_cache
from math import dist, hypot
from pathlib import Path
from random import Random
import json
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from crowded_regain import MOVEMENT, dot, movement_options, warning
from evaluate_inkling import DecisionCache, simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from fit_crowded_regain_warning import OUT as STUDY, fixtures
from lead_contact_policy import decide
from match_store import load_match, save
from sampling_protocol import defense_sampler, policy_id
from short_pass_projection import UNIT

OUT=STUDY/"reacting-action-values"
HORIZON=300


def openings(rows,seed,model):
    possible=[]
    last=-20
    for i,row in enumerate(rows[:-HORIZON]):
        if i-last<12 or row["reply"] not in MOVEMENT:continue
        f=warning(row["state"],model)
        if f is None:continue
        last=i
        alt=movement_options(row["state"],f)["inside"]
        if row["reply"]!=alt:possible.append((i,f,alt))
    Random(seed+81907).shuffle(possible)
    chosen=[]
    for i,f,alt in possible:
        if all(abs(i-old[0])>=HORIZON for old in chosen):chosen.append((i,f,alt))
        if len(chosen)==3:break
    return sorted(chosen,key=lambda item:item[0])


def parameters(f,key,alt):
    side=(f["body"][0]-f["ball"][0],f["body"][1]-f["ball"][1])
    source=UNIT.get(key,UNIT.get(f["heading"],(0.,0.)))
    shoulder=UNIT.get(alt,(0.,0.))
    return dict(carrier=int(f["side"]==1),goal_side_m=round(dot(side,f["to_goal"]),2),
        goal_line_m=round(f["depth"],1),centrality_m=round(abs(f["ball"][1]),1),gap=round(f["gap"],2),
        opponent_gap=round(dist(f["enemy"],f["ball"]),2),rival_at_contact=round(f["room"],2),
        speed=round(hypot(*f["v"]),2),sprint=int(f["sprint"]),original_to_ball=round(dot(source,f["toward"]),2),
        alternative_to_ball=round(dot(shoulder,f["toward"]),2),turn=round(dot(source,shoulder),2),
        brief=round(f["risk"],3),early=round(f["early"],3))


def engine(path,group):
    from football_loop import state
    game=load_match(path);rows=game["decisions"];fs=game["features"];seed=game["seed"]
    model=json.loads((STUDY/"warning.json").read_text())
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        policy=policy_id(defense_sampler(fs,system,cp),system)
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy,text)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(pair):return ask(pair[0]["content"],pair[1]["content"])
    records=[]
    try:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0];j=0
                for t,f,alt in openings(rows,seed,model):
                    while j<t:
                        raw=env.step(ids[rows[j]["action"]])[0][0];j+=1
                    assert state(raw,game["view"],fs)==rows[t]["state"]
                    snap=env.get_state();arms={}
                    for name in ("usual","inside"):
                        env.set_state(snap);hist=rows[:t];obs=raw;buttons=[];gf=ga=0;secured=streak=0
                        dangerous=0;first=None;outlet=False
                        for i in range(t,t+HORIZON):
                            s=state(obs,game["view"],fs)
                            if name=="usual":
                                assert s==rows[i]["state"];key=rows[i]["reply"]
                            else:
                                row=dict(frame=i,state=s);hist.append(row)
                                key=decide(dict(game,decisions=hist),i,choose)
                                if i==t:
                                    assert key==rows[t]["reply"];key=alt
                                row.update(reply=key,action=keys[key])
                            buttons.append(key);obs=env.step(ids[keys[key]])[0][0]
                            gf,ga=[int(v)-u for v,u in zip(obs["score"],rows[t]["state"]["score"])]
                            if i-t<30 and first is None and int(obs["game_mode"])==0:
                                team=int(obs["ball_owned_team"])
                                streak=streak+1 if team==0 else 0
                                secured|=int(streak>=5)
                                dangerous|=int(team==1 and obs["ball"][0]<-.68 and abs(obs["ball"][1])<.24)
                                outlet|=(team==0 and int(obs["ball_owned_player"])!=f["shirt"] and secured)
                            if (gf or ga) and first is None:first=i+1-t
                        end=state(obs,game["view"],fs);end_hash=state_hash(end)
                        if name=="usual":assert end==rows[t+HORIZON]["state"]
                        else:
                            env.set_state(snap)
                            for key in buttons:obs=env.step(ids[keys[key]])[0][0]
                            assert state_hash(state(obs,game["view"],fs))==end_hash
                        arms[name]=dict(gf=gf,ga=ga,first_goal_ticks=first,secure=secured,danger=dangerous,
                            outlet=bool(outlet),actions="".join(buttons),end_hash=end_hash)
                    env.set_state(snap)
                    records.append(dict(seed=seed,tick=t,usual=rows[t]["reply"],inside=alt,
                        x=parameters(f,rows[t]["reply"],alt),state_hash=state_hash(rows[t]["state"]),arms=arms))
            finally:env.close()
    finally:db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=records))


def main():
    OUT.mkdir(exist_ok=True)
    src=fixtures()
    groups={"train":src["train"][:60],"tune":src["train"][60:90],"held":src["held"][40:]}
    frozen_json(OUT/"design.json",dict(groups={k:[p.name for p in v] for k,v in groups.items()},horizon_ticks=HORIZON,
        method="Draw up to three non-overlapping live warnings per hard match without seeing outcomes. Compare the usual button with one initial movement toward the goal-side shoulder. Inkling independently chooses every subsequent action for thirty seconds from the resulting state. Replay both native trajectories. Train short outcome-based policies on train, choose on tune, evaluate once on held."))
    fs=json.loads((groups["train"][0].parent/"features.json").read_text())
    cp=(groups["train"][0].parent/"sampler-checkpoint.txt").read_text().strip()
    cache=DecisionCache(CACHE,"",cp)
    for key in ("hard_defense_rl","receipt_outlet"):
        cfg=fs.get("passing_target_comparison",{})
        if cfg.get(key,{}).get("sampler"):
            sysmsg=cfg[key+"_system"]
            cache.specialists[sysmsg]=DecisionCache(CACHE,sysmsg,cfg[key]["sampler"])
    try:
        for group,paths in groups.items():
            records=collect(paths,group,cache,OUT,__file__)
            totals={}
            for arm in ("usual","inside"):
                totals[arm]={k:sum(r["arms"][arm][k] for r in records) for k in ("gf","ga","secure","danger","outlet")}
            save(OUT/(group+".json"),dict(opportunities=len(records),totals=totals))
            print(group,len(records),totals,flush=True)
    finally:
        cache.db.close()
        for client in cache.specialists.values():client.db.close()


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
