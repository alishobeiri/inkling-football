"""Intervene before a contested loose ball to test whether putting a body in the lane helps."""
from concurrent.futures import ProcessPoolExecutor
from random import Random
import json
from audit_pre_receipt_motion import groups,OUT as STUDY
from compare_clean_defenses import frozen_json
from crowded_regain import MOVEMENT
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from lead_reception import ahead,read,unit
from match_store import load_match,save
from tactical_context import direction

OUT=STUDY/"shoulder-forks"
HORIZON=90
def options(s,key):
    if s["possession"][0]!=-1 or key not in MOVEMENT:return
    f=read(s,include_scoreless=True)
    if not f or f["time"]<2 or f["pressure"]<.3:return
    dx,dy=unit(f["enemy"][0]-f["meet"][0],f["enemy"][1]-f["meet"][1])
    candidates={"ball":direction(f["meet"],f["me"]),"between":direction(ahead(f["meet"],(dx,dy),.85),f["me"])}
    return dict(original=key,**candidates),f

def select(rows,seed):
    possible=[]
    for i,r in enumerate(rows[:-HORIZON]):
        if r["state"]["score"][1]:break
        op=options(r["state"],r["reply"])
        if op and len(set(op[0].values()))>1:possible.append((i,op[0],op[1]))
    Random(seed+48213).shuffle(possible);keep={}
    for i,opts,f in possible:
        if all(abs(i-j)>=HORIZON for j in keep):
            keep[i]=(opts,f)
            if len(keep)==6:break
    return keep

def rollout(env,rows,i,key,keys,ids):
    score=rows[i]["state"]["score"];alive=True;streak=own=opponent=loss=0
    first=None;regain_tick=None;secured_tick=None;box=0
    for j in range(i,i+HORIZON):
        raw=env.step(ids[keys[key] if j==i else rows[j]["action"]])[0][0]
        if alive and j-i<30:
            alive=int(raw["game_mode"])==0 and list(raw["score"])==score
            if alive:
                side=int(raw["ball_owned_team"])
                if side!=-1 and first is None:first=side
                if side==0 and regain_tick is None:regain_tick=j-i+1
                own+=side==0;opponent+=side==1
                if side==1 and regain_tick is not None:loss=1
                streak=streak+1 if side==0 else 0
                if streak>=5 and secured_tick is None:secured_tick=j-i+1
                box|=int(side==1 and raw["ball"][0]<-.68 and abs(raw["ball"][1])<.24)
    return dict(secured=int(secured_tick is not None),owned_first=int(first==0),own_ticks=own,opponent_ticks=opponent,
        regained=int(regain_tick is not None),regained_then_lost=loss,box=box,first_own_tick=regain_tick,
        gf=int(raw["score"][0])-score[0],ga=int(raw["score"][1])-score[1]),raw

def one(job):
    from football_loop import state
    name,p=job;dest=OUT/name/p.name
    if dest.exists():return
    game=load_match(p);rs=game["decisions"];chosen=select(rs,game["seed"]);records=[]
    if chosen:
        with simulator_slot():
            env,keys,ids=setup(game,p)
            try:
                obs=env.reset()[0]
                for i,r in enumerate(rs[:max(chosen)+1]):
                    if i in chosen:
                        assert state(obs,game["view"],game["features"])==r["state"]
                        snapshot=env.get_state();opt,f=chosen[i];outcomes={}
                        for button in dict.fromkeys(opt.values()):
                            env.set_state(snapshot);result,end=rollout(env,rs,i,button,keys,ids)
                            if button==opt["original"]:assert state(end,game["view"],game["features"])==rs[i+HORIZON]["state"]
                            outcomes[button]=result
                        records.append(dict(tick=i,shirt=f["shirt"],keys=opt,metrics={k:outcomes[v] for k,v in opt.items()}))
                        env.set_state(snapshot)
                    obs=env.step(ids[r["action"]])[0][0]
            finally:env.close()
    save(dest,dict(seed=game["seed"],records=records))
def totals(rows):
    return {arm:dict({key:sum(r["metrics"][arm][key] for r in rows) for key in
        ("secured","owned_first","own_ticks","opponent_ticks","regained","regained_then_lost","box","gf","ga")},
        changes=sum(r["keys"][arm]!=r["keys"]["original"] for r in rows)) for arm in ("original","ball","between")}
def main():
    gs=groups();phases={"development":gs["screen"],"confirmation":gs["second"]}
    OUT.mkdir(exist_ok=True,parents=True);frozen_json(OUT/"design.json",dict(phases={k:[p.name for p in ps] for k,ps in phases.items()},
        method="Sample up to six nonoverlapping normal own-half loose-ball approaches per match, before the first concession. On the same native snapshot change just the first button. Compare the requested movement with meeting the projected ball or putting the body 0.85 m toward the approaching opponent. Hold remaining logged controls fixed for nine seconds. Count five-tick secure possession and opponent box entries over three seconds and goals over nine. Require more secure regains, no extra box entries or goals conceded and nondecreasing net goals on each cohort before a live Inkling test."))
    for name,ps in phases.items():
        (OUT/name).mkdir(exist_ok=True)
        with ProcessPoolExecutor(4) as pool:list(pool.map(one,[(name,p) for p in ps]))
        rows=[r for p in ps for r in json.loads((OUT/name/p.name).read_text())["records"]];arms=totals(rows);b=arms["original"]
        ok={a:v["changes"]>=10 and v["secured"]>b["secured"] and v["box"]<=b["box"] and v["ga"]<=b["ga"] and v["gf"]-v["ga"]>=b["gf"]-b["ga"] for a,v in arms.items() if a!="original"}
        report=dict(opportunities=len(rows),arms=arms,passes=ok);save(OUT/(name+".json"),report);print(name,report,flush=True)
if __name__=="__main__":main()
