"""Label first contacts, clean releases, and danger for all eight directions at the same live state."""
from concurrent.futures import ProcessPoolExecutor
import sys,json
from math import hypot

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from lead_touch_odds import inputs
from match_store import load_match,save
from probe_lead_receptions import OUT as PARENT,starts
from qualify_hard_receipt_policy import OUT as RECEIPT
from replicate_scoreless_build_out import OUT as HELD,GROUPS
from short_pass_projection import UNIT
from test_hard_comeback_rl import STUDY as COMEBACK
from test_receipt_outlet_matches import STUDY as OUTLETS
from test_scoreless_build_out import OUT as RECENT

OUT=PARENT/"contact-forecast"
STEPS=30


def files():
    folders=[COMEBACK/g/"trained" for g in ("first","second")]+[OUTLETS/g/"usual" for g in ("development","confirmation")]
    folders += [r/g/"usual" for r in (RECEIPT,RECENT) for g in ("first","second")]
    return {"train":[p for d in folders for p in sorted(d.glob("match-*.json"))],
            "held":[HELD/g/"usual"/f"match-{s}.json" for g,seeds in GROUPS.items() for s in seeds]}


def simulate(env,ids,keys,game,t,key,meet):
    rows=game["decisions"];s=rows[t]["state"];n=s["active"];before=s["score"]
    won=held=danger=first_player=outlet=lost=False;chain=0;first=None;live=True
    for dt in range(1,STEPS+1):
        button=key if dt==1 else rows[t+dt-1]["reply"]
        raw=env.step(ids[keys[button]])[0][0]
        if dt==meet:
            body=raw["left_team"][n];ball=raw["ball"]
            gap=hypot(54.4*(body[0]-ball[0]),83.6*(body[1]-ball[1]))
        live=live and int(raw["game_mode"])==0 and list(raw["score"])==before
        if live:
            side=int(raw["ball_owned_team"]);shirt=int(raw["ball_owned_player"])
            if dt<=12 and side==0:
                won=True
                if first is None:first=shirt
                first_player|=shirt==n
            if won:
                lost|=side==1
                if side==0 and not lost and shirt!=first:outlet=True
            chain=chain+1 if side==0 and not lost else 0
            held|=won and (chain>=5 or outlet)
            danger|=side==1 and raw["ball"][0]<-.68 and abs(raw["ball"][1])<.24
    gf,ga=[int(v)-b for v,b in zip(raw["score"],before)]
    return dict(won=int(won),controlled=int(first_player),held=int(held),outlet=int(outlet),danger=int(danger or ga>0),
                gap=round(float(gap),3),gf=gf,ga=ga),raw


def run(job):
    from football_loop import state
    group,p=job;dest=OUT/group/p.name
    if dest.exists():return
    game=load_match(p);rows=game["decisions"];chosen,_=starts(game);observations=[]
    if chosen:
        with simulator_slot():
            env,keys,ids=setup(game,p)
            try:
                raw=env.reset()[0]
                for t,r in enumerate(rows[:max(chosen)+1]):
                    if t in chosen:
                        assert state(raw,game["view"],game["features"])==r["state"]
                        f=chosen[t];b,x=inputs(rows,t,f);snap=env.get_state();targets={}
                        for k in UNIT:
                            env.set_state(snap);targets[k],end=simulate(env,ids,keys,game,t,k,f["time"])
                            if k==r["reply"]:assert state(end,game["view"],game["features"])==rows[t+STEPS]["state"]
                        observations.append(dict(seed=game["seed"],tick=t,usual=r["reply"],base=b,x=x,targets=targets))
                        env.set_state(snap)
                    raw=env.step(ids[r["action"]])[0][0]
            finally:env.close()
    save(dest,observations)


if __name__=="__main__":
    groups=files()
    ps=[p for paths in groups.values() for p in paths]
    assert len(groups["train"])==160 and len(groups["held"])==40 and len({p.name for p in ps})==200
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(groups={g:[p.name for p in paths] for g,paths in groups.items()},
        method="Fit actual short-horizon contact and possession outcomes for all eight movement directions. Hold "
        "subsequent recorded inputs fixed. A secure arrival requires a recovery inside 1.2 seconds followed by "
        "five consecutive controlled ticks or a different receiving teammate before the next opponent touch. Label "
        "also any deep central opponent possession or conceded goal in three seconds and the measured distance "
        "between the controlled player and the ball at the estimated contact tick. Use only current/past observable "
        "geometry as inputs. Reserve forty different hard seeds for evaluating the action-specific forecasts."))
    jobs=[]
    for g,paths in groups.items():
        (OUT/g).mkdir(exist_ok=True);jobs.extend((g,p) for p in paths)
    with ProcessPoolExecutor(4) as pool:list(pool.map(run,jobs))
