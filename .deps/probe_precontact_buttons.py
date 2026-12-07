"""Replay early pass, clearance, sliding challenge and sprint release where the live state permits them."""
import json
from concurrent.futures import ProcessPoolExecutor

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from precontact_release import options
from probe_lead_receptions import OUT as PARENT,HORIZON,files,starts

OUT=PARENT/"precontact-buttons"


def rollout(env,ids,keys,game,tick,key):
    rows=game["decisions"];score=rows[tick]["state"]["score"];active=rows[tick]["state"]["active"]
    first_mode=0;own=opp=box=streak=0;secure=regained=lost=teammate=False
    for j in range(HORIZON):
        k=key if j==0 else rows[tick+j]["reply"]
        raw=env.step(ids[keys[k]])[0][0]
        mode=int(raw["game_mode"])
        if not first_mode and mode:first_mode=mode
        if not first_mode and list(raw["score"])==score:
            side=int(raw["ball_owned_team"]);shirt=int(raw["ball_owned_player"])
            if j<30:
                own+=side==0;opp+=side==1
                streak=streak+1 if side==0 else 0
                secure|=streak>=5
                lost|=regained and side==1
                regained|=side==0
                teammate|=not lost and side==0 and shirt!=active
            box+=side==1 and raw["ball"][0]<-.68 and abs(raw["ball"][1])<.24
    gf,ga=[int(v)-b for v,b in zip(raw["score"],score)]
    return dict(gf=gf,ga=ga,secure=bool(secure),regained=bool(regained),lost=bool(lost),teammate=bool(teammate),
                own=own,opp=opp,box=int(box),restart=first_mode),raw


def run(job):
    from football_loop import state
    group,path=job;dest=OUT/group/path.name
    if dest.exists():return
    game=load_match(path);rs=game["decisions"];chosen,_=starts(game);cases={}
    for i,f in chosen.items():
        opts=options(rs[i]["state"],f)
        if opts:cases[i]=(f,opts)
    records=[]
    if cases:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0]
                for i,r in enumerate(rs[:max(cases)+1]):
                    if i in cases:
                        f,opts=cases[i]
                        assert state(raw,game["view"],game["features"])==r["state"]
                        snap=env.get_state();arms={}
                        for k in (r["reply"],*opts):
                            env.set_state(snap);arms[k],end=rollout(env,ids,keys,game,i,k)
                            if k==r["reply"]:assert state(end,game["view"],game["features"])==rs[i+HORIZON]["state"]
                        records.append(dict(seed=game["seed"],tick=i,usual=r["reply"],phase=f["side"],opts=opts,
                            gap=f["gap"],depth=f["depth"],pressure=f["pressure"],arms=arms))
                        env.set_state(snap)
                    raw=env.step(ids[r["action"]])[0][0]
            finally:env.close()
    save(dest,dict(records=records))


if __name__=="__main__":
    groups=files()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(groups={g:[p.name for p in ps] for g,ps in groups.items()},
        method="Use the same precontact windows as the directional ranking. Offer only an onside available outlet, a "
        "forward clearance of at least eight metres, a close slide outside our penalty area with no nearer teammate, "
        "or releasing an active sprint near contact. Compare each to the actual movement on the identical snapshot. "
        "Record the eight-second goal return, secure recoveries, physical possession and first restart. Compare only "
        "on eligible paired windows. Freeze the action using the development games, then check it on validation."))
    jobs=[]
    for g,ps in groups.items():
        (OUT/g).mkdir(exist_ok=True);jobs.extend((g,p) for p in ps)
    with ProcessPoolExecutor(3) as pool:list(pool.map(run,jobs))
