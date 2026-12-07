"""Isolate the requested pass and the direction used while its kick animation is pending."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_short_pass_aim import observer, read_kick
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_evals import check, read, verified_game
from match_store import save
from pass_release_direction import near_passer
from pass_release_routes import route
from passing_targets import held_key
from short_pass_projection import UNIT
from trace_first_control_in_our_box import FIXTURES
from trace_our_last_pass_before_a_concession import OUT


def outfield_options(state):
    options=[]
    for direction in UNIT:
        r=route(state,direction,"p")
        if r and r["shirt"] and not r["offside"] and r["gain"]>=-3 and r["room"]>=2 and r["lane"]>=1.5:
            value=min(8,r["lane"])+.4*min(9,r["room"])+.06*min(20,r["gain"])
            options.append((value,direction,r["shirt"]))
    return sorted(options,reverse=True)


def replay(job):
    path,record=job
    api=observer()
    from football_loop import state
    seed=record["seed"]
    g=verified_game(path.parent,seed)
    rows=g["decisions"]
    t,=record["matching_requests"]
    start=rows[t]["state"]
    shirt=start["active"]
    aim=held_key(start)
    _,wide,teammate=outfield_options(start)[0]
    check(rows[t]["reply"]=="p" and start["possession"]==[0,shirt],"Wrong ground pass")
    steps=min(80,len(rows)-t)
    original=[r["reply"] for r in rows[t:t+steps]]
    with simulator_slot(), TemporaryDirectory() as tmp:
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]
            for r in rows[:t]:
                raw=env.step(ids[r["action"]])[0][0]
            check(state(raw,g["view"],g["features"])==start,"Different initial passer")
            snap=env.get_state()
            arms={}
            for mode in ("usual","hold_initial_aim","turn_then_pass","wait"):
                rep=[]
                for repeat in range(2):
                    env.set_state(snap)
                    s=start
                    states=[]
                    changes=[]
                    pending=True
                    log=Path(tmp)/(mode+str(repeat))
                    check(api.football_audit_open(bytes(log))==0,"Cannot record physical kick")
                    try:
                        for j,key in enumerate(original):
                            pending = pending and j<=12 and s["score"]==start["score"] and near_passer(s,shirt)
                            if mode=="wait" and j==0:
                                key="5"
                            if mode=="turn_then_pass" and j==0:
                                key=wide
                            if mode=="turn_then_pass" and j==1:
                                pending = pending and s["possession"]==[0,shirt] and held_key(s)==wide
                                if pending:
                                    key="p"
                            if (mode in ("hold_initial_aim","turn_then_pass") and j>=1+int(mode=="turn_then_pass")
                                and pending and key in (*UNIT,"5")):
                                key=aim if mode=="hold_initial_aim" else wide
                            if key!=original[j]:
                                changes.append([j,key])
                            api.football_audit_step(j)
                            s=state(env.step(ids[keys[key]])[0][0],g["view"],g["features"])
                            if mode=="usual":
                                expected=rows[t+j+1]["state"] if t+j+1<len(rows) else g["final_state"]
                                check(s==expected,"Original goalward pass differs from match")
                            states.append(s)
                    finally:
                        api.football_audit_open(None)
                    physical=read_kick(log,shirt)
                    first=None
                    for j,s in enumerate(states,1):
                        if s["score"]!=start["score"] or s["mode"]!="normal":
                            break
                        if s["possession"][0]>=0 and s["possession"]!=[0,shirt]:
                            first=dict(step=j,owner=s["possession"])
                            break
                    rep.append(dict(changes=changes,physical=physical,first_other_control=first,
                                    conceded=states[-1]["score"][1]-start["score"][1],scored=states[-1]["score"][0]-start["score"][0]))
                check(rep[0]==rep[1],"Pass target or outcome changed between identical native replays")
                arms[mode]=rep[0]
            check(arms["usual"]["conceded"]==1 and arms["usual"]["physical"]["release"]==0,
                  "Recorded keeper-targeted concession not reproduced")
        finally:
            env.close()
    return dict(seed=seed,tick=t,passer=shirt,initial_aim=aim,outfield_aim=wide,estimated_outfielder=teammate,arms=arms)


def main():
    paths={int(Path(v).stem[6:]):Path(v) for v in read(FIXTURES)["fixtures"]}
    selected=[r for r in read(OUT/"results.json")["cases"] if r["physical_kick"]["action"]=="short pass"
              and r["target"] and r["target"]["release"]==0 and not r["physical_kick"]["later_contacts"]]
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(replay,[(paths[r["seed"]],r) for r in selected]))
    save(OUT/"paired-ground-passes.json",dict(method="Select direct, untouched short-pass concessions aimed "
         "at the keeper. Change the initial input or the pending aim, then follow the same recorded controls "
         "for eight seconds and verify physical targets in two native runs.",records=rows))
    print(rows,flush=True)


if __name__=="__main__":
    main()
