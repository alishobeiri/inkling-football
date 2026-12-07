"""Track what happens after the first recovered touch in every paired defensive replay."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from audit_pre_receipt_motion import groups
from coach_defensive_examples import OUT as COACH,wait_for
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from learn_hard_defensive_examples import OUT
from match_store import load_match,save
from play_crowded_warning import read


def summarize(states,score):
    home_control=None
    lost_again=None
    stable=None
    streak=0
    stopped=False
    goals=[]
    last=score
    for t,z in enumerate(states,1):
        if z["score"][1]>last[1]:goals.append(t)
        last=z["score"]
        if z["mode"]!="normal" or z["score"]!=score:stopped=True
        if stopped:continue
        side=z["possession"][0]
        if home_control is None:
            if side!=0:continue
            home_control=t
        if side==1 and stable is None and lost_again is None:lost_again=t
        if lost_again is None:
            streak=streak+1 if side==0 else 0
            if streak==5 and stable is None:stable=t
    return dict(first=home_control,secured=stable,lost_before_settling=lost_again,goals=goals,
                goal_after_first=bool(goals and home_control is not None and home_control<goals[0]),
                goal_after_secured=bool(goals and stable is not None and stable<goals[0]))


def one(job):
    from football_loop import state
    stage,p=job;dest=OUT/"secured"/stage/p.name
    if dest.exists():return read(dest)
    fname=p.name.replace("match-","seed-")
    rs=read(OUT/stage/fname)["records"];result=[]
    if rs:
        extra={r["tick"]:r for r in read(COACH/stage/fname)["records"]}
        g=load_match(p);rows=g["decisions"];cfg=g["features"]
        with simulator_slot():
            env,keys,ids=setup(g,p)
            try:
                raw=env.reset()[0];cursor=0
                for r in rs:
                    t=r["tick"];alt=r if r["chosen"]!=r["tag"]["original"] else extra.pop(t)
                    for row in rows[cursor:t]:raw=env.step(ids[row["action"]])[0][0]
                    cursor=t
                    assert state(raw,12,cfg)==rows[t]["state"]
                    snap=env.get_state();out={}
                    for name,arm in (("current",r["arms"]["current"]),("alternative",alt["arms"]["read"])):
                        env.set_state(snap);states=[]
                        for key in arm["buttons"]:
                            raw=env.step(ids[keys[key]])[0][0]
                            states.append(dict(mode="normal" if raw["game_mode"]==0 else "restart",
                                score=list(map(int,raw["score"])),possession=[int(raw["ball_owned_team"]),int(raw["ball_owned_player"])]))
                        assert state_hash(state(raw,12,cfg))==arm["end_hash"]
                        z=summarize(states,rows[t]["state"]["score"])
                        assert z["first"]==arm["regain_tick"] and len(z["goals"])==arm["ga"]
                        out[name]=z
                    result.append(dict(seed=g["seed"],tick=t,tag=r["tag"],factual=r["chosen"],arms=out))
                    env.set_state(snap);raw=env.unwrapped.observation()[0]
                assert not extra
            finally:env.close()
    save(dest,result);return result


def main():
    stages={}
    for stage in ("screen","second"):
        wait_for(COACH/(stage+"-results.json"))
        folder=OUT/"secured"/stage
        folder.mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            rows=[r for batch in pool.map(one,[(stage,p) for p in groups()[stage]]) for r in batch]
        coached={(r["seed"],r["tick"]):r["coached"] for r in read(COACH/(stage+"-outcomes.json"))}
        arms={k:Counter() for k in ("current","factual","coached","always_example")}
        for r in rows:
            original=r["tag"]["original"]
            for k,button in (("current",original),("factual",r["factual"]),("coached",coached[r["seed"],r["tick"]]),
                             ("always_example",r["tag"]["alternative"])):
                z=r["arms"]["current" if button==original else "alternative"]
                arms[k].update(regained=z["first"] is not None,regained_3s=z["first"] is not None and z["first"]<=30,
                    secured=z["secured"] is not None,secured_3s=z["secured"] is not None and z["secured"]<=30,
                    lost_before_settling=z["lost_before_settling"] is not None,goals=len(z["goals"]),
                    after_first=z["goal_after_first"],after_secured=z["goal_after_secured"])
        stages[stage]=dict(n=len(rows),arms=arms)
        print(stage,stages[stage],flush=True)
    save(OUT/"secured-recoveries.json",stages)


if __name__=="__main__":main()
