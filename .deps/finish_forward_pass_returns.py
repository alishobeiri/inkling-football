"""Play matched native forward-pass and carry decisions to the final whistle."""
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import sys

from audit_pre_receipt_motion import groups
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from lead_contact_policy import decide
from learn_forward_loft import OUT as LOFT
from match_store import load_match,save
from play_crowded_warning import read
from sampling_protocol import policy_id,defense_sampler

OUT=LOFT/"final-whistle-returns"
SPLITS={"screen":"reference","first":"reference","second":"student"}


def engine(path,group):
    from football_loop import state
    from forecast_remaining_hard_goals import snapshot
    file=path.name.replace("match-","seed-")
    if group=="random":
        src=LOFT/"unfiltered-return-samples"/group/file
    else:
        mode=SPLITS[group];src=LOFT/(mode+"-replay")/(mode+"-"+group)/file
    forks=[r for r in read(src)["records"] if r["chosen"]=="h"]
    dest=OUT/group/file
    if not forks:
        save(dest,dict(records=[]));return
    g=load_match(path);rows=g["decisions"];fs=g["features"];seed=g["seed"]
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        policy=policy_id(defense_sampler(fs,system,cp),system)
        value=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy,text)).fetchone()
        if value:return json.loads(value[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(messages):return ask(messages[0]["content"],messages[1]["content"])
    result=[]
    try:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                obs=env.reset()[0];cursor=0
                for case in forks:
                    start=case["tick"];short=case["arms"]["read"]
                    assert case["chosen"]=="h" and case["tag"]["original"]=="6" and len(short["buttons"])==300
                    for r in rows[cursor:start]:obs=env.step(ids[r["action"]])[0][0]
                    assert state(obs,12,fs)==rows[start]["state"]
                    snap=env.get_state();cursor=start
                    history=rows[:start];game=dict(g,decisions=history);buttons=[];hashes={};after=None
                    for i in range(start,len(rows)):
                        s=state(obs,12,fs)
                        if i==start+300:
                            assert state_hash(s)==short["end_hash"]
                            after={"current":snapshot(rows[i]["state"]),"loft":snapshot(s)}
                        if (i-start)%150==0:hashes[i]=state_hash(s)
                        row=dict(frame=i,state=s);history.append(row)
                        key=decide(game,i,choose)
                        if i==start:assert key==rows[i]["reply"]=="6";key=case["chosen"]
                        if i-start<300:assert key==short["buttons"][i-start]
                        row.update(reply=key,action=keys[key]);buttons.append(key)
                        batch,_,done,_=env.step(ids[keys[key]]);obs=batch[0];assert done==(i==3000)
                    final=state(obs,12,fs);assert len(rows)==3001
                    # Re-run all chosen native buttons from the identical snapshot, checking intermediate states.
                    env.set_state(snap);obs=env.unwrapped.observation()[0]
                    for i,key in enumerate(buttons,start):
                        if i in hashes:assert hashes[i]==state_hash(state(obs,12,fs))
                        batch,_,done,_=env.step(ids[keys[key]]);obs=batch[0];assert done==(i==3000)
                    assert state(obs,12,fs)==final
                    result.append(dict(seed=seed,tick=start,at_start=rows[start]["state"]["score"],current=g["score"],
                        loft=final["score"],short={a:{k:case["arms"][a][k] for k in ("gf","ga","own_half_loss","advanced","outlet")} for a in ("current","read")},
                        buttons="".join(buttons),verified_ticks=len(buttons),end_hash=state_hash(final),after_30s=after))
                    env.set_state(snap);obs=env.unwrapped.observation()[0]
                for r in rows[cursor:]:
                    batch,_,done,_=env.step(ids[r["action"]]);obs=batch[0]
                assert done and state(obs,12,fs)==g["final_state"]
            finally:env.close()
    finally:db.close()
    save(dest,dict(records=result))


def run(random_only=False,second_tail=False):
    OUT.mkdir(exist_ok=True);gs=groups()
    frozen_json(OUT/"design.json",dict(splits=SPLITS,objective=
        "Take every verified opening from the earlier 30-second paired loft trials. Verify both original opening keys and all 300 alternative buttons, keep Inkling reacting with its ordinary selected policy thereafter, and replay every alternative to full time. Report terminal differences from the same starting score. Multiple openings in a fixture are separate counterfactuals, never independent full matches. Train on the first reference set, tune on the second reference set, and test learned scoring on the non-reference opportunity set without using its results to set any thresholds."))
    p=gs["screen"][0];cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    fc=read(p.parent/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if fc.get(k,{}).get("sampler"):
            system=fc[k+"_system"];cache.specialists[system]=DecisionCache(CACHE,system,fc[k]["sampler"])
    try:
        if second_tail:
            collect(gs["second"][20:],"second",cache,OUT,__file__)
            return
        for stage in (["random"] if random_only else SPLITS):
            if stage=="random":
                from time import monotonic,sleep
                end=monotonic()+1200
                while not all((LOFT/"unfiltered-return-samples"/stage/p.name.replace("match-","seed-")).exists() for p in gs[stage]):
                    if monotonic()>end:raise TimeoutError("Unfiltered terminal branches are missing")
                    sleep(3)
            records=collect(gs[stage],stage,cache,OUT,__file__)
            gf=sum(r["loft"][0]-r["current"][0] for r in records);ga=sum(r["loft"][1]-r["current"][1] for r in records)
            result=dict(cases=len(records),fixtures=len({r["seed"] for r in records}),goals_for_delta=gf,goals_against_delta=ga,
                verified_ticks=sum(r["verified_ticks"] for r in records))
            save(OUT/(stage+".json"),result);print(stage,result,flush=True)
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:run("--random" in sys.argv,"--second-tail" in sys.argv)
