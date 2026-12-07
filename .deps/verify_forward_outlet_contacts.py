"""Track real kicks and next touches on both branches of the predicted-risk passing trial."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from audit_short_pass_aim import observer
from audit_pre_receipt_motion import groups
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match,save
from probe_forward_carry_outlet import OUT
from play_crowded_warning import read

def contacts(path,n,live,kick_type=4):
    result=[];targets={}
    for line in path.read_text().splitlines():
        tag,*vs=line.split();tick,ms,side,shirt,action=map(int,vs[:5])
        if tick>=live:continue
        if tag=="P":
            targets[(ms,side,shirt)]=int(vs[7]);continue
        if tag=="T":result.append(dict(tick=tick,ms=ms,side=side,shirt=shirt,act=action,touch=int(vs[5]),target=targets.get((ms,side,shirt))))
    first=next((e for e in result if e["side"] or e["shirt"]!=n),None)
    kicked=next((e for e in result if e["tick"]<15 and e["side"]==0 and e["shirt"]==n and e["act"]==kick_type and e["touch"]==0 and (first is None or e["ms"]<first["ms"])),None)
    nxt=next((e for e in result if kicked and e["ms"]>kicked["ms"] and (e["side"] or e["shirt"]!=n)),None)
    return dict(kick=kicked,first=first,after_kick=nxt)
def one(job):
    p,phase,source,*kind=job;dest=source/"physical"/phase/p.name
    if dest.is_file():return read(dest)
    rs=read(source/phase/p.name.replace("match-","seed-"))["records"];out=[]
    if rs:
        api=observer()
        from football_loop import state
        g=load_match(p);rows=g["decisions"]
        with TemporaryDirectory() as folder,simulator_slot():
            env,keys,ids=setup(g,p)
            try:
                raw=env.reset()[0];previous=0
                for r in rs:
                    t=r["tick"]
                    for row in rows[previous:t]:raw=env.step(ids[row["action"]])[0][0]
                    assert state(raw,12,g["features"])==rows[t]["state"]
                    snap=env.get_state();previous=t;arms={}
                    for a in ("current","read"):
                        env.set_state(snap);path=Path(folder)/(str(t)+a);assert api.football_audit_open(bytes(path))==0
                        live=30
                        try:
                            for j,k in enumerate(r["arms"][a]["buttons"]):
                                api.football_audit_step(j);raw=env.step(ids[keys[k]])[0][0]
                                if j<30 and (int(raw["game_mode"])!=0 or list(raw["score"])!=rows[t]["state"]["score"]):
                                    live=min(live,j+1)
                            assert state_hash(state(raw,12,g["features"]))==r["arms"][a]["end_hash"]
                        finally:api.football_audit_open(None)
                        arms[a]=contacts(path,rows[t]["state"]["active"],live,*kind)
                    env.set_state(snap)
                    raw=env.unwrapped.observation()[0]
                    assert state(raw,12,g["features"])==rows[t]["state"]
                    out.append(dict(seed=g["seed"],tick=t,chosen=r["chosen"],receiver=r["tag"]["receiver"],arms=arms))
            finally:env.close()
    save(dest,out);return out
def main(phase,source=OUT,button="p",kick_type=4):
    ps=groups()[phase];assert (source/(phase+".json")).is_file()
    (source/"physical"/phase).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(3) as pool:rs=[r for batch in pool.map(one,[(p,phase,source,kick_type) for p in ps]) for r in batch]
    changed=[r for r in rs if r["chosen"]==button];summary={}
    for a in ("current","read"):
        c=Counter()
        for r in changed:
            z=r["arms"][a];k=z["kick"];n=z["after_kick"];f=z["first"]
            c["short_kick_before_challenge" if button=="p" else "high_kick_before_challenge"]+=k is not None
            c.update(actual_target_matches_prediction=bool(k and k["target"]==r["receiver"]),
                     teammate_next=bool(n and not n["side"]),predicted_teammate_next=bool(n and not n["side"] and n["shirt"]==r["receiver"]),
                     first_other_touch_theirs=bool(f and f["side"]==1))
        summary[a]=c
    result=dict(opportunities=len(rs),changed=len(changed),counts=summary);save(source/("physical-"+phase+".json"),result);print(result,flush=True)
if __name__=="__main__":
    if "--loft-commitment" in sys.argv:
        from test_hard_pass_commitment import OUT as COMMITMENT
        main(sys.argv[1],COMMITMENT,"h",6)
    elif "--early" in sys.argv:
        from probe_early_ground_outlet import OUT as EARLY
        main(sys.argv[1],EARLY)
    else:main(sys.argv[1])
