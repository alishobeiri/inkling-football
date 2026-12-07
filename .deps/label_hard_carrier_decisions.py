"""Ask the frozen football reference for its intended button and follow-up on hard Inkling states."""
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,subprocess,sys
from audit_pre_receipt_motion import groups
from benchmark_reference_hard import OUT as BENCH
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from evaluate_tamakeri import SOURCE as REF
from finish_ground_outlet_matches import setup
from fit_carrier_turnover_value import OUT as CARRY
from match_store import load_match,save
from play_crowded_warning import read
from player_context import ACTIONS,ACTION_KEYS
from qualify_inkling import ROOT
OUT=BENCH/"on-policy-carriers"
def engine(path,gname,sample_ticks=None):
    from football_loop import STICKY,state
    from phase_controls import native_controls,options
    g=load_match(path);rows=g["decisions"];seed=g["seed"]
    samples=sample_ticks if sample_ticks is not None else {r["tick"] for r in read(CARRY/(gname+"-examples.json")) if r["seed"]==seed and r["key"]=="6"}
    if not samples:return
    st=native_controls(*options(g["features"]))[2];idx=[st.index(k) for k in STICKY]
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0];hist=deque(maxlen=8)
            for i,row in enumerate(rows[:max(samples)+1]):
                prev=rows[i-1]["action"] if i else "idle"
                obs=dict(raw);obs["sticky_actions"]=[int(raw["sticky_actions"][j]) for j in idx]
                hist.append((obs,ACTIONS.index(prev) if prev in ACTIONS else -1))
                if i in samples and len(hist)==8 and all(a>=0 for o,a in hist):
                    assert state(raw,g["view"],g["features"])==row["state"]
                    print(json.dumps([i,list(hist)],default=lambda v:v.tolist()),flush=True)
                raw=env.step(ids[row["action"]])[0][0]
        finally:env.close()
_MODEL=None
def label(job,output=OUT,script=__file__):
    group,p=job;dest=output/group/p.name
    if dest.exists():return read(dest)
    global _MODEL
    import torch
    torch.set_num_threads(1);sys.path.insert(0,str(REF))
    from football_ikki import Environment
    ref=Environment(dict(limit_steps=3002))
    if _MODEL is None:
        _MODEL=ref.net()(ref);_MODEL.load_state_dict(torch.load(REF/"models/1679.pth",map_location="cpu",weights_only=True));_MODEL.eval()
    rs=[]
    with subprocess.Popen([str(ROOT/".football/bin/python"),"-u",script,"--engine",str(p),group],text=True,stdout=subprocess.PIPE) as sub:
        with torch.inference_mode():
            for line in sub.stdout:
                t,h=json.loads(line);ref.states=[]
                for obs,prior in h:ref.play_info([dict(observation=dict(controlled_players=1,players_raw=[obs]),action=[prior]),None])
                logits,_,_,_=_MODEL.inference(ref.observation(0),None)
                legal=ref.legal_actions(0);ranked=sorted(legal,key=lambda a:logits[a],reverse=True);joint=ranked[0]
                b,a=ref.special_to_actions(joint)
                rs.append(dict(tick=t,button=ACTION_KEYS[int(b)],aim=ACTION_KEYS[int(a)] if a is not None else None,
                               margin=round(float(logits[joint]-logits[ranked[1]]),3)))
        if sub.wait():raise RuntimeError(p)
    save(dest,rs);return rs
def main():
    gs=groups();ps={g:gs[g] for g in ("screen","first","second")}
    OUT.mkdir(exist_ok=True,parents=True)
    frozen_json(OUT/"design.json",dict(groups={g:[p.name for p in paths] for g,paths in ps.items()},method="Replay actual selected-Inkling hard matches and ask the frozen reference what it would do instead of a default own-half forward carry. Use its real eight-observation history including exact executed actions. Skip states where any of the eight previous actions lies outside the reference action set. Keep the reference's joint kick and next-tick aiming direction. Reference labels use no future match observations. They inform experiments and never count as Inkling decisions."))
    results={}
    with ProcessPoolExecutor(3) as pool:
        for g,paths in ps.items():
            (OUT/g).mkdir(exist_ok=True)
            rows=[r for rs in pool.map(label,[(g,p) for p in paths]) for r in rs]
            results[g]=dict(n=len(rows),buttons=Counter(r["button"] for r in rows),paired_kicks=sum(r["aim"] is not None for r in rows))
            print(g,results[g],flush=True)
    save(OUT/"report.json",results)
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
