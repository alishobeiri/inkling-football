"""Test a field-third and pass-type lookup table against the nearest short pass."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import numpy as np

from compare_clean_defenses import frozen_json
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match,save
from measured_pass_value import estimate,zone
from paired_pass_returns import OUT
from replay_outlet_afterstates import files,HISTORY

TYPES=("near-p","near-l","near-h","other-p","other-l","other-h")
SHRINK=10


def data(stages):
    result=[]
    for stage in stages:
        for p in files(stage):
            r=json.loads((OUT/stage/p.name.replace("match-","seed-")).read_text())["records"]
            result.extend(r)
    assert len({r["seed"] for r in result})==len(result)
    return result


def net(arm,horizon):
    gf,ga=arm[horizon]
    return gf-ga


def design():
    frozen_json(OUT/"scoring-rule.json",dict(
        model="Arithmetic mean of measured 30-second goal differences for the nearest short pass by field third, plus the paired difference for this pass type and heading class. Shrink each zone/action cell by ten observations toward its across-zone mean, and the across-zone advantage by ten observations toward zero. Equal predictions prefer the reference. Freeze the table before reading fresh outcomes.",
        validation="Choose among six options at 30s on 40 reserved matches, and among the one prospectively selected pair actually run to full time per match. Report paired effects and a 95% match-bootstrap interval. Count changes of sign across horizons among non-tied pairs separately."))


def training():
    design()
    cases=data(HISTORY)
    buckets=defaultdict(list);overall=defaultdict(list);refs=defaultdict(list)
    for r in cases:
        z=zone(r["x"]);ref=net(r["arms"][0],"thirty");refs[z].append(ref)
        for index,o in enumerate(r["arms"]):
            t=TYPES[index];assert t[-1]==o["kick"]
            diff=net(o,"thirty")-ref
            buckets[z,t].append(diff);overall[t].append(diff)
    all_refs=[v for sub in refs.values() for v in sub]
    table=dict(training_seeds=sorted(r["seed"] for r in cases),zones={})
    for z in ("defence","middle","attack"):
        n=len(refs[z]);base=(sum(refs[z])+SHRINK*np.mean(all_refs))/(n+SHRINK)
        cell=dict(baseline=float(base),positions=n,actions={})
        for t in TYPES:
            prior=sum(overall[t])/(len(overall[t])+SHRINK)
            sample=buckets[z,t]
            cell["actions"][t]=dict(n=len(sample),advantage=(sum(sample)+SHRINK*prior)/(len(sample)+SHRINK))
        table["zones"][z]=cell
    frozen_json(OUT/"table.json",table)
    print("table",len(cases),[(k,v["positions"]) for k,v in table["zones"].items()],flush=True)


def effect(pairs):
    a=np.asarray(pairs,dtype=float)
    rng=np.random.default_rng(6921);rep=a[rng.integers(0,len(a),(10000,len(a)))].mean(axis=1)
    return dict(matches=len(a),total=int(a.sum()),mean=float(a.mean()),sd=float(a.std(ddof=1)),
                interval=np.quantile(rep,[.025,.975]).tolist(),
                improved=int((a>0).sum()),equal=int((a==0).sum()),worse=int((a<0).sum()))


def evaluate():
    table=json.loads((OUT/"table.json").read_text());cases=data(("fresh",))
    assert len(cases)==40 and not set(table["training_seeds"]).intersection(r["seed"] for r in cases)
    picked=defaultdict(list);random=defaultdict(list);outcomes=defaultdict(lambda:[0,0]);all_obs=[]
    changed=defaultdict(int)
    for r in cases:
        arms=r["arms"];ref=arms[0];z=zone(r["x"]);alt=r["full_comparison"]
        values=[estimate(table,z,i<3,o["kick"]) for i,o in enumerate(arms)]
        for h in ("ten","thirty","final"):
            allowed=[0,alt] if h=="final" else list(range(len(arms)))
            idx=max(allowed,key=lambda j:values[j])
            picked[h].append(net(arms[idx],h)-net(ref,h))
            changed[h]+=idx!=0
            random[h].append(net(arms[alt],h)-net(ref,h))
            for policy,o in (("ranked",arms[idx]),("reference",ref)):
                for j,v in enumerate(o[h]):outcomes[policy+"_"+h][j]+=v
        all_obs.append(dict(seed=r["seed"],tick=r["tick"],phase=z,alternate=TYPES[alt],
            ranked_value=values,ten=random["ten"][-1],thirty=random["thirty"][-1],final=random["final"][-1]))
    both=[(a,b) for a,b in zip(random["thirty"],random["final"]) if a and b]
    signs=dict(both_nonzero=len(both),same=sum(a*b>0 for a,b in both),opposite=sum(a*b<0 for a,b in both),
               tied_at_30_nonzero_final=sum(a==0 and b!=0 for a,b in zip(random["thirty"],random["final"])))
    short=np.asarray(random["thirty"],float);final=np.asarray(random["final"],float)
    correlation=None
    if short.std() and final.std():
        correlation=float(np.corrcoef(short,final)[0,1])
    result=dict(matches=len(cases),training=len(table["training_seeds"]),changed=changed,outcomes=outcomes,
             ranked_vs_reference={h:effect(v) for h,v in picked.items()},
             random_alternative_vs_reference={h:effect(v) for h,v in random.items()},signs=signs,
             correlation_30s_full_time=correlation,positions=all_obs)
    save(OUT/"held-out.json",result)
    print("measured",dict(outcomes),dict(changed),result["ranked_vs_reference"],signs,flush=True)


def verify(path,stage="fresh",source=OUT,all_arms=False):
    from football_loop import state
    from evaluate_inkling import simulator_slot
    g=load_match(path);rs=g["decisions"];fs=g["features"]
    [r]=json.loads((source/stage/path.name.replace("match-","seed-")).read_text())["records"]
    initial=rs[r["tick"]]["state"];results=[]
    with simulator_slot():
        for idx in (range(len(r["arms"])) if all_arms else (0,r["full_comparison"])):
            trial,keys,ids=setup(g,path);o=r["arms"][idx]
            try:
                obs=trial.reset()[0]
                for row in rs[:r["tick"]]:obs=trial.step(ids[row["action"]])[0][0]
                assert state(obs,12,fs)==initial
                assert o["buttons"][0]==o["aim"]
                for age,key in enumerate(o["buttons"],1):
                    obs,_,done,_=trial.step(ids[keys[key]])
                    if str(age) in o["checks"]:
                        assert state_hash(state(obs[0],12,fs))==o["checks"][str(age)]
                    if age in (100,300):
                        label="ten" if age==100 else "thirty"
                        assert o[label]==[int(obs[0]["score"][k])-initial["score"][k] for k in (0,1)]
                if o["final"] is None:
                    assert age==300
                else:
                    assert done and age+r["tick"]==len(rs)
                    assert o["final"]==[int(obs[0]["score"][k])-initial["score"][k] for k in (0,1)]
                results.append(idx)
            finally:trial.close()
    return dict(seed=g["seed"],verified=results)


if __name__=="__main__":
    if sys.argv[1]=="design":design()
    elif sys.argv[1]=="train":training()
    elif sys.argv[1]=="verify":
        with ProcessPoolExecutor(max_workers=3) as pool:
            checked=list(pool.map(verify,files("fresh")))
        save(OUT/"full-time-verified.json",checked)
        print("verified",len(checked)*2,"full-time branches",flush=True)
    else:evaluate()
