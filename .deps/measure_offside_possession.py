"""Connect native offside calls to open-play possession spells on the same match seeds."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
import numpy as np
from label_offside_attempts import OUT
from match_store import load_match,save

def fixture(args):
    stage,level,mode,seed=args
    g=load_match(stage/level/mode/f"match-{seed}.json");rows=g["decisions"]
    referee=json.loads((stage/"referee"/f"{level}-{mode}-match-{seed}.json").read_text())
    calls={e["decision"] for e in referee["offsides"] if e["awarded_to"]==1}
    count=Counter(matches=1,offsides=len(calls));durations=[]
    team=None;start=last=None
    def finish(reason):
        if team!=0:return
        length=last-start+1
        durations.append(length)
        count["possessions"]+=1;count["retained_ticks"]+=length
        count["five_seconds"]+=length>=50;count["ended_"+reason]+=1
    prev_score=None
    for t,r in enumerate(rows):
        assert r["frame"]==t
        s=r["state"]
        if s["mode"]!="normal" or prev_score is not None and s["score"]!=prev_score:
            if t-1 in calls:reason="offside"
            elif s["score"]!=prev_score:reason="score"
            else:reason="stoppage"
            finish(reason);team=None;start=last=None
        prev_score=s["score"]
        if s["mode"]!="normal":continue
        side=s["possession"][0]
        if side<0:continue
        count["controlled_ours" if side==0 else "controlled_theirs"]+=1
        if team!=side:
            finish("opponent_control")
            team=side;start=t
        last=t
    finish("full_time")
    assert sum(durations)==count["retained_ticks"] and count["ended_offside"]<=len(calls)
    return level,mode,seed,count

def metrics(c):
    return dict(mean_spell_s=c["retained_ticks"]/(10*c["possessions"]),share_pct=100*c["controlled_ours"]/(c["controlled_ours"]+c["controlled_theirs"]),
                five_second_spells_pct=100*c["five_seconds"]/c["possessions"],offside_ended_per_100=100*c["ended_offside"]/c["possessions"],
                turnovers_per_100=100*c["ended_opponent_control"]/c["possessions"],retained_seconds_per_game=c["retained_ticks"]/(10*c["matches"]),
                offsides_per_game=c["offsides"]/c["matches"])
def summary(fixtures):
    rng=np.random.default_rng(24971)
    totals={m:sum((g[m] for g in fixtures.values()),Counter()) for m in ("usual","guard")}
    cluster_ids=np.array([seed for _,seed in fixtures])
    _,cluster_index=np.unique(cluster_ids,return_inverse=True)
    sizes=np.bincount(cluster_index)
    draws=[rng.choice(np.flatnonzero(sizes==n),size=(6000,int(np.sum(sizes==n))),replace=True)
           for n in np.unique(sizes)]
    deltas={}
    for k in metrics(totals["usual"]):
        diffs=np.array([metrics(g["guard"])[k]-metrics(g["usual"])[k] for g in fixtures.values()])
        cluster_totals=np.bincount(cluster_index,weights=diffs)
        sampled=sum(cluster_totals[indices].sum(axis=1) for indices in draws)/len(diffs)
        deltas[k]=dict(mean=round(float(np.mean(diffs)),3),ci95=np.quantile(sampled,[.025,.975]).round(3).tolist(),
                       improved_games=int((diffs<0 if k in ("offside_ended_per_100","turnovers_per_100","offsides_per_game") else diffs>0).sum()))
    return dict(arms={m:dict(counts=c,metrics={k:round(v,3) for k,v in metrics(c).items()}) for m,c in totals.items()},paired_match_differences=deltas)
def run(label,stage):
    path=OUT/label;folder=path/stage
    seeds=json.loads((path/"design.json").read_text())["seeds"][stage]
    jobs=[(folder,l,m,s) for l,ss in seeds.items() for s in ss for m in ("usual","guard")]
    fixtures={(l,s):{} for _,l,_,s in jobs}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for l,m,s,c in pool.map(fixture,jobs):fixtures[l,s][m]=c
    groups={l:summary({k:g for k,g in fixtures.items() if k[0]==l or l=="all"}) for l in (*seeds,"all")}
    save(folder/"possession-spells.json",dict(method="Normal play at 10 simulation ticks/second. Spells run from the first to the last controlled tick for a team until opponent control, stoppage or score. Include loose-ball flight only between touches of the same team. Share divides our explicitly controlled ticks by both teams' explicitly controlled ticks. Native-confirmed attacking offsides are assigned to the spell that ends at the whistle. Confidence intervals resample matched seeds, keeping medium and hard observations together whenever they share a seed and preserving the difficulty mix.",groups=groups))
    for l,g in groups.items():print(l,{m:v["metrics"] for m,v in g["arms"].items()},flush=True)
if __name__=="__main__":run(*sys.argv[1:3])
