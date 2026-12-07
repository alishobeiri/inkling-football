"""From the same pressure situation, change only sprint release, then resume the hosted player."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from compare_pass_roles_in_matches import OUT as PRIOR
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match,save
from replay_outlet_afterstates import files
from sampling_protocol import policy_id
from sprint_contested_touch import situation

OUT=PRIOR/"contested-sprint"
HORIZON=300


def selected(g):
    rows=g["decisions"]
    groups={"ours":[],"loose":[]}
    last=-100
    for i,r in enumerate(rows[:-HORIZON]):
        if i-last<20:continue
        facts=situation(rows,i,r["reply"])
        if facts:
            groups[facts["possession"]].append((i,facts))
            last=i
    rng=Random(30601+g["seed"]);picks=[]
    for phase in ("ours","loose"):
        available=[a for a in groups[phase] if all(abs(a[0]-t)>=HORIZON for t,_ in picks)]
        if available:picks.append(rng.choice(available))
    return sorted(picks)


def engine(path,stage):
    from football_loop import state
    from passing_target_comparison import decide
    g=load_match(path);fs=g["features"];rs=g["decisions"]
    picks=dict(selected(g))
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=16384)
    def get(system,text):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def choose(pair):return get(pair[0]["content"],pair[1]["content"])
    records=[]
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            obs=env.reset()[0]
            for i,row in enumerate(rs[:max(picks,default=-1)+1]):
                if i in picks:
                    initial=state(obs,12,fs);assert initial==row["state"]
                    snap=env.get_state();arms={}
                    for name in ("usual","release"):
                        env.set_state(snap)
                        s=initial;hist=rs[:i].copy();buttons=[];check={};owners={};own=0;first=None
                        for dt in range(HORIZON):
                            j=i+dt
                            hist.append(dict(frame=j,state=s))
                            if name=="usual" or dt==0:
                                r=rs[j]
                                assert s==r["state"]
                                hist[-1]=dict(r)
                                key=r["reply"] if name=="usual" else "R"
                            else:
                                key=decide(dict(g,decisions=hist),j,choose)
                            hist[-1].update(reply=key,action=keys[key]);buttons.append(key)
                            raw=env.step(ids[keys[key]])[0][0];s=state(raw,12,fs)
                            if dt<20:
                                own+=s["possession"][0]==0
                                if first is None and s["possession"][0]>=0:first=s["possession"][0]
                            if dt+1 in (1,10,20,100,300):
                                if dt==0 and name=="release":assert "sprint" not in s["sticky"]
                                owners[str(dt+1)]=s["possession"][0]
                                check[str(dt+1)]=state_hash(s)
                        arms[name]=dict(goals=[s["score"][k]-initial["score"][k] for k in (0,1)],owners=owners,
                                        controlled_ticks_first_2s=own,first=first,buttons="".join(buttons),checks=check)
                    records.append(dict(seed=g["seed"],tick=i,facts=picks[i],arms=arms))
                    env.set_state(snap)
                obs=env.step(ids[row["action"]])[0][0]
        finally:env.close();db.close()
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=records))


def report(records):
    stats={}
    for phase in ("all","ours","loose"):
        rows=[r for r in records if phase=="all" or r["facts"]["possession"]==phase]
        stats[phase]={}
        for mode in ("usual","release"):
            s=Counter(cases=len(rows))
            for r in rows:
                a=r["arms"][mode];s.update(goals_for=a["goals"][0],goals_against=a["goals"][1],
                    ours_2s=a["owners"]["20"]==0,theirs_2s=a["owners"]["20"]==1,own_ticks=a["controlled_ticks_first_2s"])
            stats[phase][mode]=s
    return stats


if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3])
    else:
        from dotenv import load_dotenv
        load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
        paths=files("fresh") if sys.argv[1]=="explore" else sorted((PRIOR/"development/usual").glob("match-*.json"))
        assert len(paths)==(40 if sys.argv[1]=="explore" else 20)
        frozen_json(OUT/"probe-design.json",dict(method="Sample at most one controlled and one loose-ball close challenge per game separated by 30 seconds, without inspecting outcomes. In our half the ordinary hosted policy repeats the held direction under sprint, an opponent is within 2.5 m and the ball is within 2 m. Compare a single release-sprint button to the original repeated direction, resuming the identical adaptive hosted player. Check who controls after two seconds and all goals over thirty simulator seconds. Use 40 plus 20 separate existing full matches."))
        cache=DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
        try:recs=collect(paths,sys.argv[1],cache,OUT,__file__)
        finally:cache.db.close()
        stats=report(recs);save(OUT/(sys.argv[1]+".json"),stats);print(stats,flush=True)
