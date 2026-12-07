"""Test whether historical action values rank the two available first moves after a contested loss."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import csv
import json
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from branch_return_run import collect
from evaluate_inkling import DecisionCache, simulator_slot
from match_store import load_match, save
from phase_controls import native_controls,options,keys_for
from player_context import messages_at
from sampling_protocol import displayed_keys,policy_id
from tactical_context import KEYS
from test_field_value_defense import SOURCE,OUT as PARENT,CACHE
from turnover_heading import after_loss

OUT=PARENT/"first-move-after-loss"
HORIZON=100


@lru_cache(maxsize=1)
def table():
    output={}
    with gzip.open(ROOT/"runs/action-goal-values/actions-by-field-and-heading.csv.gz","rt") as stream:
        for r in csv.DictReader(stream):
            if (r["difficulty"]=="medium" and r["possession"] in ("loose_ball","opponent_carrier") and
                r["action"]==r["heading"] and int(r["decisions"])>=100 and int(r["seeds"])>=10):
                output[r["possession"],int(r["cell"]),r["action"]]=[float(r["score_pct"]),float(r["concede_pct"])]
    return output


def situation(rows,i):
    near=after_loss(rows,i)
    if near is None:
        return None
    s=rows[i]["state"]
    prior=rows[i-1]["state"]
    side,_=s["possession"]
    n=prior["active"]
    age=1
    for j in range(i-2,max(-1,i-9),-1):
        if rows[j]["state"]["possession"]!=[0,n] or rows[j]["state"]["mode"]!="normal":
            break
        age+=1
    bx,by=s["ball"][:2]
    cell=min(15,max(0,int((bx+1)*8))) + 16*min(8,max(0,int((by+.42)*9/.84)))
    return dict(cell=cell,phase="loose_ball" if side==-1 else "opponent_carrier",touch_ticks=age,
                gap=round(near,2), depth=round(bx*54.4,1))


def get_cases(path):
    g=load_match(path)
    controls=keys_for(*options(g["features"]))
    cases=[]
    for i,row in enumerate(g["decisions"][:-HORIZON]):
        f=situation(g["decisions"],i)
        if f is None:continue
        msg=messages_at(g,i)
        try:k=list(displayed_keys(msg[1]["content"],controls))
        except ValueError:continue
        base=row["reply"]
        if len(k)!=2 or base not in k or any(v not in KEYS for v in k):continue
        other=next(v for v in k if v!=base)
        rates=[table().get((f["phase"],f["cell"],controls[v])) for v in (base,other)]
        if not all(rates):continue
        f.update(tick=i,base=base,other=other,seed=g["seed"],base_rate=rates[0],other_rate=rates[1])
        cases.append(f)
    return cases


def engine(path,group):
    from football_loop import football,state
    from evaluate_inkling import SCENARIO
    g=load_match(path);rows=g["decisions"]
    fs=g["features"];keys=keys_for(*options(fs));name,ids,_=native_controls(*options(fs))
    cases={x["tick"]:x for x in get_cases(path)}
    dest=OUT/group/path.name.replace("match-","seed-")
    if not cases:
        save(dest,dict(source=str(path),records=[]))
        return
    endpoints={i+HORIZON for i in cases}
    # Use a shared frozen policy after the single intervention.
    db=sqlite3.connect(CACHE.resolve().as_uri()+"?mode=ro",uri=True)
    cp=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    @lru_cache(maxsize=4096)
    def choose(prompt,obs):
        cached=db.execute("select result from decisions where policy=? and observation=?", (policy_id(cp,prompt),obs)).fetchone()
        if cached:return json.loads(cached[0])["key"]
        print(json.dumps([prompt,obs]),flush=True)
        return json.loads(input())
    records=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=g["seed"],episode_number=g["seed"]%2,action_set=name,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for i,row in enumerate(rows):
                if i in endpoints:
                    assert state(raw,12,fs)==row["state"]
                if i in cases:
                    f=cases[i];initial=state(raw,12,fs)
                    assert initial==row["state"]
                    snap=env.get_state()
                    end=rows[i+HORIZON]["state"]
                    initial_score=initial["score"]
                    def delta(z):
                        return [z["score"][j]-initial_score[j] for j in range(2)]
                    hist=rows[:i].copy();s=initial
                    for j in range(HORIZON):
                        hist.append(dict(frame=i+j,state=s))
                        if j==0:
                            key=f["other"]
                        else:
                            a,b=messages_at(dict(g,decisions=hist),len(hist)-1)
                            key=choose(a["content"],b["content"])
                        hist[-1].update(reply=key,action=keys[key])
                        nxt,_,done,_=env.step(ids[keys[key]])
                        assert not done
                        s=state(nxt[0],12,fs)
                    records.append(dict(**f,base_goals=delta(end),other_goals=delta(s)))
                    env.set_state(snap)
                raw=env.step(ids[row["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:
            env.close()
            db.close()
    save(dest,dict(source=str(path),records=records))


def report(records):
    result={}
    for threshold in (0,1,2,4):
        # Require lower forecast concession risk and at least as good a forecast goal difference.
        fs=[r for r in records if r["base_rate"][1]-r["other_rate"][1]>threshold
            and r["other_rate"][0]-r["other_rate"][1]>=r["base_rate"][0]-r["base_rate"][1]]
        result[threshold]=dict(n=len(fs),seeds=len({r["seed"] for r in fs}),
            base_for=sum(r["base_goals"][0] for r in fs),other_for=sum(r["other_goals"][0] for r in fs),
            base_against=sum(r["base_goals"][1] for r in fs),other_against=sum(r["other_goals"][1] for r in fs),
            prevented=sum(r["base_goals"][1]>r["other_goals"][1] for r in fs),
            introduced=sum(r["base_goals"][1]<r["other_goals"][1] for r in fs))
    return result


if __name__=="__main__":
    if sys.argv[1]=="--engine":
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        from audit_field_value_goals import archive
        OUT.mkdir(exist_ok=True)
        # The prevalence table saw these archival seeds. The comparison here is a physics fork.
        # Unseen field-map seeds are reserved separately for the subsequent full-match test.
        files=archive()
        import random
        random.Random(14975).shuffle(files)
        groups=dict(development=files[:60],confirmation=files[60:])
        if sys.argv[1]=="screen":
            with ProcessPoolExecutor(max_workers=4) as pool:
                rows=[r for group in pool.map(get_cases,files) for r in group]
            save(OUT/"design.json",dict(source=str(SOURCE),horizon_ticks=HORIZON,
                groups={k:[str(f) for f in v] for k,v in groups.items()},
                rule="Change only the first decision after a contested loss. Test the alternative already in Inkling's menu if its position-conditioned forecast to concede is lower by over 2 percentage points, with at least equal net goal probability. Check goals 100 ticks later with frozen Inkling continuation. Report other thresholds for diagnosis only. Require fewer concessions at no net goal cost in development and confirmation before full-match testing."))
            print(len(rows),Counter(r["phase"] for r in rows),sum(r["base_rate"][1]-r["other_rate"][1]>2 and r["other_rate"][0]-r["other_rate"][1]>=r["base_rate"][0]-r["base_rate"][1] for r in rows))
        else:
            group=sys.argv[1]
            saved=json.loads((OUT/"design.json").read_text())
            paths=[Path(p) for p in saved["groups"][group]]
            cache=DecisionCache(CACHE,"",(SOURCE/"sampler-checkpoint.txt").read_text().strip())
            try: records=collect(paths,group,cache,OUT,__file__)
            finally:cache.db.close()
            result=report(records)
            save(OUT/(group+".json"),result)
            print(group,result,flush=True)
