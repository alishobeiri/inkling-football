"""Compare earlier movement, movement at possession and recovery after loss on ordinary warning states."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from random import Random
import json

from compare_clean_defenses import frozen_json
from crowded_regain import warning, movement_options
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from fit_crowded_regain_warning import OUT as STUDY, fixtures
from match_store import load_match, save

OUT=STUDY/"timing"
HORIZON=90
PHASES=("early","control","loss")
MOVES=("ball","inside","shield","brake")


def files():
    source=fixtures()
    return {"development":source["tune"],"validation":source["held"][:40]}


def starts(game,model):
    rows=game["decisions"];available=[];last=-20
    for i,row in enumerate(rows[:-HORIZON-1]):
        if i-last<12:continue
        f=warning(row["state"],model)
        if f:
            available.append((i,f));last=i
    Random(82163+game["seed"]).shuffle(available)
    selected={}
    for t,f in available:
        if all(abs(t-old)>=HORIZON for old in selected):
            selected[t]=f
            if len(selected)==5:break
    return selected


def anchors(rows,t):
    start=rows[t]["state"];shirt=start["active"];events={"early":t}
    for j in range(t+1,t+6):
        z=rows[j]["state"]
        if z["mode"]!="normal" or z["active"]!=shirt or z["score"]!=start["score"]:break
        if z["possession"][0]!=0:continue
        if z["possession"][1]!=shirt:break
        events["control"]=j
        for k in range(j+1,j+11):
            z=rows[k]["state"]
            if z["mode"]!="normal" or z["active"]!=shirt or z["score"]!=start["score"]:break
            if z["possession"][0]==1:
                events["loss"]=k;break
            if z["possession"][0]==0 and (z["possession"][1]!=shirt or k-j>=5):break
        break
    return events


def simulate(env,rows,t,change,key,keys,ids):
    s=rows[t]["state"];us,them=s["score"];live=True;streak=secured=danger=own=0
    for j in range(t,t+HORIZON):
        button=key if j==change else rows[j]["reply"]
        z=env.step(ids[keys[button]])[0][0]
        live=live and int(z["game_mode"])==0 and list(z["score"])==s["score"]
        if live and j<t+30:
            side=int(z["ball_owned_team"]);own+=side==0
            streak=streak+1 if side==0 else 0;secured|=int(streak>=5)
            danger|=int(side==1 and z["ball"][0]<-.68 and abs(z["ball"][1])<.24)
    return dict(gf=int(z["score"][0])-us,ga=int(z["score"][1])-them,secure=secured,own=own,danger=danger),z


def one(job):
    from football_loop import state
    group,path=job;dest=OUT/group/path.name
    if dest.exists():return
    game=load_match(path);rs=game["decisions"];model=json.loads((STUDY/"warning.json").read_text())
    selected=starts(game,model);results=[]
    if selected:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0]
                for i,row in enumerate(rs[:max(selected)+1]):
                    if i in selected:
                        assert state(raw,game["view"],game["features"])==row["state"]
                        snap=env.get_state();f=selected[i];active=anchors(rs,i);outcomes={};opts={}
                        usual,end=simulate(env,rs,i,i,row["reply"],keys,ids)
                        assert state(end,game["view"],game["features"])==rs[i+HORIZON]["state"]
                        for phase,j in active.items():
                            opts[phase]=movement_options(rs[j]["state"],f if phase=="early" else None)
                            tested={rs[j]["reply"]:usual}
                            for key in set(opts[phase].values())-set(tested):
                                env.set_state(snap);tested[key],_=simulate(env,rs,i,j,key,keys,ids)
                            outcomes[phase]={name:tested[key] for name,key in opts[phase].items()}
                        results.append(dict(seed=game["seed"],tick=i,events={p:j-i for p,j in active.items()},
                            options=opts,original={p:rs[j]["reply"] for p,j in active.items()},usual=usual,outcomes=outcomes,
                            depth=f["depth"],side=f["side"],sprint=f["sprint"],risk=f["risk"],early=f["early"]))
                        env.set_state(snap)
                    raw=env.step(ids[row["action"]])[0][0]
            finally:env.close()
    save(dest,dict(records=results))


def main():
    groups=files();OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(groups={k:[p.name for p in ps] for k,ps in groups.items()},
        method="Take at most five nonoverlapping predicted crowded regains per ordinary hard fixture without looking at future play. In each identical native state compare a single movement at the warning, at the first player control within five ticks, or after a brief loss. If a later event does not occur, its arm retains the baseline trajectory. Hold remaining buttons fixed for nine seconds and verify the original end state. Rank by goal difference plus 0.2 per secure recovery minus 0.15 per deep central opponent possession, requiring separate validation before relying on a movement."))
    for group,ps in groups.items():
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(4) as pool:list(pool.map(one,[(group,p) for p in ps]))
        rows=[r for p in ps for r in json.loads((OUT/group/p.name).read_text())["records"]]
        totals={"usual":sum((Counter(r["usual"]) for r in rows),Counter())}
        for phase in PHASES:
            for m in MOVES:
                totals[phase+"_"+m]=sum((Counter(r["outcomes"].get(phase,{}).get(m,r["usual"])) for r in rows),Counter())
        result=dict(n=len(rows),events=Counter(p for r in rows for p in r["events"]),totals=totals)
        save(OUT/(group+".json"),result);print(group,json.dumps(result),flush=True)


if __name__=="__main__":main()
