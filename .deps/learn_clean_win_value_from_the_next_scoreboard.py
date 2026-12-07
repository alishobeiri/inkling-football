"""Fit a pitch-value correction from the subsequent scoreboard and test it against actual clean wins."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from compare_clean_defenses import frozen_json
from expand_defensive_footwork_training import OUT as MORE
from fit_clean_win_value import clock_features, fit, probability
from hard_evals import check, read, signature
from match_store import load_match, save
from qualify_inkling import ROOT
from receipt_field_value import features as pitch
from replay_box_entry_choices import fixtures
from shot_preparation import metres


OUT=MORE.parent/"clean-win-value-after-the-next-passage"
HORIZONS=(50,150,300)
STRENGTHS=(0.,.25,.5,1.)


def observable(rows,t):
    s=rows[t]["state"]
    history=[]
    for r in reversed(rows[max(0,t-30):t]):
        if r["state"]["score"]!=s["score"] or r["state"]["mode"]!="normal":
            break
        history.append(r["state"])
    side=s["possession"][0]
    x,y=metres(s["ball"])
    prev=history[-1] if history else s
    old_x,old_y=metres(prev["ball"])
    us=sum(z["possession"][0]==0 for z in history)/30
    them=sum(z["possession"][0]==1 for z in history)/30
    extra=[len(history)/30,(x-old_x)/25,(abs(y)-abs(old_y))/15,us,them]
    for team,aim in (("ours",1),("theirs",-1)):
        has_ball=side==(0 if team=="ours" else 1)
        depth=max(0.,min(1.,(aim*x+10)/55))
        defenders="theirs" if team=="ours" else "ours"
        keeper=metres(s[defenders][0])
        screens=sum(1 for j,(p,on) in enumerate(zip(s[defenders],s[defenders+"_active"]))
                    if j and on and aim*(metres(p)[0]-x)>0 and abs(metres(p)[1]-y)<7)
        extra.extend([has_ball*depth,has_ball*depth/(1+screens),
                      has_ball*depth*abs(keeper[0]-54.4*aim)/20])
    z=np.clip([*pitch(s),*extra],-5,5)
    return np.r_[z,z*(s["score"][0]>0)]


def board(s):
    return (s["score"][0],s["score"][1],s["steps_left"])


def collect(path):
    g=load_match(path)
    rows=g["decisions"]
    proof=next(v for v in read(path.parent/"verified-decisions.json") if v["seed"]==g["seed"])
    check(g["finished"] and len(rows)==proof["verified_decisions"]==3001 and proof["score"]==g["score"],
          "Value target must come from a complete verified game")
    clean=int(g["score"][0]>g["score"][1]==0)
    xs,bs,targets=[],[],[]
    for t in sorted({0,*range(g["seed"]%30,len(rows),30)}):
        s=rows[t]["state"]
        if s["score"][1]:
            break
        bs.append(board(s))
        xs.append(observable(rows,t))
        targets.append([board(rows[t+h]["state"] if t+h<len(rows) else g["final_state"]) for h in HORIZONS])
    return dict(seed=g["seed"],x=xs,board=bs,next=targets,clean=clean)


def clock_matrix(boards):
    return np.array([clock_features(g,steps) for g,_,steps in boards])


def values(boards,model):
    values=probability(clock_matrix(boards),model)
    for i,(g,ga,left) in enumerate(boards):
        if ga or left==0:
            values[i]=float(g>ga==0)
    return values


def training_board(games):
    x=clock_matrix([b for g in games for b in g["board"]])
    y=np.concatenate([np.full(len(g["board"]),g["clean"]) for g in games])
    return fit(x,y,8,30)


def fit_corrections(games):
    order=sorted((g["seed"] for g in games),key=lambda s:sha256(f"clean-win-value/{s}".encode()).digest())
    fold={seed:i%4 for i,seed in enumerate(order)}
    # The clock applied to any training game's later score is fitted without that game.
    clocks=[training_board([g for g in games if fold[g["seed"]]!=i]) for i in range(4)]
    x=np.concatenate([np.asarray(g["x"]) for g in games])
    mu,sigma=x.mean(0),np.maximum(x.std(0),.12)
    z=np.clip((x-mu)/sigma,-4,4)
    target=[]
    for g in games:
        m=clocks[fold[g["seed"]]]
        future=np.stack([values([b[j] for b in g["next"]],m) for j in range(len(HORIZONS))],axis=1)
        target.append(future-values(g["board"],m)[:,None])
    delta=np.concatenate(target)
    betas=np.linalg.solve(z.T@z+np.eye(z.shape[1])*len(z)*.05,z.T@delta)
    return dict(clock=training_board(games),mean=mu.tolist(),scale=sigma.tolist(),weights=betas.tolist())


def predict(x,boards,model,horizon,strength):
    baseline=values(boards,model["clock"])
    if not strength:
        return baseline
    z=np.clip((np.asarray(x)-model["mean"])/model["scale"],-4,4)
    change=z@np.asarray(model["weights"])[:,HORIZONS.index(horizon)]
    # The remaining opportunity for pitch position to matter vanishes at the final whistle.
    weight=np.array([min(1,left/horizon) if not ga else 0 for _,ga,left in boards])
    return np.clip(baseline+strength*weight*change,0,1)


def score(games,model,horizon,strength):
    parts=[]
    for g in games:
        p=predict(g["x"],g["board"],model,horizon,strength)
        parts.append(dict(seed=g["seed"],n=len(p),observed=g["clean"],forecast=float(p.mean()),
                          brier=float(np.mean((p-g["clean"])**2))))
    n=sum(q["n"] for q in parts)
    return dict(games=len(parts),observations=n,match_mean_brier=float(np.mean([q["brier"] for q in parts])),
                brier=sum(q["brier"]*q["n"] for q in parts)/n,
                observed=sum(q["observed"]*q["n"] for q in parts)/n,
                predicted=sum(q["forecast"]*q["n"] for q in parts)/n,by_match=parts)


def at(game,t,model,horizon,strength):
    rows=game["decisions"]
    if t>=len(rows):
        return float(game["score"][0]>game["score"][1]==0)
    return float(predict([observable(rows,t)],[board(rows[t]["state"])],model,horizon,strength)[0])


def paired_grade(paths,model,horizon,strength):
    from hard_evals import first_difference, verified_game
    tally=Counter()
    examples=[]
    for original,alternative in paths:
        seed=int(original.stem[6:])
        a,b=(verified_game(p.parent,seed) for p in (original,alternative))
        t=first_difference(a,b)
        if t is None:
            continue
        j=t+150
        if j>=len(a["decisions"]):
            continue
        board_a,board_b=(g["decisions"][j]["state"]["score"] for g in (a,b))
        delta=int(b["score"][0]>b["score"][1]==0)-int(a["score"][0]>a["score"][1]==0)
        diff=at(b,j,model,horizon,strength)-at(a,j,model,horizon,strength)
        tally.update(changed=1,outcome_differs=int(delta!=0),same_score_decisive=int(board_a==board_b and bool(delta)))
        if board_a==board_b and delta and abs(diff)>1e-8:
            tally.update(predictions=1,correct=int(delta*diff>0))
        examples.append(dict(seed=seed,tick=t,same_score=board_a==board_b,change=diff,outcome=delta))
    return dict(totals=tally,pairs=examples)


def main():
    from play_the_box_entry_comparison import TRIAL
    from time import sleep
    groups=fixtures()
    historical=read(MORE/"games.json")
    paths={k:[*ps,*[ROOT/p for p in historical.get(k,[])]] for k,ps in groups.items()}
    seeds=[p.stem for ps in paths.values() for p in ps]
    check(len(set(seeds))==len(seeds)==400,"Repeated value-estimation game")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),groups={k:[str(p) for p in v] for k,v in paths.items()},
        method="Fit the clean-victory probability by time and score using 240 training matches. For every "
        "training position, use a clock fitted on disjoint games to label how much the scoreboard value changes "
        "over five, fifteen and thirty seconds. Fit a ridge correction using only current pitch and the preceding "
        "three seconds. Conceding sends clean-victory probability to zero. Tune horizon and shrinkage once on "
        "60 other games. Require lower game-averaged Brier error than the score and clock in each of 40 and "
        "60 separate held matches. Test whether the value 15 seconds after the first changed button ranks true "
        "full-time clean-win differences when the score is still identical, in the two-movement comparison. "
        "Require ten such non-tied predictions and at least 60% correct before using this as an action reward."))
    with ProcessPoolExecutor(2) as pool:
        games={k:list(pool.map(collect,ps)) for k,ps in paths.items()}
    model=fit_corrections(games["train"])
    tuning=[(h,s,score(games["tune"],model,h,s)) for h in HORIZONS for s in STRENGTHS]
    h,strength,_=min(tuning,key=lambda v:(v[2]["match_mean_brier"],v[1],v[0]))
    frozen_json(OUT/"selection.json",dict(model=model,horizon=h,strength=strength,
                tuning=[dict(horizon=u,strength=v,brier=z["match_mean_brier"]) for u,v,z in tuning]))
    improved=True
    for group in ("public","archived"):
        a,b=(score(games[group],model,h,s) for s in (0.,strength))
        improved &= b["match_mean_brier"]<a["match_mean_brier"]
        save(OUT/(group+"-result.json"),dict(clock=a,with_pitch=b))
        print(group,"games",len(games[group]),"clock",a["match_mean_brier"],"pitch",b["match_mean_brier"],flush=True)
    counts=Counter()
    for group in ("public","archived"):
        card=TRIAL/("scorecard.json" if group=="public" else "separate-scorecard.json")
        while not card.is_file():
            if (TRIAL/"decision.json").exists():
                break
            sleep(4)
        if not card.is_file():
            continue
        pairs=[]
        for i,p in enumerate(groups[group]):
            folder=TRIAL/(p.parent.parent.name if group=="public" else f"separate-{i//20+1}")/"challenger"
            pairs.append((p,folder/p.name))
        result=paired_grade(pairs,model,h,strength)
        counts.update(result["totals"])
        save(OUT/(group+"-paired.json"),result)
    qualified=improved and counts["predictions"]>=10 and counts["correct"]>=.6*counts["predictions"]
    save(OUT/"decision.json",dict(qualified=qualified,paired=counts,improved_on_both=improved))
    print("clean-win action reward",qualified,counts,flush=True)


if __name__=="__main__":
    main()
