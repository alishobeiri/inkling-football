"""Select early passing contexts using full-time paired outcomes, then test the frozen rule on both recent forties."""
from concurrent.futures import ProcessPoolExecutor
from audit_pre_receipt_motion import groups
from adjudicate_early_passing import OUT as EXTRA
from compare_clean_defenses import frozen_json
from early_ground_outlet import consider
from match_analysis import score_totals
from match_store import load_match,save
from measure_early_outlet_coverage import OUT as ARCH
from pass_release_routes import route
from passing_targets import held_key
from play_closing_motion import OUT as MOTION
from play_early_ground_outlet import OUT as STUDY
from play_crowded_warning import read
from shot_preparation import metres
OUT=STUDY/"terminal-return"
def strategy(rows,i):
    s=rows[i]["state"];n=s["active"];t=route(s,held_key(s),"p");x,y=metres(s["ball"])
    return dict(level=s["score"][0]==0,protecting_lead=s["score"][0]>0,
                defensive_third=x<-18,midfield_band=x>=-18,substantial_progress=t["gain"]>=8,
                short_or_sideways=t["gain"]<8,central=abs(y)<=15,defender=s["ours_roles"][n] in (1,2,3))
def basis(job):
    base,alt=job;g=load_match(base);scores=g["score"];rules=[]
    if alt is None:return dict(seed=g["seed"],base=scores,early=scores,on_base=[],on_early=[])
    c=load_match(alt);cfg=c["features"]["lead_contact"]["early_ground_outlet"];history=[];live=dict(g,decisions=history)
    for i,row in enumerate(g["decisions"]):
        history.append(row.copy())
        if consider(live,i,row["reply"],cfg):rules.append(strategy(history,i))
    er=[strategy(c["decisions"],i) for i,row in enumerate(c["decisions"]) if row.get("early_ground_outlet")]
    assert bool(er)==bool(rules)
    return dict(seed=g["seed"],base=scores,early=c["score"],on_base=rules,on_early=er)
def estimate(rows,rule):
    scores=[];used=0;mixed=[]
    for r in rows:
        if rule=="all":use=bool(r["on_base"])
        elif rule=="none" or not any(q[rule] for q in r["on_base"]):use=False
        elif all(q[rule] for q in r["on_early"]):use=True
        else:
            resolved=OUT/f"resolved-{r['seed']}.json"
            if rule=="central" and resolved.is_file():
                record=read(resolved)
                assert record["seed"]==r["seed"] and record["verified_decisions"]==3001 and record["rule"]==rule
                used+=1;scores.append(record["score"]);continue
            mixed.append(r["seed"]);continue
        used+=use;scores.append(r["early"] if use else r["base"])
    return dict(**score_totals(scores),opted_in=used,mixed=mixed)
def value(s):return s["goals_for"]-1.5*s["goals_against"]+s["wins"]+2*s["clean_wins"]
def improved(a,b):
    return (not a["mixed"] and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"] and a["goals_against"]<=b["goals_against"] and
            a["goals_for"]-a["goals_against"]>=b["goals_for"]-b["goals_against"] and (a["goals_against"]<b["goals_against"] or a["clean_wins"]>b["clean_wins"]))
def main():
    OUT.mkdir(exist_ok=True)
    rules=["level","protecting_lead","defensive_third","midfield_band","substantial_progress","short_or_sideways","central","defender"]
    frozen_json(OUT/"design.json",dict(rules=rules,method="Estimate match returns of narrowing the passing offer using complete verified trajectories. An unchanged game is exact when no candidate offer qualifies on the baseline; the always-early trajectory is exact when all its offers qualify. Do not impute mixed paths. Choose at most one condition on the archived 180, requiring at least ten eligible fixtures, no mixed games, no worse full scores than the incumbent, and a higher reward than both fixed options. Reward equals goals for minus 1.5 times goals against plus wins plus twice clean wins. Check the frozen condition on both recent forties without refitting. Require each to improve clean wins or goals against without losing wins or net goals before running new fixtures."))
    gs=groups();jobs={"archive":[],"first":[],"independent":[]}
    for k,ps in gs.items():
        for p in ps:
            q=ARCH/"matches"/k/p.name;jobs["archive"].append((p,q if q.exists() else None))
    for j in (1,2):
        for p in sorted((STUDY/f"screen-{j}"/"current").glob("match-*.json")):jobs["first"].append((p,p.parent.parent/"early_pass"/p.name))
        for p in sorted((MOTION/f"screen-{j}"/"current").glob("match-*.json")):jobs["independent"].append((p,EXTRA/f"group-{j}"/"early_pass"/p.name))
    assert list(map(len,jobs.values()))==[180,40,40]
    data={}
    with ProcessPoolExecutor(3) as pool:
        for k,items in jobs.items():
            f=OUT/(k+"-opportunities.json")
            if not f.exists():save(f,list(pool.map(basis,items)))
            data[k]=read(f)
    train=data["archive"];base=estimate(train,"none");full=estimate(train,"all")
    outcomes={key:estimate(train,key) for key in rules};good=[key for key,s in outcomes.items() if s["opted_in"]>=10 and improved(s,base) and value(s)>value(full)]
    rule=max(good,key=lambda k:value(outcomes[k])) if good else None
    frozen_json(OUT/"selection.json",dict(rule=rule,training=outcomes,normal=base,all=full))
    results={}
    for k,rows in data.items():
        a=estimate(rows,"none");v=estimate(rows,rule or "none")
        results[k]=dict(normal=a,conditional=v,passed=bool(rule and improved(v,a)))
    save(OUT/"report.json",dict(rule=rule,groups=results));print(rule,results,flush=True)
if __name__=="__main__":main()
