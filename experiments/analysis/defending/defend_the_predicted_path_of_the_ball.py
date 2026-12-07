"""Use held-out ball forecasts to test whether covering the future shooting lane prevents goals."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product
from math import dist
from pathlib import Path

import numpy as np

from anticipate_the_ball_before_the_opponent_kicks import OUT as MODEL, STEPS, features, predict
from compare_clean_defenses import frozen_json
from delivery_approach import displacement
from hard_evals import check, read, signature
from match_store import load_match, save
from player_context import KEY_TO_ACTION
from replay_box_entry_choices import PARENT, fixtures
from replay_defensive_footwork_at_box_entry import OUT as BANK
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import M, metres
from test_counterattack_outlet_context import cached_player

OUT = MODEL/"close-the-next-shooting-lane"
SYSTEM = ("You defend the left goal and control @. The rival has the ball near the penalty area. "
          "Use the expected ball path, your teammates and the keeper to judge whether to continue your "
          "current move or cut across the shooting lane. The ball forecast is approximate. A direction "
          "and sprint remain held until changed. Choose one button." + MENU_SUFFIX)
OFFSETS = (0., 1.5, 3., 5.)
CUTS = (.25, .75, 1.5, 2.5)


def scenario(rows,t,usual,forecast,motion):
    s = rows[t]["state"]
    observed = features(rows,t)
    original = displacement(s,usual,STEPS,motion)
    if observed is None or original is None:
        return
    x,sign,velocity,carrier = observed
    bx,by = metres(s["ball"])
    mx,my = metres(s["ours"][s["active"]])
    learned = predict(x,carrier,forecast)[0]
    endpoints = {}
    for kind,dxdy in (("learned",learned),("straight",velocity)):
        endpoints[kind] = (float(np.clip(bx+dxdy[0],-M,M)),float(np.clip(by+sign*dxdy[1],-35,35)))
    directions = {k:(mx+v[0],my+v[1]) for k in [usual,*UNIT]
                  if (v:=displacement(s,k,STEPS,motion)) is not None}
    return endpoints,directions


def closest(endpoints,directions,usual,kind,offset):
    bx,by = endpoints[kind]
    goal = (-M,0.)
    length = dist((bx,by),goal)
    f = min(1.,offset/max(.01,length))
    aim = (bx+f*(-M-bx),by*(1-f))
    old = dist(directions[usual],aim)
    new,key = min((dist(directions[k],aim),k) for k in UNIT)
    return dict(other=key,gain=old-new,usual_gap=old,new_gap=new,point=endpoints[kind],block=aim)


def prepare(job):
    group,path = job
    games = read(BANK/group/path.name)
    check(games["source"]==signature(path),"Wrong footwork tape")
    if not games["events"]:
        return []
    g=load_match(path)
    rows=g["decisions"]
    motion=read(PARENT/"players/current/features.json")["defend_wide_delivery"]["approach_model"]
    with np.load(MODEL/"ball-forecast.npz") as m:
        model={k:m[k] for k in m.files}
    cases=[]
    for e in games["events"]:
        t,usual=e["tick"],e["usual"]
        s=rows[t]["state"]
        prepared=scenario(rows,t,usual,model,motion)
        opts={name:[closest(*prepared,usual,name,offset) for offset in OFFSETS] if prepared else []
              for name in ("learned","straight")}
        n=s["active"]
        bx,by=metres(s["ball"])
        mx,my=metres(s["ours"][n])
        helper=min((dist(metres(p),(bx,by)),j) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j not in (0,n) and on)
        keeper=metres(s["ours"][0])
        facts=(f"Their #{s['possession'][1]} has the ball ({bx+M:.1f},{by:+.1f}) m from our goal centre. "
               f"@ #{n} at ({mx+M:.1f},{my:+.1f}). Closest other defender #{helper[1]} is {helper[0]:.1f} m from the ball. "
               f"Our keeper at ({keeper[0]+M:.1f},{keeper[1]:+.1f}). Sprint {'on' if 'sprint' in s['sticky'] else 'off'}. ")
        cases.append(dict(seed=g["seed"],tick=t,usual=usual,options=opts,arms=e["arms"],facts=facts))
    return cases


def comparison(cases,kind,offset,cut,answers=None):
    totals=Counter()
    for i,r in enumerate(cases):
        usual=r["usual"]
        options=r["options"][kind]
        p=options[OFFSETS.index(offset)] if options else None
        proposed=p["other"] if p and p["gain"]>=cut else usual
        selected=proposed if answers is None else answers[i]
        check(selected in (usual,proposed),"Unlisted football input")
        a,b=r["arms"][usual],r["arms"][selected]
        totals.update(cases=1,offers=proposed!=usual,changed=selected!=usual,ga=b["conceded"],gf=b["scored"],
                      regains=b["regain"] is not None,penalties=b["penalty"],box_ticks=b["box_ticks"],
                      saved=int(a["conceded"])-int(b["conceded"]),added_goals=int(b["scored"])-int(a["scored"]),
                      extra_regains=int(b["regain"] is not None)-int(a["regain"] is not None),
                      extra_penalties=int(b["penalty"])-int(a["penalty"]))
    return totals


def selected(train,tune,kind):
    scores=[]
    for offset,cut in product(OFFSETS,CUTS):
        a,b=[comparison(cases,kind,offset,cut) for cases in (train,tune)]
        if a["changed"]<5 or b["changed"]<2:
            continue
        rates=[v["saved"]/v["cases"] for v in (a,b)]
        rank=(min(rates),a["saved"]+b["saved"],-max(a["extra_penalties"],b["extra_penalties"]),
              min(v["extra_regains"]/v["cases"] for v in (a,b)),a["added_goals"]+b["added_goals"],cut)
        scores.append((rank,offset,cut))
    check(scores,"No learnable defensive movement on training fixtures")
    _,offset,cut=max(scores)
    return dict(offset=offset,cut=cut)


def ask(cache,r,kind,settings):
    opts=r["options"][kind]
    p=opts[OFFSETS.index(settings["offset"])] if opts else None
    usual=r["usual"]
    if not p or p["gain"]<settings["cut"] or p["other"]==usual:
        return usual
    nx,ny=p["point"]; bx,by=p["block"]
    text=(r["facts"]+f"Estimated ball position in 0.6 s ({nx+M:.1f},{ny:+.1f}). "
          f"Block point ({bx+M:.1f},{by:+.1f}) on its route to the centre of goal. ")
    labels={k:f"{KEY_TO_ACTION[k].replace('_',' ')}, {gap:.1f} m from block point if held for 0.6 s"
            for k,gap in ((usual,p["usual_gap"]),(p["other"],p["new_gap"]))}
    result=cache.choose(text+" | ".join(f"{k}={labels[k]}" for k in sorted(labels)),SYSTEM)
    check(result in labels,"Undisplayed defensive choice")
    return result


def main():
    check(read(MODEL/"decision.json")["test_positioning"],"Ball forecast failed independent error checks")
    groups=fixtures()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),bank=signature(BANK/"design.json"),
        forecast=signature(MODEL/"ball-forecast.npz"),offsets=list(OFFSETS),cuts=list(CUTS),
        method="Rank eight feasible directions by where they put @ relative to the future ball-to-goal lane. "
        "Fit minimum distance gain and depth of the block on 80 training plus 20 tuning games disjoint from "
        "the ball-forecast training. Compare to linear extrapolation with the same optimization. Freeze before "
        "40+60 development matches. Inkling chooses between that movement and its existing button without future "
        "data. Grade the chosen single input on five seconds of identical subsequent native inputs. Require no "
        "extra goals or penalties against in either group, no worse pooled goals for or regains, and strictly "
        "fewer concessions overall before testing a player from kickoff."))
    cases={}
    with ProcessPoolExecutor(2) as pool:
        for group in ("train","tune","public","archived"):
            cases[group]=[row for batch in pool.map(prepare,[(group,p) for p in groups[group]]) for row in batch]
            if group=="tune":
                configs={k:selected(cases["train"],cases["tune"],k) for k in ("straight","learned")}
                frozen_json(OUT/"settings.json",configs)
    reports={}
    cache=cached_player(groups["public"][0].parent)
    try:
        for group in ("public","archived"):
            rows=cases[group]
            result={}
            for k,cfg in configs.items():
                with ThreadPoolExecutor(3) as pool:
                    votes=list(pool.map(lambda row:ask(cache,row,k,cfg),rows))
                result[k]=dict(native=comparison(rows,k,**cfg),inkling=comparison(rows,k,**cfg,answers=votes))
                save(OUT/(group+"-"+k+"-actions.json"),[dict(seed=r["seed"],tick=r["tick"],usual=r["usual"],choice=v)
                    for r,v in zip(rows,votes,strict=True)])
            reports[group]=result
            save(OUT/(group+"-scorecard.json"),result)
            print(group,{k:r["inkling"] for k,r in result.items()},flush=True)
    finally:
        cache.db.close()
        for client in cache.specialists.values():
            client.db.close()
    ranked=[]
    for k in configs:
        cards=[v[k]["inkling"] for v in reports.values()]
        if (all(v["changed"] and v["saved"]>=0 and v["extra_penalties"]<=0 for v in cards)
                and sum(v["saved"] for v in cards)>0 and sum(v["extra_regains"] for v in cards)>=0
                and sum(v["added_goals"] for v in cards)>=0):
            ranked.append((sum(v["saved"] for v in cards),sum(v["extra_regains"] for v in cards),k))
    save(OUT/"decision.json",dict(selected=max(ranked)[2] if ranked else None))


if __name__=="__main__":
    main()
