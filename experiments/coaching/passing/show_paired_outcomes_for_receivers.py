"""Show Inkling how a proposed defensive change affected comparable positions in other games."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from compare_clean_defenses import frozen_json
from evaluate_inkling import DecisionCache
from hard_danger_receipt_evals import ARMS
from hard_danger_receipt_pack import STUDY,SYSTEM
from hard_evals import CACHE,check,read,signature,verified_game
from learn_when_to_keep_defensive_run import OUT as FIT, dataset, groups, summary
from match_store import save
from phase_controls import keys_for
from sampling_protocol import BALANCED_SUFFIX,MENU_SUFFIX
from test_switch_when_teammate_is_closer import OUT as PRIOR


OUT=FIT/"compare-paired-outcomes"
PROMPT=SYSTEM.removesuffix(MENU_SUFFIX)+(
    "The match review gives counts from comparable past positions. Both choices were tried from the same "
    "positions. Decide which choice to use here. Count goals introduced as well as goals prevented."+BALANCED_SUFFIX)
BUTTONS=dict(switch="w",controlled_press="c",teammate_press="b")
NAMES=dict(switch="change controlled defender",controlled_press="press with @ for 0.4 s",
           teammate_press="have a teammate press for 0.4 s")


def neighbors(query,bank):
    x=np.asarray([r["x"] for r in bank])
    scale=(np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0)).clip(.4)
    gap=(((x-np.asarray(query))/scale).clip(-6,6)**2).mean(axis=1)
    # Give each training fixture one vote even if it contained several similar duels.
    kept={}
    for i in gap.argsort(kind="stable"):
        row=bank[i]
        kept.setdefault(row["seed"],row["arms"])
    return list(kept.values())


def advice(near,k,min_saves):
    sample=near[:k]
    if len(sample)<k:
        return None
    choices=[]
    for arm in ARMS[1:]:
        count=Counter()
        for data in sample:
            a,b=data["usual"],data[arm]
            count.update(saved=a["conceded"] and not b["conceded"],introduced=b["conceded"] and not a["conceded"],
                         extra_regain=a["regain"] is None and b["regain"] is not None,
                         lost_regain=a["regain"] is not None and b["regain"] is None,
                         before=a["conceded"],after=b["conceded"])
        net=count["saved"]-count["introduced"]
        regains=count["extra_regain"]-count["lost_regain"]
        if net>=min_saves and regains>=0 and (net>0 or regains>=2):
            choices.append((net,regains,-count["introduced"],arm,count))
    if choices:
        *_,arm,counts=max(choices,key=lambda v:v[:4])
        return arm,counts


def wording(state,key,arm,counts,k):
    x=state["active"]
    who=state["possession"][1]
    gap=np.linalg.norm(np.array(state["ours"][x][:2])-np.array(state["theirs"][who][:2]))*54.4
    move=keys_for(True,True)[key].replace("_"," ")
    return (f'Their #{who} received centrally. You control @ #{x}, {gap:.1f} m from the carrier. '
            f'In the {k} nearest past matches, changing the plan prevented {counts["saved"]} goals and '
            f'introduced {counts["introduced"]} within five seconds. We won the ball securely in '
            f'{counts["extra_regain"]} extra cases and lost {counts["lost_regain"]} recoveries. '
            f'{key}=continue the current {move} input | {BUTTONS[arm]}={NAMES[arm]}')


def main():
    fixtures=groups()
    bank=read(FIT/"model.json")["examples"]
    tuning=dataset("tune",fixtures["tune"])
    nearest=[neighbors(r["x"],bank) for r in tuning]
    contenders=[]
    for k in (8,16,24,32):
        for minimum in (0,1,2):
            proposals=[advice(n,k,minimum) for n in nearest]
            counts=summary(tuning,[p[0] if p else "usual" for p in proposals])
            if counts["changed"]>=3:
                contenders.append((counts["before"]-counts["after"],counts["regains"]-counts["original_regains"],minimum,k))
    _,_,minimum,k=max(contenders)
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Find the nearest example from each separate training fixture. "
        "Select neighbor count and minimum net goals prevented on twenty tuning fixtures. Offer regular play "
        "and a change when matched native replays meet the selected goal threshold without losing net regains. "
        "Show the paired evidence and let Inkling choose either native action. Evaluate the frozen context "
        "on both public and separate archived games. Gate actual choices on fewer concessions, preserved goals "
        "and secure regains, and at least three changes in each group.",model=signature(FIT/"model.json"),
        evaluator=signature(Path(__file__)),neighbors=k,min_saves=minimum,prompt=PROMPT))
    reports={}
    for group in ("public","archived"):
        files=fixtures[group]
        rows=dataset(group,files)
        paths={int(p.stem[6:]):p for p in files}
        proposals=[advice(neighbors(r["x"],bank),k,minimum) for r in rows]
        texts=[]
        for seed in dict.fromkeys(r["seed"] for r,p in zip(rows,proposals) if p):
            history=verified_game(paths[seed].parent,seed)["decisions"]
            for i,(r,p) in enumerate(zip(rows,proposals)):
                if r["seed"]!=seed or not p:
                    continue
                arm,v=p
                z=history[r["tick"]]
                if z["reply"]==BUTTONS[arm]:
                    proposals[i]=None
                    continue
                texts.append((i,z["reply"],arm,wording(z["state"],z["reply"],arm,v,k)))
        cache=DecisionCache(CACHE,"",(files[0].parent/"sampler-checkpoint.txt").read_text().strip())
        try:
            with ThreadPoolExecutor(4) as pool:
                picks=list(pool.map(lambda item:cache.choose(item[3],PROMPT),texts))
        finally:
            cache.db.close()
        chosen=["usual"]*len(rows)
        for (i,key,arm,text),pick in zip(texts,picks,strict=True):
            check(pick in (key,BUTTONS[arm]),"Unknown defensive plan")
            if pick==BUTTONS[arm]:
                chosen[i]=arm
        stats={}
        for name,choices in (("model",[p[0] if p else "usual" for p in proposals]),("inkling",chosen)):
            v=summary(rows,choices)
            v["actions"]=Counter(choices)
            v["passed"]=v["changed"]>=3 and v["after"]<v["before"] and v["goals"]>=v["original_goals"] and v["regains"]>=v["original_regains"]
            stats[name]=v
        save(OUT/(group+"-choices.json"),[dict(seed=r["seed"],tick=r["tick"],choice=choice,proposal=p[0] if p else None)
             for r,choice,p in zip(rows,chosen,proposals,strict=True)])
        reports[group]=stats
        save(OUT/"results.json",reports)
        print(group,stats,flush=True)
    save(OUT/"decision.json",dict(advance=all(reports[g]["inkling"]["passed"] for g in reports)))


if __name__=="__main__":
    main()
