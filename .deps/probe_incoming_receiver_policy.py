"""Test prospective marking at the release of an opponent pass, allowing both continuations to react."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random
import json
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from defensive_switch import SWITCH_RULES
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from fit_incoming_receiver import OUT as FORECAST,sources
from incoming_central_pass import defensive_offer,cover
from lead_contact_policy import decide
from match_store import load_match,save
from sampling_protocol import MENU_SUFFIX,policy_id,defense_sampler
from shot_preparation import metres

OUT=FORECAST/"hosted-defense"
SYSTEM=("You control @ and defend the left goal. The pass is still in flight. Compare your planned "
        "action with covering the possible receiver before his first touch. Judge whether @ can reach the "
        "lane or a nearer teammate can cover it more quickly. Preserve the rest of the defensive line. "
        +SWITCH_RULES+" Choose one displayed button."+MENU_SUFFIX)
HORIZON=150


def starts(rows,seed,model,offer_fn=defensive_offer,before_first_concession=True):
    all_open=[]
    for t in range(1,len(rows)-HORIZON):
        r=rows[t]
        if before_first_concession and r["state"]["score"][1]:break
        if offer:=offer_fn(rows,t,r["reply"],model):all_open.append((t,offer))
    Random(38675+seed).shuffle(all_open);selected=[]
    for t,m in all_open:
        if all(abs(t-z[0])>=HORIZON for z in selected):selected.append((t,m))
        if len(selected)==3:break
    return sorted(selected)


def engine(path,group,output=OUT,system_prompt=SYSTEM,offer_fn=defensive_offer,ongoing=False,
           model_path=None,observe_possession=False,observe_counter=False,observe_progress=False,possession_ticks=30,
           before_first_concession=True,intervention_key=None):
    from football_loop import state
    game=load_match(path);rows=game["decisions"];fs=game["features"];seed=game["seed"]
    model=json.loads((model_path or FORECAST/"model.json").read_text())
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        pol=policy_id(defense_sampler(fs,system,cp),system)
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(pol,text)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(prompt):return ask(prompt[0]["content"],prompt[1]["content"])
    records=[]
    try:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0];j=0
                for t,(text,tag) in starts(rows,seed,model,offer_fn,before_first_concession):
                    while j<t:raw=env.step(ids[rows[j]["action"]])[0][0];j+=1
                    assert state(raw,12,fs)==rows[t]["state"]
                    original=tag["original"]
                    if intervention_key is None:
                        chosen=ask(system_prompt,text)
                    else:
                        chosen=intervention_key(tag) if callable(intervention_key) else intervention_key
                    assert chosen in tag["options"]
                    snap=env.get_state();arms={}
                    for name,key in (("current",original),("read",chosen)):
                        if name=="read" and chosen==original:
                            arms[name]=arms["current"];break
                        env.set_state(snap);obs=raw;hist=rows[:t];buttons=[];contact=None;new_shirt=None
                        following=ongoing and chosen!=original;continuations=0
                        loss=outlet=advanced=False;alive=observe_possession
                        counter_live=observe_counter;box=regained=False;regain_tick=None
                        for tick in range(t,t+HORIZON):
                            s=state(obs,12,fs)
                            if name=="current":
                                assert s==rows[tick]["state"];button=rows[tick]["reply"]
                            else:
                                row=dict(frame=tick,state=s);hist.append(row)
                                button=decide(dict(game,decisions=hist),tick,choose)
                                if tick==t:assert button==original;button=key
                                elif following:
                                    step=offer_fn(hist,tick,button,model,tag)
                                    if step:
                                        context,live=step
                                        picked=ask(system_prompt,context);assert picked in live["options"]
                                        following=picked!=button;continuations+=int(following);button=picked
                                    else:
                                        following=False
                                row.update(reply=button,action=keys[button])
                            buttons.append(button);obs=env.step(ids[keys[button]])[0][0]
                            if alive and tick<t+possession_ticks:
                                q=state(obs,12,fs);side,n=q["possession"]
                                if q["mode"]!="normal" or q["score"]!=rows[t]["state"]["score"]:alive=False
                                elif side==1:loss=q["ball"][0]<0;alive=False
                                elif side==0:
                                    outlet|=n!=rows[t]["state"]["active"]
                                    if observe_progress:
                                        advanced|=(q["ball"][0]-rows[t]["state"]["ball"][0])*54.4>=8
                            if counter_live:
                                q=state(obs,12,fs)
                                if q["mode"]!="normal" or q["score"]!=rows[t]["state"]["score"]:counter_live=False
                                elif q["possession"][0]==0:
                                    regained=True;regain_tick=tick-t+1;counter_live=False
                                elif q["possession"][0]==1 and q["ball"][0]<-.68 and abs(metres(q["ball"])[1])<20:box=True
                            if not (observe_possession or observe_counter) and tick<t+16:
                                q=state(obs,12,fs)
                                if new_shirt is None and q["active"]!=rows[t]["state"]["active"]:new_shirt=q["active"]
                                if contact is None:
                                    side,n=q["possession"]
                                    if q["mode"]!="normal" or q["score"]!=s["score"]:contact={"type":"stoppage"}
                                    elif side!=-1:
                                        covered=bool(side==1 and n==tag["receiver"] and cover(q,n)["screen"])
                                        contact=dict(type="us" if side==0 else "target" if n==tag["receiver"] else "other",screened=covered)
                        end=state(obs,12,fs)
                        if name=="current":assert end==rows[t+HORIZON]["state"]
                        else:
                            env.set_state(snap)
                            for button in buttons:obs=env.step(ids[keys[button]])[0][0]
                            assert state(obs,12,fs)==end
                        gf,ga=[v-u for v,u in zip(end["score"],rows[t]["state"]["score"])]
                        arms[name]=dict(gf=gf,ga=ga,contact=contact,new_shirt=new_shirt,end_hash=state_hash(end),buttons="".join(buttons))
                        if ongoing:arms[name]["followups"]=continuations
                        if observe_possession:arms[name].update(own_half_loss=loss,outlet=outlet)
                        if observe_progress:arms[name]["advanced"]=advanced
                        if observe_counter:arms[name].update(box=box,regained=regained,regain_tick=regain_tick)
                    env.set_state(snap)
                    records.append(dict(seed=seed,tick=t,tag=tag,chosen=chosen,arms=arms))
            finally:env.close()
    finally:db.close()
    save(output/group/path.name.replace("match-","seed-"),dict(records=records))


def run():
    OUT.mkdir(exist_ok=True)
    paths=sources();groups={"development":paths["tune"][:30],"confirmation":paths["held"][:30]}
    frozen_json(OUT/"design.json",dict(groups={k:[p.name for p in v] for k,v in groups.items()},system=SYSTEM,
        method="At up to three separated live predictions of an open central receiver, present the ordinary button plus a move into his shooting lane or a native switch when a teammate is materially closer. Inkling chooses. Both continuations react independently for 15 seconds. Verify the baseline state on every tick and the alternative native trace. Test for fewer goals against, no lower goal difference and at least five changed decisions in both groups."))
    p=groups["development"][0];cp=(p.parent/"sampler-checkpoint.txt").read_text().strip()
    fs=json.loads((p.parent/"features.json").read_text());cache=DecisionCache(CACHE,"",cp)
    cfg=fs["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(k,{}).get("sampler"):cache.specialists[cfg[k+"_system"]]=DecisionCache(CACHE,cfg[k+"_system"],cfg[k]["sampler"])
    try:
        for phase,ps in groups.items():
            rs=collect(ps,phase,cache,OUT,__file__);metrics={}
            for a in ("current","read"):
                c=Counter()
                for r in rs:
                    z=r["arms"][a];hit=z["contact"] or {}
                    c.update(gf=z["gf"],ga=z["ga"],intercepted=hit.get("type")=="us",
                        open_target=hit.get("type")=="target" and not hit.get("screened"))
                metrics[a]=c
            a,b=metrics["current"],metrics["read"];changed=sum(r["tag"]["original"]!=r["chosen"] for r in rs)
            good=changed>=5 and b["ga"]<a["ga"] and b["gf"]-b["ga"]>=a["gf"]-a["ga"]
            report=dict(n=len(rs),changed=changed,metrics=metrics,passed=good,
                choices=Counter(r["tag"]["kind"] for r in rs if r["chosen"]!=r["tag"]["original"]))
            save(OUT/(phase+".json"),report);print(phase,json.dumps(report),flush=True)
            if not good:break
    finally:
        cache.db.close()
        for client in cache.specialists.values():client.db.close()


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3])
    else:run()
