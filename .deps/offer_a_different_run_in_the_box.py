"""Test an explicit running direction against continuing the current movement in Hard box entries."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist
from pathlib import Path

from action_availability import held_buttons
from box_entry_read import SYSTEM, observation
from compare_clean_defenses import frozen_json
from delivery_approach import displacement
from evaluate_inkling import DecisionCache
from hard_box_cover_evals import lane_cover
from hard_demonstration_read import logits
from hard_evals import CACHE,TRIALS,check,read,signature
from match_store import load_match,save
from passing_targets import held_key
from player_context import ACTION_KEYS,KEY_TO_ACTION
from qualify_inkling import ROOT
from replay_box_entry_choices import fixtures
from replay_defensive_footwork_at_box_entry import OUT as NATIVE,buttons
from short_pass_projection import projected
from shot_preparation import M,metres


OUT=TRIALS/"cover-at-first-box-disagreement-v1"/"different-runs-at-box-entry"
PLAYER=TRIALS/"compare-box-entry-movements-v1/players/challenger"
DIRECTIONS=frozenset("12346789")


def offer(game,t,usual,model):
    rows=game["decisions"]
    s=rows[t]["state"]
    continuing=set(held_buttons(s))|{"5"}
    heading=held_key(s)
    if not heading or usual not in continuing or lane_cover(s,s["possession"][1])!="no outfielder":
        return
    scores=logits(rows,t,game["features"]["demonstration_scout"],model["spatial"],model)
    ordered=sorted((k for k in buttons(s,usual) if k in ACTION_KEYS),key=lambda k:-scores[ACTION_KEYS.index(k)])
    # Target the previously uninformative comparison, including a proposal to repeat the original key.
    if ordered[0] not in continuing:
        return
    alternative=next(k for k in ordered if k in DIRECTIONS and k!=heading)
    return heading,alternative


def make_text(s,usual,heading,alt,motion):
    geom=observation(s,(usual,alt),motion)
    n,carrier=s["active"],s["possession"][1]
    ball=projected(s,"theirs",carrier,3)
    here=metres(s["ours"][n])
    length=max(.01,dist(ball,(-M,0)))
    fraction=min(1.,2.5/length)
    block=(ball[0]+fraction*(-M-ball[0]),ball[1]*(1-fraction))
    def option(key,effective):
        dx,dy=displacement(s,effective,3,motion)
        end=(here[0]+dx,here[1]+dy)
        name=KEY_TO_ACTION[effective].replace("_"," ")
        move=f"keep running {name}" if key==usual else f"turn {name}"
        return f"{key}={move}, {dist(end,ball):.1f} m to carrier and {dist(end,block):.1f} m to shooting lane"
    names={usual:option(usual,heading),alt:option(alt,alt)}
    prefix=geom[:geom.index(min(names)+"=")]
    return geom,prefix+"The current direction stays held. Both options keep the current sprint setting. "+(
        "Projected after 0.3 s: ")+" | ".join(names[k] for k in sorted(names))


def measure(paths,bank,features,cache):
    model=features["box_entry_read"]
    motion=features["defend_wide_delivery"]["approach_model"]
    grades={}
    picks=[]
    for path in paths:
        packet=read(bank/path.name)
        check(packet["source"]==signature(path),"Different replay data")
        if not packet["events"]:
            continue
        game=load_match(path)
        game["features"]=dict(game["features"],demonstration_scout=features["demonstration_scout"])
        def ask(e):
            t,usual=e["tick"],e["usual"]
            s=game["decisions"][t]["state"]
            # The expanded bank includes older players. Use the exact frozen physical ranking and movement model.
            ans=offer(game,t,usual,model)
            selected=dict(usual=usual,plain=usual,explained=usual)
            info={}
            if ans:
                heading,alt=ans
                plain,explained=make_text(s,usual,heading,alt,motion)
                selected.update(plain=cache.choose(plain),explained=cache.choose(explained))
                check(all(v in (usual,alt) for v in selected.values()),"Unexpected offered key")
                info=dict(heading=heading,alternative=alt,plain_prompt=plain,explained_prompt=explained)
            return dict(seed=game["seed"],tick=t,selected=selected,details=info),e
        with ThreadPoolExecutor(3) as pool:
            for pick,e in pool.map(ask,packet["events"]):
                picks.append(pick)
                for mode,key in pick["selected"].items():
                    data=e["arms"][key]
                    hs=data if "5s" in data else {"5s":data}
                    for h,v in hs.items():
                        totals=grades.setdefault(h,{}).setdefault(mode,Counter())
                        totals.update(cases=1,changed=int(key!=e["usual"]),gf=int(v["scored"]),ga=int(v["conceded"]),
                                      regains=int(v["regain"] is not None),penalties=int(v["penalty"]))
    return picks,grades


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),player=signature(PLAYER/"features.json"),
        method="At the same live box alert, if no outfielder covers the shooting lane and both the incumbent "
        "and leading imitation suggestion continue the held input, compare the usual key with the highest "
        "ranked genuinely different direction. Compare two actual hosted prompts with the same two choices. "
        "The explicit prompt names the physical effect of each button and the persisted sprint setting. "
        "Both use the same projected distances, goalkeeper and pitch geometry. Measure verified native "
        "five-second outcomes on both development groups, and five and twelve seconds on the separate 40-game "
        "supplementary set. Require no extra concessions, no loss of goals scored and no extra penalties in either "
        "standard group, a strict decrease in total concessions, and preserved twelve-second concessions on the supplement."))
    fs=read(PLAYER/"features.json")
    cache=DecisionCache(CACHE,SYSTEM,(PLAYER/"sampler-checkpoint.txt").read_text().strip())
    groups=fixtures()
    extra=NATIVE/"additional-development-games"
    cohorts=[(name,groups[name],NATIVE/name) for name in ("public","archived")]
    cohorts.append(("supplement",[ROOT/p for p in read(extra/"games.json")["tune"]],extra/"tune"))
    try:
        saved=0
        passed=True
        for name,paths,bank in cohorts:
            picks,grade=measure(paths,bank,fs,cache)
            count=sum(bool(v["details"]) for v in picks)
            changed=sum(v["selected"]["plain"]!=v["selected"]["explained"] for v in picks)
            save(OUT/(name+"-picks.json"),picks)
            save(OUT/(name+"-result.json"),dict(offers=count,changed_by_wording=changed,totals=grade))
            h="12s" if name=="supplement" else "5s"
            a,b=grade[h]["usual"],grade[h]["explained"]
            passed &= b["ga"]<=a["ga"] and b["gf"]>=a["gf"] and b["penalties"]<=a["penalties"]
            if name!="supplement":
                saved+=a["ga"]-b["ga"]
            print(name,count,changed,grade,flush=True)
        save(OUT/"decision.json",dict(advance=passed and saved>0,development_concessions_saved=saved))
    finally:
        cache.db.close()


if __name__=="__main__":
    main()
