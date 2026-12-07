"""Let Inkling compare staying on its course with reaching a learned defensive position."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from compare_clean_defenses import frozen_json
from evaluate_inkling import DecisionCache
from hard_box_cover_evals import lane_cover
from hard_evals import CACHE,check,read,signature
from learn_where_a_strong_defender_runs import OUT as MODEL
from match_store import load_match,save
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from qualify_inkling import ROOT
from replay_box_entry_choices import PARENT,fixtures
from replay_defensive_footwork_at_box_entry import OUT as BANK
from sampling_protocol import MENU_SUFFIX
from shot_preparation import M,metres
from test_learned_defender_positions_at_the_box import OUT as SCREEN,choices


OUT=MODEL/"hosted-position-read"
SYSTEM=("You control @ and defend the left goal. Their carrier is entering our penalty area. Use the keeper, "
        "covering teammates and the runner's movement to judge which way to go. A positioning estimate "
        "learned from a strong defender's previous matches is shown for the next 0.6 seconds. "
        "A direction and sprint stay held. Choose one button."+MENU_SUFFIX)


def positioning_menu(s,usual,model,motion,minimum):
    pick=choices(s,usual,model,motion)
    if not pick or pick["expected_improvement"]<minimum:
        return
    alternative=pick["key"]
    n=s["active"]
    carrier=s["possession"][1]
    mx,my=metres(s["ours"][n]);ax,ay=metres(s["theirs"][carrier])
    kx,ky=metres(s["ours"][0])
    goal_side="goal-side" if mx<ax else "upfield"
    dx,dy=pick["goalward"],pick["across"]
    heading=held_key(s)
    labels={k:f"{KEY_TO_ACTION[k].replace('_',' ')}, {d:.1f} m from the estimated position if held for 0.6 s"
            for k,d in ((usual,pick["usual_distance"]),(alternative,pick["alternative_distance"]))}
    text=(f"Our goal centre is (0,0) in metres. Their #{carrier} at ({ax+M:.1f},{ay:+.1f}); "
          f"@ #{n} at ({mx+M:.1f},{my:+.1f}), {goal_side} of the carrier. Our keeper at ({kx+M:.1f},{ky:+.1f}). "
          f"Shooting lane cover: {lane_cover(s,carrier)}. Estimated next defender position ({mx+M+dx:.1f},{my+dy:+.1f}). "
          f"Heading {KEY_TO_ACTION[heading].replace('_',' ') if heading else 'none'}, sprint "
          f"{'on' if 'sprint' in s['sticky'] else 'off'}. "+" | ".join(f"{k}={labels[k]}" for k in sorted(labels)))
    return alternative,text


def main():
    check(read(SCREEN/"decision.json")["advance"],"Native positioning screen failed")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),model=signature(MODEL/"six-tick-run.npz"),
        threshold=signature(SCREEN/"threshold.json"),method="Show hosted Inkling two actions, the current carrier, "
        "defender and goalkeeper, and the estimated expert defender position in 0.6 s. Compare the actual selected "
        "native inputs at five seconds on both development sets and at twelve seconds on additional matches. "
        "Require preserved attack, regains and penalties in each set and fewer pooled concessions."))
    with np.load(MODEL/"six-tick-run.npz") as raw:
        model={k:raw[k] for k in raw.files}
    minimum=read(SCREEN/"threshold.json")["min_metres"]
    motion=read(PARENT/"players/current/features.json")["defend_wide_delivery"]["approach_model"]
    cache=DecisionCache(CACHE,SYSTEM,(PARENT/"players/current/sampler-checkpoint.txt").read_text().strip())
    groups=fixtures()
    extra=BANK/"additional-development-games"
    groups["supplement"]=[ROOT/p for p in read(extra/"games.json")["tune"]]
    passed=True
    saved=0
    try:
        for group in ("public","archived","supplement"):
            def inspect(path):
                source=(BANK/group if group!="supplement" else extra/"tune")/path.name
                packet=read(source)
                check(signature(path)==packet["source"],"Different match in positioning bank")
                if not packet["events"]:
                    return []
                rows=load_match(path)["decisions"]
                out=[]
                for e in packet["events"]:
                    s=rows[e["tick"]]["state"]
                    usual=e["usual"]
                    menu=positioning_menu(s,usual,model,motion,minimum)
                    selected=cache.choose(menu[1]) if menu else usual
                    check(not menu or selected in (menu[0],usual),"Unlisted option")
                    h="12s" if group=="supplement" else "5s"
                    arms=[e["arms"][v] for v in (usual,selected)]
                    out.append(dict(seed=int(path.stem[6:]),tick=e["tick"],usual=usual,selected=selected,
                                menu=menu,results=[a.get(h,a) for a in arms]))
                return out
            with ThreadPoolExecutor(3) as pool:
                rows=[r for batch in pool.map(inspect,groups[group]) for r in batch]
            a,b=Counter(),Counter()
            for r in rows:
                for c,v in zip((a,b),r["results"],strict=True):
                    c.update(cases=1,ga=v["conceded"],gf=v["scored"],regains=v["regain"] is not None,penalties=v["penalty"])
            count=sum(r["selected"]!=r["usual"] for r in rows)
            save(OUT/(group+".json"),dict(usual=a,selected=b,changed=count,cases=rows))
            passed &= b["ga"]<=a["ga"] and b["gf"]>=a["gf"] and b["regains"]>=a["regains"] and b["penalties"]<=a["penalties"]
            if group!="supplement":
                saved+=a["ga"]-b["ga"]
            print(group,count,a,b,flush=True)
        save(OUT/"decision.json",dict(advance=saved>0 and passed,concessions_prevented=saved))
    finally:
        cache.db.close()


if __name__=="__main__":
    main()
