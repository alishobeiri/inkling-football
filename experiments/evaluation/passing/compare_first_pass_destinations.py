"""Score a two-receiver context on every original pass-or-turn opening."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np

from audit_pre_receipt_motion import groups
from branch_return_run import collect
from check_target_after_turn import forecasts
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from first_ground_pass_aim import SYSTEM, offer
from match_store import load_match, save
from pass_release_routes import for_receiver
from passing_targets import held_key
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
from probe_first_ground_pass_aim import OUT as BASE
import probe_incoming_receiver_policy as reactive
from rank_forward_pass_targets import OUT as TARGET
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres

OUT = BASE/"ranked-destinations"
PROMPT = ("You control @ and attack right. Compare the current ground pass with one touch to change its aim. "
          "The engine may select either projected receiver, even on a clear heading. Can the likely receivers "
          "control and use the ball, and is there time to turn? Choose one displayed button." + MENU_SUFFIX)


def readout(rows, tick, tag, model):
    s = rows[tick]["state"]
    n = s["active"]
    pos = np.asarray(metres(s["ours"][n]))
    pressure = min(np.linalg.norm(pos-metres(z)) for z,on in zip(s["theirs"],s["theirs_active"]) if on)
    options = []
    for key,head,nominal in (("p",held_key(s),tag["original_receiver"]), (tag["turn"],tag["turn"],tag["receiver"])):
        shirts,top = forecasts(rows,tick,head,nominal,model)
        candidates = []
        for j,shirt in enumerate(shirts):
            route = for_receiver(s,shirt,"p")
            if not route:
                candidates.append(f"#{shirt} alongside the ball")
                continue
            certainty = f" {round(top*10)*10}% of kicks" if j==0 else ""
            offside = " offside risk," if route["offside"] else ""
            candidates.append(f"#{shirt}{certainty},{offside} {route['gain']:+.0f} m upfield, "
                              f"lane {route['lane']:.1f} m, space {route['room']:.1f} m")
        label = "pass now" if key=="p" else "turn "+KEY_TO_ACTION[key].replace("_"," ")+" then reassess"
        options.append(f"{key}={label} | most likely {' / next '.join(candidates)}")
    if (n+s["steps_left"])%2:
        options.reverse()
    return (f"@ #{n} in our half, closest opponent {pressure:.1f} m. Forecasts apply if a short pass is actually kicked. "
            "Lane and space are projected defender clearances. " + " || ".join(options))


def main():
    OUT.mkdir(exist_ok=True)
    assert read(BASE/"target-forecast.json")["improved_in_both"]
    frozen_json(OUT/"design.json",dict(prompt=PROMPT,method="Compare a two-destination forecast trained on separate matches to the single-lane prompt and the initial immediate pass. Collect missing alternatives on the exact 59 original positions. Freeze subsequent controls to the same responsive player and old one-tick recheck in all turned branches. Only the scored first choice uses the new text. A held-out branch pass requires fewer scored-against goals or home giveaways with no lower goal difference, no extra home giveaways or goals against relative to both the immediate pass and the old read on that cohort. Report the development results independently."))
    fixtures = groups()
    model = read(TARGET/"model.json")
    profile = fixtures["screen"][0].parent
    cache = DecisionCache(CACHE,"",(profile/"sampler-checkpoint.txt").read_text().strip())
    cfg = read(profile/"features.json")["passing_target_comparison"]
    for name in ("hard_defense_rl","receipt_outlet"):
        if sampler:=cfg.get(name,{}).get("sampler"):
            msg=cfg[name+"_system"]
            cache.specialists[msg]=DecisionCache(CACHE,msg,sampler)
    try:
        result = {}
        for stage in ("screen","second"):
            alternatives = {(r["seed"],r["tick"]):r for r in collect(fixtures[stage],stage,cache,OUT,__file__)}
            records = []
            for p in fixtures[stage]:
                previous = read(BASE/stage/p.name.replace("match-","seed-"))["records"]
                if not previous:
                    continue
                rows = load_match(p)["decisions"]
                for r in previous:
                    turn = r if r["chosen"] != "p" else alternatives.pop((r["seed"],r["tick"]))
                    assert turn["tag"] == r["tag"] and turn["chosen"] == r["tag"]["turn"]
                    assert turn["arms"]["current"]["end_hash"] == r["arms"]["current"]["end_hash"]
                    records.append(dict(text=readout(rows,r["tick"],r["tag"],model),previous=r,turn=turn["arms"]["read"]))
            assert not alternatives
            with ThreadPoolExecutor(4) as pool:
                replies=list(pool.map(lambda z:cache.choose(z["text"],PROMPT),records))
            scores={a:Counter() for a in ("immediate","single","ranked")}
            changes = 0
            samples = []
            for k,z in zip(replies,records,strict=True):
                r=z["previous"]
                assert k in r["tag"]["options"]
                changes += k != r["chosen"]
                for label,arm in (("immediate",r["arms"]["current"]),("single",r["arms"]["read"]),
                                  ("ranked",r["arms"]["current"] if k=="p" else z["turn"])):
                    scores[label].update({m:arm[m] for m in ("gf","ga","own_half_loss","outlet","advanced")})
                samples.append(dict(seed=r["seed"],tick=r["tick"],single=r["chosen"],ranked=k,text=z["text"]))
            def improved(a,b):
                net=(b["gf"]-b["ga"])-(a["gf"]-a["ga"])
                return (net>=0 and b["ga"]<=a["ga"] and b["own_half_loss"]<=a["own_half_loss"]
                        and (b["ga"]<a["ga"] or b["own_half_loss"]<a["own_half_loss"]))
            passed=changes>=3 and all(improved(scores[k],scores["ranked"]) for k in ("immediate","single"))
            result[stage]=dict(openings=len(records),changes=changes,totals=scores,passed=passed)
            save(OUT/(stage+"-choices.json"),samples)
            save(OUT/(stage+".json"),result[stage])
            print(stage,result[stage],flush=True)
        save(OUT/"decision.json",dict(groups=result,passed_on_holdout=result["second"]["passed"]))
    finally:
        cache.db.close()
        for c in cache.specialists.values():
            c.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        p=Path(sys.argv[2])
        stage=sys.argv[3]
        rows=read(BASE/stage/p.name.replace("match-","seed-"))["records"]
        needed={r["tick"] for r in rows if r["chosen"]=="p"}
        def missing(history,i,key,model,previous=None):
            if previous or i in needed:
                return offer(history,i,key,model,previous)
        reactive.HORIZON=300
        reactive.engine(p,stage,OUT,SYSTEM,missing,ongoing=True,model_path=OUT/"design.json",observe_possession=True,
                        observe_progress=True,possession_ticks=50,before_first_concession=False,intervention_key=lambda tag:tag["turn"])
    else:
        main()
