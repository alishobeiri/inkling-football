"""Test the learned positioning prompt in full Hard matches with Inkling choosing each button."""
from pathlib import Path
import sys
import numpy as np

from ask_inkling_about_the_forecast_defensive_position import OUT as PROMPTS,SYSTEM,positioning_menu
from box_entry_read import opening
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import check,read,signature,verified_game
from learn_where_a_strong_defender_runs import OUT as MODEL
from match_store import save
from outlet_pass_intent import pair
from replay_box_entry_choices import PARENT,fixtures
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import engine
from test_learned_defender_positions_at_the_box import OUT as SCREEN


OUT=MODEL/"full-matches"


def play(path,group):
    seed=int(path.stem[6:])
    g=verified_game(path.parent,seed)
    rows=g["decisions"]
    old={r["tick"]:r for r in read(PROMPTS/(group+".json"))["cases"] if r["seed"]==seed}
    motion=read(PARENT/"players/current/features.json")["defend_wide_delivery"]["approach_model"]
    with np.load(MODEL/"six-tick-run.npz") as raw:
        model={k:raw[k] for k in raw.files}
    minimum=read(SCREEN/"threshold.json")["min_metres"]
    memory={}
    for start,row in enumerate(rows):
        prior=dict(memory)
        s=row["state"]; key=row["reply"]
        if not opening(memory,start,s):
            continue
        menu=positioning_menu(s,key,model,motion,minimum)
        if start in old:
            saved=old[start]
            check((list(menu) if menu else None)==saved["menu"],"Different existing position forecast")
            if saved["selected"]==key:
                continue
        if menu:
            memory=prior
            break
    else:
        dest=OUT/group/path.name.replace("match-","seed-")
        save(dest,dict(records=[dict(seed=seed,current=g["score"],challenger=g["score"],decisions=len(rows),
                                    first_changed_frame=None,source_sha256=signature(path))]))
        return
    tick=start
    def decide(s,usual,choose,**unused):
        nonlocal tick
        current=tick
        tick+=1
        if opening(memory,current,s):
            menu=positioning_menu(s,usual,model,motion,minimum)
            if menu:
                other,text=menu
                pick=choose(pair(SYSTEM,text))
                check(pick in (usual,other),"Unlisted position decision")
                if current==start and start in old:
                    check(pick==old[start]["selected"],"Hosted choice differs on same state")
                return pick,dict(message=text,answer=pick)
        return usual,None
    left=rows[start]["state"]["steps_left"]
    engine(path,group,output=OUT,select_kick=decide,full_match=True,eligible=lambda s,k:s["steps_left"]==left)
    check(tick==len(rows),"Incomplete positioning match")


def main():
    check(read(PROMPTS/"decision.json")["advance"],"Hosted positioning replay failed")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),context=signature(Path(positioning_menu.__code__.co_filename)),
        model=signature(MODEL/"six-tick-run.npz"),method="Test the frozen public-state six-tick position estimate throughout "
        "ordinary Hard play. Use unchanged verified prefixes. After any input change, Inkling reacts throughout "
        "the entire remaining match. Replay the generated tape natively. Require both development groups to pass."))
    passed=True
    for group in ("public","archived"):
        paths=fixtures()[group]
        cache=cached_player(paths[0].parent)
        try:
            rows=collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        check(len(rows)==len(paths) and all(r["decisions"]==3001 for r in rows),"Incomplete games")
        report=comparison(rows)
        save(OUT/(group+"-scorecard.json"),report)
        print(group,report["totals"],report["passed"],flush=True)
        passed &= report["passed"]
    save(OUT/"decision.json",dict(advance=passed))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        play(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
