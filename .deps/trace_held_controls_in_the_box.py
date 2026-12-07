"""Isolate changed buttons whose direction and sprint were already held."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from action_availability import held_buttons
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_evals import TRIALS, check, first_difference, read, signature, verified_game
from match_store import save


TRIAL=TRIALS/"cover-at-first-box-disagreement-v1"
OUT=TRIAL/"held-controls-at-the-first-change"


def trace(path):
    from football_loop import state
    a,b=(verified_game(path.parent.parent/arm,int(path.stem[6:])) for arm in ("current","challenger"))
    t=first_difference(a,b)
    if t is None:
        return dict(seed=a["seed"],changed=False)
    rows,other=a["decisions"],b["decisions"]
    first,second=rows[t]["reply"],other[t]["reply"]
    same={*held_buttons(rows[t]["state"]),"5"}
    visible=next((j-t for j in range(t+1,len(rows)) if rows[j]["state"]!=other[j]["state"]),None)
    result=dict(seed=a["seed"],tick=t,changed=True,keys=[first,second],held=sorted(same-{"5"}),
                both_continue=first in same and second in same,live_pitch_difference_after_ticks=visible,
                full_time=[a["score"],b["score"]])
    if not result["both_continue"]:
        return result
    with simulator_slot():
        env,keys,ids=setup(a,path)
        try:
            raw=env.reset()[0]
            for row in rows[:t]:
                raw=env.step(ids[row["action"]])[0][0]
            check(state(raw,12,a["features"])==rows[t]["state"],"Different native kickoff or history")
            snap=env.get_state()
            for key in (first,second):
                env.set_state(snap)
                first_visible=None
                for i in range(t,len(rows)):
                    observations,_,done,_=env.step(ids[keys[key]] if i==t else ids[rows[i]["action"]])
                    actual=state(observations[0],12,a["features"])
                    expected=rows[i+1]["state"] if i+1<len(rows) else a["final_state"]
                    if actual!=expected and first_visible is None:
                        first_visible=i-t+1
                check(done,"Match did not finish")
                if key==first:
                    check(first_visible is None,"Incumbent replay differed")
                else:
                    result.update(same_tail_first_difference_after_ticks=first_visible,
                                  same_tail_end_score=actual["score"],ticks_replayed=len(rows)-t)
        finally:
            env.close()
    return result


def main():
    from pathlib import Path
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),matches=signature(TRIAL/"confirmation.json"),
        method="Review all forty completed paired fixtures. From the first changed button, if both keys already "
        "continue the held controls, replay both keys through full time with identical subsequent native inputs. "
        "Check every observed state against the original. Compare with the actual independently reacting players."))
    paths=sorted(TRIAL.glob("confirmation-batch-*/current/match-*.json"))
    check(len(paths)==40,"Missing normal traces")
    with ProcessPoolExecutor(3) as pool:
        cases=list(pool.map(trace,paths))
    both=[r for r in cases if r.get("both_continue")]
    summary=dict(matches=len(cases),changed=sum(r["changed"] for r in cases),both_continue=len(both),
        identical_with_same_later_inputs=sum(r["same_tail_first_difference_after_ticks"] is None for r in both),
        identical_on_live_trajectories=sum(r["live_pitch_difference_after_ticks"] is None for r in both),
        fixed_follow_up_ticks=sum(r["ticks_replayed"] for r in both))
    save(OUT/"result.json",dict(summary=summary,cases=cases))
    print(summary,flush=True)


if __name__=="__main__":
    main()
