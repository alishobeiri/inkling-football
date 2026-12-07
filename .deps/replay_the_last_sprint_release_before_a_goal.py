"""Test whether the last release actually cost a clean sheet on the sprint player's new concessions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_danger_receipt_evals import metrics
from hard_evals import check,read,signature,verified_game
from match_store import save
from passing_targets import held_key
from replay_box_entry_choices import fixtures
from review_clean_sheets_after_sprint_changes import OUT as STUDY, POLICY
from play_defensive_context_through_full_time import study
from short_pass_projection import UNIT


OUT=STUDY/"last-sprint-release"


def inspect(job):
    from football_loop import state
    path,case,decision=job
    t = decision["tick"]
    goal = case["conceding_attack"]["scoring_transition"]+1
    g = verified_game(path.parent,case["seed"])
    packet = study(POLICY)/POLICY/f'seed-{case["seed"]}.json'
    check(case["sources"]==[signature(path),signature(packet)],"Source of sprint error changed")
    r = read(packet)["records"][0]
    tape = controls(r,"".join(row["reply"] for row in g["decisions"]))
    intended = decision["original"]
    check(intended in UNIT and tape[t]=="R" and 0<goal-t<=50,"Wrong changed input")
    with simulator_slot():
        env,keys,ids = setup(g,path)
        try:
            raw=env.reset()[0]
            for b in tape[:t]:
                raw=env.step(ids[keys[b]])[0][0]
            start=state(raw,g["view"],g["features"])
            check(start["score"]==case["conceding_attack"]["score_before"] and "sprint" in start["sticky"],
                  "Different score or speed at brake")
            snap=env.get_state()
            branches={}
            for label,b in (("release","R"),("steer",intended),("idle","5")):
                other=None
                for _ in range(2):
                    env.set_state(snap)
                    now = [state(env.step(ids[keys[k]])[0][0],g["view"],g["features"])
                           for k in [b,*tape[t+1:t+80]]]
                    if other is not None:
                        check(now==other,"Sprint branch did not reproduce")
                    other=now
                when=next((j for j,s in enumerate(now,1) if s["score"][1]>start["score"][1]),None)
                if label=="release":
                    check(when==goal-t,"Archived first concession did not reproduce")
                branches[label]=dict(first_goal_against=when,sprint_after="sprint" in now[0]["sticky"],
                                     by_5s=metrics(start,now[:50]),by_8s=metrics(start,now))
        finally:
            env.close()
    return dict(seed=g["seed"],tick=t,original_goal=goal,underlying_direction=intended,held_direction=held_key(start),
                original_score=start["score"],branches=branches)


def main():
    source=STUDY/"results.json"
    review=read(source)
    paths={int(p.stem[6:]):p for p in fixtures()["public"]}
    jobs=[]
    for c in review["fixtures"]:
        if c["clean_sheet"]!="lost":
            continue
        e=c["conceding_attack"]
        choices=[d for d in e["changed_sprint_on_attack"] if d["key"]=="R" and
                 0 < e["scoring_transition"]+1-d["tick"] <= 50 and d["tick"]+80<=3001]
        if choices:
            jobs.append((paths[c["seed"]],c,choices[-1]))
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(evaluator=signature(Path(__file__)),source=signature(source),
        method="For each development fixture newly conceding, take the last actual sprint release during its scoring "
               "attack within five seconds of goal with eight seconds of follow-up. Compare a single release, steering "
               "as originally requested, and one idle input retaining sprint. Replay the same later candidate buttons "
               "and repeat each branch twice. These selected regressions identify fixable mistakes."))
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(inspect,jobs))
    counts={}
    for arm in ("release","steer","idle"):
        c=Counter(cases=len(rows))
        for row in rows:
            b=row["branches"][arm]
            c.update(conceded_by_5s=int(b["by_5s"]["conceded"]),conceded_by_8s=int(b["by_8s"]["conceded"]),
                     recovered_by_5s=int(b["by_5s"]["regain"] is not None))
        counts[arm]=c
    save(OUT/"results.json",dict(newly_conceding=review["clean_sheets"]["lost"],counts=counts,cases=rows))
    print(counts,flush=True)


if __name__=="__main__":
    main()
