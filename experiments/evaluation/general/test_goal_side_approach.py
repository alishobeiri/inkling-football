"""Ask Inkling to choose its approach before a potential recovery at 0–0."""
from collections import Counter
from math import dist, hypot
from pathlib import Path
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature
from learn_regain_approach_warning import OUT as WARNING, inputs
from match_store import save
from player_context import KEY_TO_ACTION
from receiver_interception_risk import estimate
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player
from test_outlet_before_predicted_regain import outcomes


OUT = WARNING/"goal-side-approach"
SYSTEM = ("You defend the left goal as @. A challenge may be coming. Choose your running direction before "
          "contact. Stay close enough to play the ball. If the opponent gets there first, protect the path "
          "to goal. If you win it, leave room for your next touch." + BALANCED_SUFFIX)


def offer(state, original, model):
    if state["score"]!=[0,0] or original not in UNIT or not (-1 < state["ball"][0] <= -.33):
        return
    x = inputs(state)
    if x is None or (prob:=estimate(x,model)) < model["cut"]:
        return
    n = state["active"]
    me = metres(state["ours"][n])
    ball = metres(state["ball"])
    side,shirt = state["possession"]
    moving = metres(state["theirs_direction"][shirt] if side==1 else state["ball_direction"])
    arrival = tuple(a+3*b for a,b in zip(ball,moving))
    gx,gy = -54.4-arrival[0],-arrival[1]
    length = hypot(gx,gy)
    if length<1:
        return
    # Aim just goal-side of the projected contest. Allow for the defender's current momentum.
    target = (arrival[0]+gx/length,arrival[1]+gy/length)
    velocity = metres(state["ours_direction"][n])
    drift = tuple(a+1.6*b for a,b in zip(me,velocity))
    ends = {k:tuple(a+u for a,u in zip(drift,direction)) for k,direction in UNIT.items()}
    other = min(ends,key=lambda k:dist(ends[k],target))
    if other==original or dist(ends[original],target)-dist(ends[other],target)<.6:
        return
    owner = "Ball loose" if side<0 else f"Their #{shirt} has the ball"
    def option(k):
        point = ends[k]
        ahead = ((point[0]-arrival[0])*gx+(point[1]-arrival[1])*gy)/length
        label = "goal-side" if ahead>=0 else "upfield"
        return (f"{k}=move {KEY_TO_ACTION[k].replace('_',' ')}. Estimated position in 0.3 s "
                f"{dist(point,arrival):.1f} m from the contest, {abs(ahead):.1f} m {label} of it")
    text = (f"0-0. {owner}, {ball[0]+54.4:.0f} m from our goal line. @ #{n} is {dist(me,ball):.1f} m "
            f"from the ball. On the usual approach your chance of winning it within 0.4 s is {prob:.0%}. "
            + option(original)+" | "+option(other))
    return text,dict(options=[original,other],alternative=other)


def cases(game):
    model = read(WARNING/"model.json")
    for t,row in enumerate(game["decisions"][:-80]):
        if row["state"]["score"]!=[0,0]:
            break
        offered = offer(row["state"],row["reply"],model)
        if offered:
            text,tag = offered
            tag["comparison_prompts"] = {"hosted":(SYSTEM,text)}
            yield t,"goal-side approach",text,text,tag
            return


def main():
    check(read(WARNING/"decision.json")["advance"],"Unvalidated forecast")
    OUT.mkdir(exist_ok=True)
    groups={k:v for k,v in read(WARNING/"design.json")["fixtures"].items() if k in ("public","archived")}
    frozen_json(OUT/"design.json",dict(fixtures=groups,model=signature(WARNING/"model.json"),system=SYSTEM,
        evaluator=signature(Path(__file__)),method="Use the first scoreless forecasted challenge in our third "
        "where aiming one metre goal-side of the projected contest changes the direction and improves the "
        "projected approach by at least 0.6 m. Compare the two native directions for eight seconds with the "
        "regular hosted policy controlling the follow-up. Check full-time scores separately against the lead-protecting player."))
    report = {}
    for group,files in groups.items():
        paths = list(map(Path,files))
        cache = cached_player(paths[0].parent)
        try:
            cases_played = collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        result = {}
        for arm in ("usual","goal_side","hosted"):
            totals=Counter()
            for case in cases_played:
                key=case["choices"][arm]
                o=case["arms"][key]["outcomes"]
                totals.update({k:int(o[k]) for k in ("won_by_04s","controlled_ticks_3s","secure_outlet_3s",
                                                     "their_box_entry","goals_for","goals_against")})
                totals["changes"] += key!=case["choices"]["usual"]
            result[arm]=totals
        report[group]=dict(situations=len(cases_played),groups=result)
        save(OUT/"results.json",report)
        print(group,report[group],flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(),outcomes,diagnostic_buttons=lambda tag:{"goal_side":tag["alternative"]})
    else:
        main()
