"""Compare the same movement choices with and without the effect on an opposing runner's offside position."""
from collections import Counter
from math import dist
from pathlib import Path
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature
from match_store import save
from player_context import KEY_TO_ACTION
from read_our_defensive_offside_line import HORIZON, OUT as STUDY, openings, read_line, result
from replay_box_entry_choices import fixtures
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT, projected
from shot_preparation import M, metres
from tactical_context import direction
from test_counterattack_outlet_context import cached_player


OUT = STUDY/"step-up-or-track"
SYSTEM = ("You control @ and defend the goal on the left. Keep the direct route to goal covered. "
          "Judge whether to meet the ball carrier, stay goal-side of a runner, or step out with your teammates. "
          "The line matters when the opponent plays a pass. Stepping after release cannot put its receiver offside. "
          "Pick one shown button."+MENU_SUFFIX)


def toward_goal(point,length):
    x,y=point
    d=max(.01,dist(point,(-M,0)))
    return (x+length*(-M-x)/d,y-length*y/d)


def menu(s,usual,info):
    if usual not in (*UNIT,"5","x","r","R"):
        return
    me,ball=info["me"],info["ball"]
    n,runner,carrier=info["defender"],info["runner"],info["carrier"]
    arrival=projected(s,"theirs",runner,4)
    touch=projected(s,"theirs",carrier,4)
    line=(min(me[0]+4,info["next_line"]),me[1]+max(-1.4,min(1.4,arrival[1]-me[1])))
    points=((line,"step toward the back line"),(toward_goal(arrival,1.6),f"track #{runner} goal-side"),
            (toward_goal(touch,2.5),f"block #{carrier}'s run at goal"))
    labels={usual:[]}
    for point,description in points:
        k=direction(point,me)
        if k in UNIT:
            labels.setdefault(k,[]).append(description)
    if len(labels)<2:
        return
    others=[dist(projected(s,"ours",j,4),touch) for j,on in enumerate(s["ours_active"]) if on and j not in (0,n)]
    nearest=min(others)
    intro=(f"@ #{n}, {M+me[0]:.1f} m from our goal line. Their #{carrier} has the ball {info['gap_to_ball']:.1f} m "
           f"from you. Your nearest teammate to his projected touch is {nearest:.1f} m away. "
           f"Their #{runner} is {info['gap_to_runner']:.1f} m from you, moving "
           f"{-(arrival[0]-info['target'][0]):+.1f} m toward our goal per 0.4 s at his present speed. ")
    reading=(f"You set the offside line. #{runner} is onside by {info['runner_onside']:.1f} m. "
             f"With you level with our #{info['anchor']}, that runner would be "
             f"{info['next_line']-info['target'][0]:.1f} m offside at the current ball position. "
             "The carrier can still dribble past a stepping defender. ")
    choices=" | ".join(f"{k}={KEY_TO_ACTION[k].replace('_',' ')}"+
                       (", "+", ".join(labels[k]) if labels[k] else "") for k in sorted(labels))
    return intro+choices,intro+reading+choices,dict(options=sorted(labels))


def cases(game):
    rows=game["decisions"]
    for t,info in openings(rows):
        row=rows[t]
        offered=menu(row["state"],row["reply"],info)
        if offered:
            yield (t,"deep defender",*offered)


def outcomes(future,initial):
    info=read_line(initial)
    grade=result(initial,future,info)
    grade["live_goals_against"]=future[-1]["score"][1]-initial["score"][1]
    grade["live_goals_for"]=future[-1]["score"][0]-initial["score"][0]
    entered=False
    run=0
    for z in future:
        if z["mode"]!="normal" or z["score"]!=initial["score"]:
            break
        team,n=z["possession"]
        run=run+1 if team==0 else 0
        if run>=3:
            break
        if team==1 and metres(z["ball"])[0]<info["line"]-1:
            entered=True
            break
    return dict(grade,opponent_through=entered)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),opening=signature(STUDY/"design.json"),
        method="Use every disjoint, eligible opening from the two Hard groups. Freeze the options and ordering "
        "across both texts. Compare position and purpose alone against adding the current offside margin, the "
        "marginal effect of our controlled defender and the dribbling risk. Inkling chooses the first action and "
        "every subsequent button through eight seconds. Require no extra goals against in either group, fewer "
        "goals against pooled or fewer attacks through the original line in both groups, no loss of pooled secure "
        "regains or goal difference. Rank eligible wording by fewer goals against, fewer breakthroughs, more regains."))
    scores={}
    for group in ("public","archived"):
        paths=fixtures()[group]
        cache=cached_player(paths[0].parent)
        try:
            records=collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        totals={k:Counter() for k in ("usual","basic","valued")}
        for e in records:
            for k,c in totals.items():
                selected=e["choices"][k]
                c.update(e["arms"][selected]["outcomes"])
                c.update(changes=int(selected!=e["choices"]["usual"]))
        saved=read(STUDY/(group+"-report.json"))
        check(len(records)<=saved["openings"] and all(len(a["buttons"])==HORIZON for e in records for a in e["arms"].values()),
              "Offside-line replay count differs")
        scores[group]=totals
        report=dict(openings=len(records),changes_from_wording=sum(e["choices"]["basic"]!=e["choices"]["valued"]
                    for e in records),totals=totals)
        save(OUT/(group+"-scorecard.json"),report)
        print(group,report,flush=True)
    def rank(k):
        measures=("live_goals_against","live_goals_for","opponent_through","regain")
        delta=[{m:c[k][m]-c["usual"][m] for m in measures} for c in scores.values()]
        ga,gf,through,regain=[sum(d[m] for d in delta) for m in measures]
        if (all(c[k]["changes"] for c in scores.values()) and all(d["live_goals_against"]<=0 for d in delta)
                and (ga<0 or all(d["opponent_through"]<0 for d in delta)) and regain>=0 and gf-ga>=0):
            return -ga,-through,regain
    eligible=[(value,k) for k in ("basic","valued") if (value:=rank(k)) is not None]
    save(OUT/"decision.json",dict(selected=max(eligible)[1] if eligible else None))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(SYSTEM,SYSTEM),outcomes)
    else:
        main()
