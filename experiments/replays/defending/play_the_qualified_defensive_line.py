"""Evaluate a passing or dribbling read only if it improved the same defensive positions in replay."""
from pathlib import Path
import sys
from time import sleep

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import check,read,signature,verified_game
from let_inkling_set_the_defensive_line import OUT as GEOMETRY,SYSTEM,menu
from match_store import save
from outlet_pass_intent import pair
from read_our_defensive_offside_line import HORIZON,OUT as LINE,read_line
from replay_box_entry_choices import fixtures
from show_the_defender_the_pass_and_dribble_odds import FORECAST,OUT as ODDS,old_record,with_forecast
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import engine


OUT=LINE/"full-matches"


def select():
    choices=[]
    geo=read(GEOMETRY/"decision.json")["selected"]
    if geo is not None:
        choices.append((geo,GEOMETRY))
    if read(ODDS/"decision.json")["advance"]:
        choices.append(("forecast",ODDS))
    ranks={}
    for k,folder in choices:
        changes=[]
        for group in ("public","archived"):
            totals=read(folder/(group+"-scorecard.json"))["totals"]
            changes.append({v:totals[k][v]-totals["usual"][v] for v in (
                "live_goals_against","opponent_through","regain")})
        ranks[k]=[-sum(r["live_goals_against"] for r in changes),-max(r["live_goals_against"] for r in changes),
                  -sum(r["opponent_through"] for r in changes),sum(r["regain"] for r in changes),int(k!="forecast")]
    return dict(selected=max(ranks,key=ranks.get) if ranks else None,ranks=ranks)


def play(path,group):
    name=read(OUT/"selection.json")["selected"]
    g=verified_game(path.parent,int(path.stem[6:]))
    rows=g["decisions"]
    if name=="forecast":
        picks=read(ODDS/"choices"/group/path.name)
        check(picks["source"]==signature(path),"Restarted on different defensive footage")
        known={int(t):v["button"] for t,v in picks["picks"].items()}
        heads=read(FORECAST/"estimates.json")["models"]["movement"]
    else:
        known={t:e["choices"][name] for t,e in old_record(path,group).items()}
        heads=None
    def describe(s,usual,info):
        offered=menu(s,usual,info)
        if not offered:
            return
        basic,valued,tag=offered
        text=with_forecast(valued,tag,s,heads) if name=="forecast" else valued if name=="valued" else basic
        return text,tag["options"]
    next_review=0
    start=None
    for t,row in enumerate(rows):
        if t<next_review or (info:=read_line(row["state"])) is None:
            continue
        if describe(row["state"],row["reply"],info):
            check(t in known or t>=len(rows)-HORIZON,"Missing archived opening")
            if known.get(t)!=row["reply"]:
                start=t
                break
        next_review=t+HORIZON
    if start is None:
        save(OUT/group/path.name.replace("match-","seed-"),dict(records=[dict(seed=g["seed"],decisions=len(rows),
            current=g["score"],challenger=g["score"],source_sha256=signature(path),first_changed_frame=None)]))
        return
    tick=start
    def decide(s,usual,choose,**unused):
        nonlocal tick,next_review
        t=tick
        tick+=1
        if t<next_review or (info:=read_line(s)) is None:
            return usual,None
        next_review=t+HORIZON
        view=describe(s,usual,info)
        if not view:
            return usual,None
        text,options=view
        answer=choose(pair(SYSTEM,text))
        check(answer in options and (t!=start or t not in known or answer==known[t]),"Line choice failed verification")
        return answer,dict(message=text,answer=answer,runner=info["runner"])
    left=rows[start]["state"]["steps_left"]
    engine(path,group,output=OUT,select_kick=decide,full_match=True,eligible=lambda s,k:s["steps_left"]==left)
    check(tick==len(rows),"Line defense did not finish the match")


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),line=signature(GEOMETRY/"design.json"),
        forecast=signature(ODDS/"design.json"),method="Play the strongest qualifying wording once on the full 40+60 "
        "Hard development games. Preselect on the paired eight-second replay gates, then rank eligible versions by "
        "pooled concessions prevented, worst-cohort concessions, fewer attacks breaking the original line, more "
        "recoveries and simpler wording. Include unchanged fixtures and decisions through the final second. Resume "
        "reactive hosted play after every new choice. Require both full-time groups to improve before a fresh test."))
    while not all((p/"decision.json").exists() for p in (ODDS,GEOMETRY)):
        sleep(5)
    selected=select()
    frozen_json(OUT/"selection.json",selected)
    if selected["selected"] is None:
        save(OUT/"decision.json",dict(played=False,advance=False))
        return
    passed=True
    for group in ("public","archived"):
        paths=fixtures()[group]
        cache=cached_player(paths[0].parent)
        try:
            matches=collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        check(len(matches)==len(paths) and all(r["decisions"]==3001 for r in matches),"Incomplete full games")
        report=comparison(matches)
        save(OUT/(group+"-scorecard.json"),report)
        print(group,report["totals"],report["passed"],flush=True)
        passed &= report["passed"]
    save(OUT/"decision.json",dict(played=True,advance=passed))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        play(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
