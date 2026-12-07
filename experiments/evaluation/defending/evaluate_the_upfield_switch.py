"""Verify the switch from the distant forward, then compare live Inkling continuations on every seed."""
from math import dist
from pathlib import Path
import sys
from time import sleep

from compare_clean_defenses import frozen_json
from hard_danger_receipt_evals import metrics
from hard_evals import check,read,signature,verified_game
from match_store import save
from shot_preparation import metres
from switch_when_the_ball_bypasses_the_forward import opening
from trace_the_sprint_players_matches import load,trace_path


def outcome(s,future):
    def gap(z):
        return dist(metres(z["ours"][z["active"]]),metres(z["ball"]))
    first=future[0]
    open_play=[]
    for z in future:
        if z["mode"]!="normal" or z["score"]!=s["score"]:
            break
        open_play.append(z)
    close=next((k for k,z in enumerate(open_play,1) if z["active"] and gap(z)<=8),None)
    return dict(**metrics(s,future),ticks=len(future),first_shirt=first["active"],first_gap=gap(first),
                changed_outfielder=first["active"] not in (0,s["active"]),ticks_to_within_8m=close)


def example(path):
    from evaluate_inkling import simulator_slot
    from finish_ground_outlet_matches import setup
    from football_loop import state
    from play_defensive_context_through_full_time import study
    dest=study("switch-upfield-player")/"observed-transition.json"
    p=trace_path("public",path)
    stamp=dict(source=signature(p),context=signature(Path(opening.__code__.co_filename)),code=signature(Path(__file__)))
    if dest.is_file():
        check(read(dest)["hashes"]==stamp,"Switch diagnostic has changed")
        return
    d=load(p)
    game=verified_game(path.parent,d["seed"])
    states,tape=d["states"],d["tape"]
    stop=next(t for t,s in enumerate(states) if s["score"][1])
    memory={}
    starts=[]
    for t in range(stop):
        cue=opening(memory,t,states[t],tape[t])
        if cue and cue["menu"] and stop-t<=80:
            starts.append((t,cue))
    check(len(starts)==1,"Different attack from the identified coaching match")
    t,cue=starts[0]
    arms={}
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0]
            for button in tape[:t]:
                raw=env.step(ids[keys[button]])[0][0]
            check(state(raw,game["view"],game["features"])==states[t],"Upfield replay diverged before switch")
            snap=env.get_state()
            for label,button in (("usual",tape[t]),("switch","w"),("idle","5")):
                for repeat in range(2):
                    env.set_state(snap)
                    future=[state(env.step(ids[keys[b]])[0][0],game["view"],game["features"])
                            for b in (button,*tape[t+1:t+80])]
                    if repeat:
                        check(previous==future,"Upfield switch example failed to reproduce")
                    if label=="usual":
                        check(future==states[t+1:t+81],"Original transition differs")
                    previous=future
                arms[label]=outcome(states[t],future)
        finally:
            env.close()
    save(dest,dict(hashes=stamp,seed=d["seed"],tick=t,first_concession=stop,cue=cue,arms=arms,
                   method="One coaching case selected after conceding. Only the first input changes. The two repeated "
                   "continuations follow the original remaining buttons. Whole-match comparisons use live decisions."))
    print("Observed transition",arms,flush=True)


def main():
    from compare_box_cover_on_the_sprint_player import compare
    from play_defensive_context_through_full_time import main as play,settings,study
    from replay_box_entry_choices import fixtures
    dest=study("switch-upfield-player")
    dest.mkdir(exist_ok=True)
    groups=fixtures()
    path=next(p for p in groups["public"] if p.stem=="match-710045615")
    if sys.argv[1:]==["verify"]:
        example(path)
        return
    check(not sys.argv[1:],"Use verify with the football interpreter or no arguments with the training interpreter")
    while not (dest/"observed-transition.json").exists():
        sleep(5)
    ex=read(dest/"observed-transition.json")
    check(ex["arms"]["switch"]["changed_outfielder"] and
          ex["arms"]["switch"]["first_gap"]<ex["arms"]["usual"]["first_gap"],"Switch failed to select a nearer defender")
    frozen_json(dest/"paired-plan.json",dict(code=signature(Path(__file__)),policy=settings("switch-upfield-player"),
          example=signature(dest/"observed-transition.json"),method="Prompt on four consecutive observations with "
          "the same outfielder stranded at least 12 m upfield and 18 m from the ball, another outfielder within 12 m "
          "and at least 14 m closer. Include all 40 public fixtures and report them both with and without the coaching "
          "seed. Compare the first diverging button and the following eight seconds of actual hosted play. Require "
          "full-match gains against both the sprint player and original incumbent to advance to the separate 60."))
    for group,suffix in (("public",""),("archived","-archive")):
        original="reassess-duel-speed"+suffix
        policy="switch-upfield-player"+suffix
        play(policy)
        better=compare(group,original,policy,"bypassed_choices")
        paired=read(study(policy)/"against-sprint-player.json")
        inputs=[]
        for g in paired["pairs"]:
            t=g["first_changed_frame"]
            if t is None:
                continue
            fixture=next(p for p in groups[group] if int(p.stem[6:])==g["seed"])
            p=trace_path(group,fixture)
            while not p.exists():
                sleep(5)
            old=load(p)
            r=read(study(policy)/policy/f'seed-{g["seed"]}.json')["records"][0]
            e=next(v for v in r["bypassed_choices"] if v["tick"]==t)
            check(e["active"]==old["states"][t]["active"] and old["tape"][t]!=e["key"]=="w",
                  "First difference was not the upfield player's switch")
            inputs.append(dict(seed=g["seed"],tick=t,expected_nearest=e["nearest"],
                               usual=outcome(old["states"][t],old["states"][t+1:t+81]),switch=e["after"]))
        from hard_eval_metrics import comparison
        held=[r for r in paired["pairs"] if r["seed"]!=ex["seed"]]
        card=comparison(held)
        save(study(policy)/"switch-outcomes.json",dict(matches=len(held),excluding_coaching_seed=card["totals"],
                                                      first_differences=inputs))
        if not better or not read(study(policy)/"scorecard.json")["passed"] or not card["passed"]:
            break


if __name__=="__main__":
    main()
