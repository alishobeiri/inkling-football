"""Test a replay-supported defensive option or a running return pass in paired full matches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys

from audit_new_qualifications import audit
from box_approach import briefing as defend
from branch_box_approach import OUT as BOX
from defensive_switch import SWITCH_RULES
from match_analysis import score_totals
from match_store import load_match, save
from passing_reward import passing_stats
from phase_controls import KEEPER_RULES
from player_context import system_prompt
from pressure_controls import PRESSURE_RULES
from return_run import GUIDE as PASS_GUIDE, briefing as combine
from return_combination import GUIDE as RETURN_GUIDE, briefing as one_two
from carrier_turn import briefing as read_run
from clearance_release import GUIDE as CLEARANCE_GUIDE,briefing as clearance
from shoulder_challenge import GUIDE as SHOULDER_GUIDE,briefing as shoulder
from duel_forecast import briefing as duel_forecast
from goal_kick_landing import GUIDE as GOAL_KICK_GUIDE,briefing as goal_kick,opposing as opposing_goal_kick
from shooting_lane import GUIDE as SHOT_GUIDE,briefing as shot_warning
from receive_outlet import GUIDE as OUTLET_GUIDE,briefing as receive_outlet,read as third_player
from pass_counter_risk import GUIDE as PASS_RISK_GUIDE,briefing as pass_risk
from pass_comparison import briefing as compare_passes
from receiver_pressure import GUIDE as RECEIVER_GUIDE,briefing as pressure_at_target
from pass_destination import GUIDE as DESTINATION_GUIDE,briefing as destination
from opponent_scout import briefing as opponent_profile
from guard_receiver import marking_menu
from sampling_protocol import MENU_SUFFIX
from test_restart_flight import CACHE, ROOT, SCENARIO, fixtures, qualification, twenty_clean_wins
from verify_switch_pressure import PARENT

PASS = BOX.parent/"return-run"
KEEPER_GUIDE = ("You control @. Our goal is left. Compare the outfielder's position and the route from the carrier "
                "to the keeper. Choose whether to keep the usual line or intervene. A keeper call lasts up to "
                "1.2 seconds and player pressure up to 0.8 seconds. Other outfield controls still work during a call.")


def measure(out,stage,mode,seeds,policies):
    fs = json.loads((PARENT/"features.json").read_text())
    if mode != "original":
        feature, payload = policies[mode]
        fs[feature] = payload
    scores, choices, passes = [],Counter(),Counter()
    for g in fixtures(out/stage/mode,fs,seeds):
        rows = g["decisions"]
        scores.append(g["score"])
        passes.update(passing_stats(g))
        if out.parent.name=="third-player-outlet":
            for i,r in enumerate(rows):
                info=third_player(rows,i)
                if not info or info["gap"]>4.5 or info["depth"]>54.4:
                    continue
                choices["pressured_receptions"]+=1
                s=r["state"]
                for after in rows[i+1:i+41]:
                    z=after["state"]
                    if z["mode"]!="normal" or z["score"]!=s["score"]:
                        break
                    if z["possession"][0]==1:
                        choices["lost_after_reception"]+=1
                        break
                    if z["possession"][0]==0 and z["possession"][1]!=s["active"]:
                        choices["completed_after_reception"]+=1
                        choices["reached_third_player"]+=z["possession"][1]==info["receiver"]
                        break
        if out.parent.name=="opponent-goal-kicks":
            for i,r in enumerate(rows[1:],1):
                if not opposing_goal_kick(rows[i-1]["state"]) or r["state"]["mode"]!="normal":
                    continue
                choices["opposing_goal_kicks"]+=1
                for following in rows[i:i+60]:
                    z=following["state"]
                    if z["mode"]!="normal" or z["score"]!=r["state"]["score"]:
                        break
                    if z["possession"][0]>=0:
                        choices["first_ours"]+=z["possession"][0]==0
                        choices["first_theirs"]+=z["possession"][0]==1
                        break
        if mode == "original":
            continue
        for i,r in enumerate(rows):
            cue = {"return_run":combine,"return_combination":one_two,"box_approach":defend,"carrier_turn":read_run,
                   "clearance_release":clearance,"shoulder_challenge":shoulder,"duel_forecast":duel_forecast,
                   "goal_kick_landing":goal_kick,"shooting_lane":shot_warning,"receive_outlet":receive_outlet,
                   "pass_counter_risk":pass_risk,"pass_comparison":compare_passes,"receiver_pressure":pressure_at_target,
                   "pass_destination":destination,"opponent_scout":opponent_profile,"marking_menu":marking_menu}[feature](g,i)
            if cue is None:
                continue
            key = r["reply"]
            assert key in cue[1]
            choices["offered"] += 1
            if feature=="marking_menu":
                marks=cue[2]["targets"]
                choices["two_runners"]+=len(marks)==2
                if key in marks:
                    choices[f"moved_to_mark_{marks[key]}"]+=1
                continue
            if feature=="opponent_scout":
                choices["on_ball" if cue[2]["on_ball"] else "off_ball"]+=1
                continue
            if feature=="pass_destination":
                choices["named_receivers"]+=cue[2]["named"]
                continue
            if feature=="receiver_pressure":
                choices["same_receiver"]+=cue[2]["same"]
                choices["lower_first_touch_risk"]+=key==cue[2]["button"]
                continue
            if feature=="pass_comparison":
                choices["two_passes"]+=cue[2]["pair"]
                choices["agreed_with_forecast"]+=key==cue[2]["favored"]
                continue
            if feature=="pass_counter_risk":
                if key==cue[2]["button"]:
                    choices[cue[2]["phase"]]+=1
                continue
            if feature=="receive_outlet":
                if key==cue[2]["button"]:
                    choices[cue[2]["phase"]]+=1
                continue
            if feature=="shooting_lane":
                info=cue[2]
                if info["phase"]=="challenge" and key==info["button"]:
                    choices["took_challenge"]+=1
                    if key=="c" and i+1<len(rows):
                        after=rows[i+1]["state"]
                        if after["mode"]=="normal" and after["score"]==r["state"]["score"]:
                            assert "pressure" in after["sticky"]
                continue
            if feature=="goal_kick_landing":
                if key==cue[2]["button"]:
                    choices["took_new_route"]+=1
                    choices["covered_second_ball"]+=cue[2]["cover"]
                continue
            if feature=="duel_forecast":
                choices["outside_original"] += key not in cue[2]
                continue
            if feature=="shoulder_challenge":
                if cue[2]=="challenge" and key==cue[1][1]:
                    choices["intervened"]+=1
                    if key=="c" and i+1<len(rows):
                        after=rows[i+1]["state"]
                        if after["mode"]=="normal" and after["score"]==r["state"]["score"]:
                            assert "pressure" in after["sticky"]
                continue
            if feature=="clearance_release":
                detail=cue[2]
                if key!=detail["button"]:
                    continue
                phase=detail["phase"]
                choices[phase]+=1
                if phase=="release":
                    choices["intervened"]+=1
                if phase=="pass":
                    s=r["state"]
                    for future in rows[i+1:i+41]:
                        z=future["state"]
                        if z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"][0]==1:
                            break
                        if z["possession"][0]==0 and z["possession"][1]!=s["active"]:
                            choices["reached_a_teammate"]+=1
                            choices["intervened"]+=z["possession"][1]==detail["receiver"]
                            choices["reached_keeper"]+=z["possession"][1]==0
                            break
                continue
            if feature=="carrier_turn":
                choices["intervened"]+=key!=cue[1][0]
                continue
            if feature=="box_approach":
                if cue[2] != "release" and key == {"keeper":"g","press":"c","slide":"t"}[cue[2]]:
                    choices["intervened"] += 1
                    choices[cue[2]] += 1
                continue
            if key != cue[2]["button"]:
                continue
            if key != "p":
                choices["followed_through" if cue[2].get("phase")=="follow" else "aimed"] += 1
                continue
            choices["attempted_return"] += 1
            s = r["state"]
            for row in rows[i+1:i+41]:
                z = row["state"]
                if z["mode"] != "normal" or z["score"] != s["score"] or z["possession"][0] == 1:
                    break
                if z["possession"][0] == 0 and z["possession"][1] != s["active"]:
                    choices["reached_a_teammate"] += 1
                    choices["intervened"] += z["possession"][1] == cue[2]["passer"]
                    break
    return dict(**score_totals(scores),scores=scores,choices=choices,passing=passes)


def main(task):
    if task=="neutral-marker":
        out,first=BOX.parent/"guard-receiver/choose-marker/neutral-menus",12933
        probe=json.loads((out/"probe.json").read_text())
        if not probe["reacted"]:
            return
        policies={m:("marking_menu",dict(mode=m,system=probe["system"])) for m in ("neutral","matchups")}
    elif task=="choose-marker":
        out,first=BOX.parent/"guard-receiver/choose-marker/full-matches",12873
        policies={m:("marking_menu",dict(mode=m)) for m in ("menu_only","nine","any")}
    elif task=="opponent-profile":
        out,first=BOX.parent/"guard-receiver/full-matches",12813
        policies={m:("opponent_scout",dict(shirt=9,detail=m)) for m in ("menu_only","profile","cover")}
    elif task=="destination":
        project=BOX.parent/"pass-counter-risk"
        out,first=project/"destination/full-matches",12753
        fitted=json.loads((out.parent/"validation.json").read_text())
        if not fitted["usable"]:
            return
        counter=json.loads((project/"calibration.json").read_text())["config"]
        system=system_prompt(12,SCENARIO,1,DESTINATION_GUIDE)+MENU_SUFFIX
        policies={"receiver":("pass_destination",dict(fitted["config"],counter=counter,system=system))}
    elif task=="protect-lead":
        project=BOX.parent/"pass-counter-risk"
        out,first=project/"protect-lead",12693
        config=json.loads((project/"calibration.json").read_text())["config"]
        system=system_prompt(12,SCENARIO,1,PASS_RISK_GUIDE)+MENU_SUFFIX
        usual=dict(config,mode="outlet",system=system)
        policies={"uncoached":("pass_counter_risk",usual),
                  "ahead":("pass_counter_risk",dict(usual,only_when_ahead=True))}
    elif task=="coached-passes":
        project=BOX.parent/"pass-counter-risk"
        out,first=project/"coaching/full-matches",12633
        data=json.loads((project/"calibration.json").read_text())
        guides={"uncoached":PASS_RISK_GUIDE}
        for name in ("astra","fable"):
            guides[name]=PASS_RISK_GUIDE+"\n"+(out.parent/(name+".txt")).read_text().strip()
        # Both instructions refer to the usual action. Only the selective outlet
        # menu actually identifies it and reports the covering defenders.
        policies={name:("pass_counter_risk",dict(data["config"],mode="outlet",system=system_prompt(12,SCENARIO,1,guide)+MENU_SUFFIX))
                  for name,guide in guides.items()}
    elif task=="receiver-pressure":
        project=BOX.parent/"pass-counter-risk"
        out,first=project/"receiver-pressure/full-matches",12573
        data=json.loads((out.parent/"calibration.json").read_text())
        if not data["usable"]:
            print("First-touch risk did not qualify on reserved games",flush=True)
            return
        counter=json.loads((project/"calibration.json").read_text())["config"]
        system=system_prompt(12,SCENARIO,1,RECEIVER_GUIDE)+MENU_SUFFIX
        policies={m:("receiver_pressure",dict(data["config"],counter=counter,mode=m,system=system))
                  for m in ("different_runner","either_delivery")}
    elif task in ("pass-risk","compare-passes"):
        project=BOX.parent/"pass-counter-risk"
        out,first=(project/"full-matches",12453) if task=="pass-risk" else (project/"existing-options",12513)
        data=json.loads((project/"calibration.json").read_text())
        if not data["usable"]:
            print("The pass-risk warning did not pass calibration",flush=True)
            return
        prompt=system_prompt(12,SCENARIO,1,PASS_RISK_GUIDE)+MENU_SUFFIX
        feature,modes=("pass_counter_risk",("delivery","outlet")) if task=="pass-risk" else ("pass_comparison",("described","ranked"))
        policies={m:(feature,dict(data["config"],mode=m,system=prompt)) for m in modes}
    elif task=="third-player":
        out,first=BOX.parent/"third-player-outlet/full-matches",12273
        decision=json.loads((out.parent/"replays/decision.json").read_text())
        if not decision.get("advance"):
            print("The third-player pass did not qualify in matched replays",flush=True)
            return
        mode=decision["mode"]
        guide=system_prompt(12,SCENARIO,1,OUTLET_GUIDE)+MENU_SUFFIX
        policies={mode:("receive_outlet",dict(mode=mode,system=guide))}
    elif task=="shot-warning":
        out,first=BOX.parent/"anticipate-shot/full-matches",12213
        result=json.loads((out.parent/"calibration.json").read_text())
        if not result["warning"]:
            print("The shot warning did not pass calibration",flush=True)
            return
        system=system_prompt(12,SCENARIO,1,SHOT_GUIDE)+"\n"+PRESSURE_RULES+MENU_SUFFIX
        policies={mode:("shooting_lane",dict(result["config"],mode=mode,system=system,use_aim=result["use_aim"]))
                  for mode in ("block","press")}
    elif task=="goal-kick":
        out,first=BOX.parent/"opponent-goal-kicks/full-matches",12153
        data=json.loads((out.parent/"calibration.json").read_text())
        if not data["usable"]:
            print("The goal-kick prediction did not pass calibration",flush=True)
            return
        system=system_prompt(12,SCENARIO,1,GOAL_KICK_GUIDE)+MENU_SUFFIX
        policies={mode:("goal_kick_landing",dict(data["config"],mode=mode,system=system)) for mode in ("meet","second_ball")}
    elif task in ("forecast","board"):
        out,first=BOX/"defender-turn/forecast-next-touch/full-matches",12033
        if task=="board":
            out,first=out.parent/"close-up-map/full-matches",12093
        decision=json.loads((out.parent/"decision.json").read_text())
        if not decision.get("advance"):
            print("The duel forecast did not qualify for full matches",flush=True)
            return
        config=decision["config"]
        policies={config["style"]:("duel_forecast",config)}
    elif task=="shoulder":
        out,first=BOX.parent/"shoulder-challenge",11973
        guide=system_prompt(12,SCENARIO,1,SHOULDER_GUIDE)+"\n"+PRESSURE_RULES+MENU_SUFFIX
        policies={mode:("shoulder_challenge",dict(mode=mode,system=guide)) for mode in ("press","step")}
    elif task=="clearance":
        out,first=BOX.parent/"clear-or-recycle",11913
        guide=system_prompt(12,SCENARIO,1,CLEARANCE_GUIDE)+MENU_SUFFIX
        policies={mode:("clearance_release",dict(mode=mode,system=guide)) for mode in ("release","recycle")}
    elif task == "return":
        out, first = PASS, 11673
        model = json.loads((BOX.parent/"switch-of-play/receiver-forecast/model.json").read_text())
        prompt = system_prompt(12,SCENARIO,1,PASS_GUIDE)+MENU_SUFFIX
        policies = {m:("return_run",dict(model,system=prompt,approach=m)) for m in ("combination","under_pressure")}
    elif task == "one-two":
        out,first=PASS/"ahead-of-ball",11793
        decision=json.loads((PASS/"paired-windup/selective-decision.json").read_text())
        assert decision["advance"] and decision["selected"]["rule"]=="ahead" and decision["selected"]["mode"]=="aim_then_kick"
        policies={"one-two":("return_combination",dict(system=system_prompt(12,SCENARIO,1,RETURN_GUIDE)+MENU_SUFFIX))}
    elif task == "turn":
        out,first=BOX/"defender-turn/read-the-run/full-matches",11853
        decision=json.loads((out.parent/"decision.json").read_text())
        if not decision.get("advance"):
            print("Movement prompt stopped on archived positions",flush=True)
            return
        policies={"motion":("carrier_turn",decision["config"])}
    elif task == "defend":
        out, first = BOX/"full-matches",11613
        prompt = "\n".join((system_prompt(12,SCENARIO,1,KEEPER_GUIDE),PRESSURE_RULES,SWITCH_RULES,KEEPER_RULES))+MENU_SUFFIX
        policies = {}
        rule = json.loads((BOX/"decision.json").read_text())
        if rule.get("advance"):
            policies["fixed"] = ("box_approach",dict(mode=rule["mode"],subset=rule["subset"],system=prompt))
        learned = json.loads((BOX/"ranking-decision.json").read_text())
        if learned.get("advance"):
            cfg = json.loads((BOX/"ranking.json").read_text())["config"]
            policies["ranked"] = ("box_approach",dict(cfg,system=prompt))
        if not policies:
            print("Neither defensive option qualified on reserved replay positions",flush=True)
            return
    else:
        raise ValueError(task)
    out.mkdir(exist_ok=True)
    stages = dict(development=list(range(first,first+20)),confirmation=list(range(first+20,first+60)))
    strict_defense=task in ("clearance","shoulder","forecast","board","goal-kick","shot-warning","pass-risk","compare-passes","receiver-pressure","coached-passes","protect-lead","destination","opponent-profile","choose-marker","neutral-marker")
    dual_controls=task in ("coached-passes","protect-lead")
    save(out/"full-design.json",dict(source=str(PARENT),stages=stages,policies=list(policies),
         promotion="Require a real intervention or a return completed to the original passer. In both the 20- "
                   "and 40-match comparisons, require at least as many clean wins, no more goals conceded, "
                   "and an improvement in either of those metrics or in goals scored. Preserve 90% of the "
                   "baseline goals scored and stay within one win. Then freeze the player for unused seeds."
                   + (" Also require fewer goals conceded or more clean wins." if strict_defense else "")
                   + (" For the layoff, require at least as many goals scored and a higher fraction of pressured "
                      "receptions reaching the designated third player." if task=="third-player" else "")
                   + (" For coaching, compare the same selective outlet menu, which labels the usual action "
                      "and the covering players, with and without the coaching instruction. "
                      "Require no regression in both goal totals, clean wins, or wins against either control."
                      if task=="coached-passes" else "")
                   + (" For the score-aware test, offer the identical selective outlet menu only while leading. "
                      "Require at least as many wins, clean wins and goals, and no more concessions than both "
                      "the usual policy and the unconditional warning on independent seeds."
                      if task=="protect-lead" else "")
                   + (" For the revised pass destination estimates also require at least as many wins and goals."
                      if task=="destination" else "")
                   + (" For scouting, preserve the original menu and compare against the usual and menu-only "
                      "controls. Preserve all wins and goals scored, and match or improve both defensive outcomes."
                      if task=="opponent-profile" else "")
                   + (" For marking, compare Inkling choosing a reachable opponent against original play, "
                      "the same decoder and marking only #9. Preserve both goal totals and wins against all three."
                      if task=="choose-marker" else "")
                   + (" For neutral marking, show the same ordered buttons with and without descriptions "
                      "of the runners. Preserve wins and both goal totals against both controls."
                      if task=="neutral-marker" else "")))
    modes = ["original",*policies]
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs = {m:pool.submit(measure,out,stage,m,seeds,policies) for m in modes}
            result = {m:j.result() for m,j in jobs.items()}
        if task in ("forecast","board","goal-kick","shot-warning","third-player","pass-risk","compare-passes","receiver-pressure","coached-passes","protect-lead","destination","opponent-profile","choose-marker","neutral-marker"):
            active_cue={"goal-kick":goal_kick,"shot-warning":shot_warning,"third-player":receive_outlet,
                        "pass-risk":pass_risk,"compare-passes":compare_passes,"receiver-pressure":pressure_at_target,
                        "coached-passes":pass_risk,"protect-lead":pass_risk,"destination":destination,
                        "opponent-profile":opponent_profile,"choose-marker":marking_menu,"neutral-marker":marking_menu}.get(task,duel_forecast)
            for mode in modes[1:]:
                for seed in seeds:
                    rel=f"match-{seed}.json"
                    original=load_match(out/stage/"original"/rel)["decisions"]
                    game=load_match(out/stage/mode/rel)
                    for i,(a,b) in enumerate(zip(original,game["decisions"],strict=True)):
                        if a["reply"]!=b["reply"]:
                            assert a["state"]==b["state"] and active_cue(game,i) is not None
                            result[mode]["choices"]["intervened"]+=1
                            break
        save(out/(stage+".json"),result)
        print(stage,{m:[r[k] for k in ("wins","clean_wins","goals_for","goals_against","choices")] for m,r in result.items()},flush=True)
        b = result["original"]
        valid = [m for m in modes[1:] if (a:=result[m])["choices"]["intervened"]>0
                 and a["clean_wins"]>=b["clean_wins"] and a["goals_against"]<=b["goals_against"]
                 and a["wins"]>=b["wins"]-1 and a["goals_for"]>=.90*b["goals_for"]
                 and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"] or a["goals_for"]>b["goals_for"])]
        if strict_defense:
            valid=[m for m in valid if result[m]["goals_against"]<b["goals_against"] or result[m]["clean_wins"]>b["clean_wins"]]
        if task in ("destination","opponent-profile","choose-marker","neutral-marker"):
            valid=[m for m in valid if result[m]["goals_for"]>=b["goals_for"] and result[m]["wins"]>=b["wins"]]
        if task=="opponent-profile":
            c=result["menu_only"]
            valid=[m for m in valid if m!="menu_only" and all(result[m][k]>=c[k] for k in ("clean_wins","wins","goals_for"))
                   and result[m]["goals_against"]<=c["goals_against"]]
        if task=="choose-marker":
            valid=[m for m in valid if m=="any" and all(
                result[m]["goals_against"]<=c["goals_against"] and
                all(result[m][k]>=c[k] for k in ("wins","goals_for","clean_wins"))
                for c in (result["menu_only"],result["nine"]))]
        if task=="neutral-marker":
            c=result["neutral"]
            valid=[m for m in valid if m=="matchups" and all(result[m][k]>=c[k] for k in ("wins","clean_wins","goals_for"))
                   and result[m]["goals_against"]<=c["goals_against"]]
        if dual_controls:
            valid=[m for m in valid if m!="uncoached" and all(
                result[m]["goals_for"]>=c["goals_for"] and result[m]["goals_against"]<=c["goals_against"]
                and result[m]["clean_wins"]>=c["clean_wins"] and result[m]["wins"]>=c["wins"]
                for c in (b,result["uncoached"]))]
        if task=="third-player":
            def target_fraction(r):
                return r["choices"]["reached_third_player"]/max(1,r["choices"]["pressured_receptions"])
            valid=[m for m in valid if result[m]["goals_for"]>=b["goals_for"] and target_fraction(result[m])>target_fraction(b)]
        if not valid:
            save(out/"full-decision.json",dict(stopped=stage))
            return
        best = max(valid,key=lambda k:(result[k]["clean_wins"],-result[k]["goals_against"],result[k]["goals_for"]))
        modes = ["original","uncoached",best] if dual_controls else ["original",best]
        if task=="opponent-profile":
            modes=["original","menu_only",best]
        if task=="choose-marker":
            modes=["original","menu_only","nine",best]
        if task=="neutral-marker":
            modes=["original","neutral",best]
    folder = out/"confirmation"/best
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(folder/f"match-{s}.json") for s in seeds[::15]],
                    "--cache",str(CACHE)],cwd=ROOT,check=True)
    fresh, result = qualification(folder,"medium")
    audit(fresh,PARENT,"paired-switch-only")
    save(out/"full-decision.json",dict(selected=best,qualification=str(fresh)))
    if result["passed"] and twenty_clean_wins(result["scores"]):
        qualification(fresh,"hard")


if __name__ == "__main__":
    main(sys.argv[1])
