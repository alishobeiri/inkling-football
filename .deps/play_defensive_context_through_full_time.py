"""Play a frozen coaching change through full time from each verified incumbent kickoff."""
from contextlib import ExitStack
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import select
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from evaluate_incoming_receiver_switch import OUT as SWITCH
from finish_ground_outlet_matches import setup, state_hash
from first_defender_at_loss import reconsider as after_loss
from hard_eval_metrics import comparison
from hard_evals import CACHE, TRIALS, check, identity, read, signature, verified_game
from incoming_receiver_switch import SHAPE, SYSTEM, incoming, offer
from lead_contact_policy import decide
from match_store import save
from outlet_pass_intent import pair
from sampling_protocol import BALANCED_SUFFIX, MENU_SUFFIX, defense_sampler, policy_id
from test_counterattack_outlet_context import cached_player
from unranked_defender_options import reconsider as defend
from wide_delivery import reconsider as defend_cross


PARENT = TRIALS/"defender-trailing-ball-v1"
TAG = "unranked_defender_options"
APPROACH_POLICIES = ("goal-side-approach","follow-goal-side-approach")
SHOT_POLICIES = ("fresh-regain-shot","fresh-regain-shot-archive","fresh-regain-shot-confirmation","fresh-regain-shot-census")
RECEIPT_POLICIES = ("matched-receipt-advice", "matched-receipt-advice-archive", "matched-receipt-advice-confirmation")
SPEED_POLICIES = ("reassess-duel-speed", "reassess-duel-speed-archive", "reassess-duel-speed-confirmation",
                  "sprint-reference-for-fresh-loose-switch")
SHADOW_POLICIES = ("shadow-box-entry", "shadow-box-entry-archive", "shadow-box-entry-confirmation")
HANDOFF_POLICIES = ("handoff-trailing-marker","handoff-trailing-marker-archive","handoff-trailing-marker-confirmation")
OUTLET_STEERING_POLICIES = ("steer-the-ground-outlet","steer-the-ground-outlet-archive")
PRESS_HANDOFF_POLICIES = ("pressure-after-handover","pressure-after-handover-archive")
TURN_AFTER_RELEASE = ("turn-after-release","turn-after-release-archive")
KEEPER_ADVANCE = ("cover-keeper-advance","cover-keeper-advance-archive")
BYPASSED_PLAYER = ("switch-upfield-player","switch-upfield-player-archive")
SPRINT_PRESSURE = ("sprint-and-post-switch-pressure","sprint-and-post-switch-pressure-archive")
NEXT_TOUCH = ("pressured-receiver-next-touch","pressured-receiver-next-touch-archive")
FIRST_TOUCH_SPEED = ("secure-contested-first-touch","secure-contested-first-touch-archive")
CLOSE_CARRIER = ("close-unopposed-carrier","close-unopposed-carrier-archive")
GROUND_RESTART = ("ground-restart","ground-restart-archive")
RECEIVER_EVIDENCE = ("matched-receiving-outcomes","matched-receiving-outcomes-archive")
LOOSE_SWITCH = ("switch-for-loose-ball","switch-for-loose-ball-archive","loose-switch-on-fresh-games")
EARLY_SCREEN = ("screen-central-run","screen-central-run-archive")
NUMBERED_KICKS = ("numbered-free-kicks","numbered-free-kicks-archive")
RESPONDING_KICKS = ("responding-free-kicks","responding-free-kicks-archive")
DRIVEN_KICKS = ("driven-free-kicks","driven-free-kicks-archive")
LEVEL_RESTART = ("restart-while-scoreless","restart-while-scoreless-archive")
INCUMBENT_RESTART = ("incumbent-scoreless-delivery","incumbent-scoreless-delivery-archive","incumbent-scoreless-delivery-confirmation")
RUNUP_AIM = ("choose-restart-receiver","choose-restart-receiver-archive")
REACHABLE_PRESS = ("press-in-reach","press-in-reach-archive")
REVIEW_PRESS = ("review-the-press-target","review-the-press-target-archive")
LANE_COVER = ("cover-pass-behind-presser","cover-pass-behind-presser-archive","cover-pass-behind-presser-confirmation")
CONFIRMATIONS = {"fresh-regain-shot-confirmation": ("fresh-regain-shot", "first-touch-shot-v1", "fresh_regain_shot"),
                 "cover-pass-behind-presser-confirmation": ("cover-pass-behind-presser","cover-pass-behind-presser-v1","cover_pass_behind_presser"),
                 "incumbent-scoreless-delivery-confirmation": ("incumbent-scoreless-delivery", "incumbent-scoreless-delivery-v1", "scoreless_delivery"),
                 "matched-receipt-advice-confirmation": ("matched-receipt-advice", "matched-receipt-advice-v1", "matched_receipt_advice"),
                 "reassess-duel-speed-confirmation": ("reassess-duel-speed", "reassess-duel-speed-v1", "reassess_duel_speed"),
                 "shadow-box-entry-confirmation": ("shadow-box-entry", "shadow-box-entry-v1", "shadow_box_entry"),
                 "handoff-trailing-marker-confirmation": ("handoff-trailing-marker", "handoff-trailing-marker-v1", "handoff_trailing_marker")}


def study(policy):
    return PARENT/("full-matches-"+policy)


def settings(policy):
    if policy in LANE_COVER:
        import mark_the_pass_while_a_teammate_closes as cover
        return dict(coach=signature(Path(cover.__file__)),active_ticks=cover.WINDOW,cooldown_ticks=cover.COOLDOWN)
    if policy in INCUMBENT_RESTART:
        from test_scoreless_restarts_on_the_incumbent import profile
        return profile()
    if policy in LEVEL_RESTART:
        import compare_restart_deliveries_while_level as level
        return dict(base=settings("driven-free-kicks"),score=[0,0],coach=signature(Path(level.__file__)))
    if policy in REVIEW_PRESS:
        import review_what_the_press_is_still_defending as release
        return dict(base=settings("press-in-reach"),coach=signature(Path(release.__file__)))
    if policy in REACHABLE_PRESS:
        import press_only_with_a_reachable_defender as reach
        return dict(base=settings("close-unopposed-carrier"),coach=signature(Path(reach.__file__)),
                    distance_rule=signature(Path(reach.reachable.__code__.co_filename)))
    if policy in RUNUP_AIM:
        import choose_the_receiver_during_the_runup as runup
        return dict(base=settings("numbered-free-kicks"),coach=signature(Path(runup.__file__)))
    if policy in DRIVEN_KICKS:
        import choose_a_driven_free_kick as drive
        return dict(base=settings("ground-restart"),coach=signature(Path(drive.__file__)),
                    estimates=signature(drive.CONFIG),estimator=signature(Path(drive.estimates.__code__.co_filename)))
    if policy in NUMBERED_KICKS+RESPONDING_KICKS:
        import balance_the_free_kick_labels as labels
        return dict(base=settings("ground-restart"),coach=signature(Path(labels.__file__)))
    if policy in EARLY_SCREEN:
        import screen_the_unopposed_carrier as screen
        return dict(base=settings("reassess-duel-speed"),offer=signature(Path(screen.__file__)),
                    warning=signature(Path(screen.warning.__code__.co_filename)))
    if policy in LOOSE_SWITCH:
        import switch_for_a_loose_transition_ball as loose
        return dict(base=settings("switch-upfield-player"),condition=signature(Path(loose.__file__)))
    if policy in RECEIVER_EVIDENCE:
        import compare_similar_receiving_choices as receiver
        return dict(base=settings("pressured-receiver-next-touch"),offer=signature(Path(receiver.__file__)),
                    examples=signature(receiver.OUT/"public-reference.json"))
    if policy in GROUND_RESTART:
        import choose_the_ground_restart as restart
        return dict(speed=settings("reassess-duel-speed"),offer=signature(Path(restart.__file__)),
                    taker=signature(Path(restart.taker.__code__.co_filename)))
    if policy in CLOSE_CARRIER:
        import close_an_unopposed_central_run as close
        return dict(speed=settings("reassess-duel-speed"),coach=signature(Path(close.__file__)))
    if policy in FIRST_TOUCH_SPEED:
        import secure_a_contested_first_touch as touch
        return dict(speed=settings("reassess-duel-speed"),offer=signature(Path(touch.__file__)))
    if policy in NEXT_TOUCH:
        import compare_the_next_touch_under_pressure as receiver
        return dict(speed=settings("reassess-duel-speed"),offer=signature(Path(receiver.__file__)),
                    lanes=signature(Path(receiver.carrying_lanes.__code__.co_filename)),
                    outlets=signature(Path(receiver.routes.__code__.co_filename)))
    if policy in SPRINT_PRESSURE:
        import compare_post_switch_pressure_on_the_sprint_player as joined
        return dict(speed=settings("reassess-duel-speed"),handover=settings("pressure-after-handover"),
                    combined=signature(Path(joined.__file__)))
    if policy in BYPASSED_PLAYER:
        import switch_when_the_ball_bypasses_the_forward as handoff
        return dict(speed=settings("reassess-duel-speed"),offer=signature(Path(handoff.__file__)))
    if policy in KEEPER_ADVANCE:
        import cover_the_open_side_of_the_keeper as cover
        return dict(speed=settings("reassess-duel-speed"),cover=signature(Path(cover.__file__)))
    if policy in TURN_AFTER_RELEASE:
        import complete_the_turn_after_easing_off as turn
        return dict(speed=settings("reassess-duel-speed"),coach=signature(Path(turn.__file__)))
    if policy in PRESS_HANDOFF_POLICIES:
        import press_after_the_verified_handover as pressure
        return dict(handoff=settings("handoff-trailing-marker"),review=signature(Path(pressure.__file__)),
                    first=signature(Path(pressure.menu.__code__.co_filename)))
    if policy in OUTLET_STEERING_POLICIES:
        import show_a_lower_risk_pass_during_windup as steering
        from fit_short_pass_interception_risk import OUT
        return dict(model=read(OUT/"model.json"),coach=signature(Path(steering.__file__)),
                    fit=signature(Path(steering.features.__code__.co_filename)))
    if policy in HANDOFF_POLICIES:
        import hand_off_the_runner_from_the_wrong_side as handoff
        return dict(coach=signature(Path(handoff.__file__)),trigger=signature(Path(handoff.opening.__code__.co_filename)))
    if policy in ("keep-ground-outlet","keep-ground-outlet-archive"):
        import protect_the_direction_of_our_keeper_pass as outlet, pass_release_routes, pass_release_direction
        return dict(coach=signature(Path(outlet.__file__)),routes=signature(Path(pass_release_routes.__file__)),
                    windup=signature(Path(pass_release_direction.__file__)),selection=signature(Path(outlet.outfield_options.__code__.co_filename)))
    if policy in ("cover-and-reassess","cover-and-reassess-archive"):
        import cover_before_the_close_sprint_duel as combined
        return dict(speed=settings("reassess-duel-speed"),cover=settings("shadow-box-entry"),
                    combined=signature(Path(combined.__file__)))
    if policy in SHADOW_POLICIES:
        import defend_the_ball_carrier_at_the_box as cue, shadow_the_run_into_our_box as shadow
        return dict(cue=signature(Path(cue.__file__)),context=signature(Path(shadow.__file__)))
    if policy in RECEIPT_POLICIES:
        from coach_receipt_from_similar_matches import settings as receipt_settings
        return receipt_settings()
    if policy in SPEED_POLICIES:
        import brake_before_the_shot, reassess_speed_after_braking
        return dict(coach=signature(Path(brake_before_the_shot.__file__)),
                    follow=signature(Path(reassess_speed_after_braking.__file__)),delay=reassess_speed_after_braking.DELAY)
    if policy in ("brake-at-duel","brake-at-duel-archive"):
        import brake_before_the_shot
        return dict(coach=signature(Path(brake_before_the_shot.__file__)),interval=brake_before_the_shot.COOLDOWN)
    if policy in SHOT_POLICIES:
        import fresh_regain_shot
        return dict(context_sha256=signature(Path(fresh_regain_shot.__file__)))
    if policy in APPROACH_POLICIES:
        from test_goal_side_approach import WARNING
        check(read(WARNING/"decision.json")["advance"],"Unvalidated regain forecast")
        cfg={"model":read(WARNING/"model.json")}
        if policy=="follow-goal-side-approach":
            from follow_the_challenge import SYSTEM as follow_system
            cfg["follow_system"]=follow_system
        return cfg
    if policy=="protect-lead":
        return {TAG:read(PARENT/"players/challenger/features.json")[TAG]}
    if policy=="ground-outlet":
        check(read(PARENT/"goalward-ground-outlet/decision.json")["advance"],"Ground outlet missed replay gate")
        return {"cooldown":80}
    decisions={"incoming-receiver":SWITCH,"calibrated-receiver":SWITCH/"calibrated-switch",
               "handoff-receiver":SWITCH/"show-switch-assignment"}
    decision = decisions[policy]/"decision.json"
    r = read(decision)
    check(r["advance"],"Replay qualification required")
    cfg = {"prompt":r["prompt"]}
    if policy in ("calibrated-receiver","handoff-receiver"):
        cfg["model"] = read(SWITCH/"interception-risk/model.json")
    if policy=="handoff-receiver":
        cfg["assignment"] = read(SWITCH/"native-handoff-forecast/model.json")
    return cfg


def coach(game,i,k,choose,selector,cfg):
    rows = game["decisions"]
    row = rows[i]
    s = row["state"]
    if selector in LANE_COVER:
        from mark_the_pass_while_a_teammate_closes import reconsider
        return reconsider(game,i,k,choose)
    if selector in INCUMBENT_RESTART:
        from test_scoreless_restarts_on_the_incumbent import reconsider
        return reconsider(game,i,k,choose)
    if selector in LEVEL_RESTART:
        from compare_restart_deliveries_while_level import reconsider
        return reconsider(game,i,k,choose)
    if selector in REVIEW_PRESS:
        from review_what_the_press_is_still_defending import reconsider
        return reconsider(game,i,k,choose)
    if selector in REACHABLE_PRESS:
        from press_only_with_a_reachable_defender import reconsider
        return reconsider(game,i,k,choose)
    if selector in RUNUP_AIM:
        from choose_the_receiver_during_the_runup import reconsider
        return reconsider(game,i,k,choose)
    if selector in DRIVEN_KICKS:
        from choose_a_driven_free_kick import reconsider
        return reconsider(game,i,k,choose)
    if selector in NUMBERED_KICKS+RESPONDING_KICKS:
        from balance_the_free_kick_labels import reconsider
        return reconsider(game,i,k,choose)
    if selector in EARLY_SCREEN:
        from screen_the_unopposed_carrier import reconsider
        return reconsider(game,i,k,choose)
    if selector in LOOSE_SWITCH:
        from switch_for_a_loose_transition_ball import reconsider
        return reconsider(game,i,k,choose)
    if selector in RECEIVER_EVIDENCE:
        from compare_similar_receiving_choices import reconsider
        return reconsider(game,i,k,choose)
    if selector in GROUND_RESTART:
        from choose_the_ground_restart import reconsider
        return reconsider(game,i,k,choose)
    if selector in CLOSE_CARRIER:
        from close_an_unopposed_central_run import reconsider
        return reconsider(game,i,k,choose)
    if selector in FIRST_TOUCH_SPEED:
        from secure_a_contested_first_touch import reconsider
        return reconsider(game,i,k,choose)
    if selector in NEXT_TOUCH:
        from compare_the_next_touch_under_pressure import reconsider
        return reconsider(game,i,k,choose)
    if selector in SPRINT_PRESSURE:
        from compare_post_switch_pressure_on_the_sprint_player import reconsider
        return reconsider(game,i,k,choose)
    if selector in BYPASSED_PLAYER:
        from switch_when_the_ball_bypasses_the_forward import reconsider
        return reconsider(game,i,k,choose)
    if selector in KEEPER_ADVANCE:
        from cover_the_open_side_of_the_keeper import reconsider
        return reconsider(game,i,k,choose)
    if selector in TURN_AFTER_RELEASE:
        from complete_the_turn_after_easing_off import reconsider
        return reconsider(game,i,k,choose)
    if selector in PRESS_HANDOFF_POLICIES:
        from press_after_the_verified_handover import reconsider
        return reconsider(game,i,k,choose)
    if selector in OUTLET_STEERING_POLICIES:
        from show_a_lower_risk_pass_during_windup import reconsider
        return reconsider(game,i,k,choose,cfg["model"])
    if selector in HANDOFF_POLICIES:
        from hand_off_the_runner_from_the_wrong_side import reconsider
        return reconsider(game,i,k,choose)
    if selector in ("keep-ground-outlet","keep-ground-outlet-archive"):
        from protect_the_direction_of_our_keeper_pass import reconsider
        return reconsider(game,i,k,choose)
    if selector in ("cover-and-reassess","cover-and-reassess-archive"):
        from cover_before_the_close_sprint_duel import reconsider
        return reconsider(game,i,k,choose)
    if selector in SHADOW_POLICIES:
        from shadow_the_run_into_our_box import reconsider
        return reconsider(game,i,k,choose)
    if selector in RECEIPT_POLICIES:
        from coach_receipt_from_similar_matches import reconsider
        return reconsider(game,i,k,choose,cfg)
    if selector in SPEED_POLICIES:
        from reassess_speed_after_braking import reconsider
        return reconsider(game,i,k,choose)
    if selector in ("brake-at-duel","brake-at-duel-archive"):
        from brake_before_the_shot import reconsider
        return reconsider(game,i,k,choose)
    if selector in SHOT_POLICIES:
        from fresh_regain_shot import reconsider
        return reconsider(rows,i,k,choose)
    if selector in APPROACH_POLICIES:
        from test_goal_side_approach import offer as approach, SYSTEM as approach_system
        if selector=="follow-goal-side-approach" and game.get("challenge_run"):
            from follow_the_challenge import reconsider
            return reconsider(game,i,k,choose)
        if s["score"]!=[0,0] or game.get("offered_goal_side"):
            return k
        options=approach(s,k,cfg["model"])
        if options is None:
            return k
        text,tag=options
        game["offered_goal_side"]=True
        result=choose(pair(approach_system,text))
        check(result in tag["options"],"Unexpected first-touch direction")
        if selector=="follow-goal-side-approach" and result!=k:
            game["challenge_run"]=dict(tick=i,heading=result,shirt=s["active"],rival=s["possession"][1])
        return result
    if selector=="protect-lead":
        return defend(game,i,k,choose) if s["score"][0]>s["score"][1] else k
    if selector=="ground-outlet":
        from goalward_ground_outlet import SYSTEM as OUTLET_SYSTEM, menu
        offered=menu(s,k)
        if not offered or any(q.get("ground_outlet_choice") for q in rows[max(0,i-cfg["cooldown"]+1):i]):
            return k
        text, tag=offered
        result=choose(pair(OUTLET_SYSTEM,text))
        check(result in tag["options"],"Unexpected ground outlet button")
        row["ground_outlet_choice"]=dict(original=k,key=result)
        return result
    if not i:
        return k
    pred = incoming(rows[i-1]["state"],s,game["features"]["defend_wide_delivery"])
    texts = offer(s,k,pred)
    if texts is None:
        return k
    if "assignment" in cfg:
        from test_calibrated_receiver_warning import handoff_context
        text,chance=handoff_context(rows,i,game["features"]["defend_wide_delivery"],cfg["model"],cfg["assignment"])
        if cfg["prompt"]=="confident_only" and chance < .65:
            return k
    elif "model" in cfg:
        from test_calibrated_receiver_warning import context
        text, chance = context(rows,i,game["features"]["defend_wide_delivery"],cfg["model"])
        if cfg["prompt"]=="confident_only" and chance < cfg["model"]["cut"]:
            return k
    else:
        text = texts[0]
    instructions = SYSTEM if cfg["prompt"]=="anticipate" else SHAPE
    system = instructions.removesuffix(MENU_SUFFIX) + BALANCED_SUFFIX
    result = choose(pair(system,text))
    check(result in (k,"w"),"Unexpected release button")
    row["receiver_switch"] = dict(original=k)
    return result


def engine(path,policy,*,output=None):
    from football_loop import state
    out = study(policy) if output is None else output
    cfg = read(out/"design.json")["coaching"]
    g = verified_game(path.parent,int(path.stem[6:]))
    fs = dict(g["features"])
    allowed = {"first_defender_at_loss","defend_wide_delivery","lead_contact"}
    lead_reference=policy in APPROACH_POLICIES or policy in ("fresh-regain-shot","fresh-regain-shot-confirmation")
    check((TAG in fs)==lead_reference and (not lead_reference or fs[TAG].get("only_while_leading")),
          "Incorrect lead policy for this comparison")
    check(allowed <= fs.keys() and not fs.keys() & {"pending_outlet_context","hard_game_read","carrier_under_pressure",
        "central_carry_cover","long_carry_screen","defensive_demonstration_context","central_runner_cross","goalward_kick"},
        "Unexpected incumbent policy layers")
    if policy=="protect-lead":
        fs[TAG]=cfg[TAG]
    native_fs = dict(fs, pressure=True) if policy in RECEIPT_POLICIES+PRESS_HANDOFF_POLICIES+SPRINT_PRESSURE+CLOSE_CARRIER+REACHABLE_PRESS+REVIEW_PRESS else fs
    cp = (path.parent/"sampler-checkpoint.txt").read_text().strip()
    rows = g["decisions"]
    history = []
    live = dict(g, features=fs, decisions=history)
    result = dict(seed=g["seed"], current=g["score"], decisions=len(rows), source_sha256=signature(path))
    changes = []
    streaming = False
    with sqlite3.connect(f"file:{CACHE}?mode=ro",uri=True) as db:
        @lru_cache(maxsize=8192)
        def ask(system,text):
            pid = policy_id(defense_sampler(fs,system,cp),system)
            cached = db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(pid,text)).fetchone()
            if cached:
                return json.loads(cached[0])["key"]
            print(json.dumps([system,text]),flush=True)
            if streaming and not select.select([sys.stdin],[],[],.01)[0]:
                slots.close()
                reply = json.loads(input())
                slots.enter_context(simulator_slot(interactive=True))
                return reply
            return json.loads(input())
        def choose(prompt):
            return ask(prompt[0]["content"],prompt[1]["content"])
        for t,original in enumerate(rows):
            row = dict(original)
            history.append(row)
            key = coach(live,t,row["reply"],choose,policy,cfg)
            if key != row["reply"]:
                changes.append(dict(tick=t,original=row["reply"],key=key))
                break
        if not changes:
            result.update(challenger=g["score"],first_changed_frame=None,changes=[])
        else:
            start=changes[0]["tick"]
            with ExitStack() as slots:
                slots.enter_context(simulator_slot())
                env, keys, ids=setup(dict(live,features=native_fs),path)
                states, buttons = [], []
                try:
                    raw=env.reset()[0]
                    for original in rows[:start]:
                        check(state(raw,12,native_fs)==original["state"],"Prefix differs before decision")
                        raw=env.step(ids[original["action"]])[0][0]
                    check(state(raw,12,native_fs)==rows[start]["state"],"Different opening")
                    snap=env.get_state()
                    slots.close()
                    slots.enter_context(simulator_slot(interactive=True))
                    streaming = True
                    for t in range(start,len(rows)):
                        if t>start and (t-start)%150==0:
                            slots.close()
                            slots.enter_context(simulator_slot(interactive=True))
                        if t==start:
                            row=history[-1]
                            key=changes[0]["key"]
                        else:
                            row=dict(frame=t,state=state(raw,12,native_fs))
                            history.append(row)
                            usual=decide(live,t,choose)
                            usual=after_loss(live,t,defend_cross(live,t,usual,choose),choose)
                            if lead_reference:
                                usual=defend(live,t,usual,choose)
                            row["reply"]=usual
                            key=coach(live,t,usual,choose,policy,cfg)
                            if key!=usual:
                                changes.append(dict(tick=t,original=usual,key=key))
                        row.update(reply=key,action=keys[key])
                        raw=env.step(ids[keys[key]])[0][0]
                        states.append(state(raw,12,native_fs))
                        buttons.append(key)
                    streaming = False
                    slots.close()
                    slots.enter_context(simulator_slot())
                    env.set_state(snap)
                    for key,expected in zip(buttons,states,strict=True):
                        check(state(env.step(ids[keys[key]])[0][0],12,native_fs)==expected,"Native suffix differs")
                finally:
                    env.close()
            result.update(challenger=states[-1]["score"],first_changed_frame=start,changes=changes,
                          buttons="".join(buttons),end=state_hash(states[-1]))
            if policy in RECEIPT_POLICIES:
                for entry in live.get("receipt_log",[]):
                    t = entry["tick"]
                    if t >= start:
                        after = states[t-start]
                        check(buttons[t-start] == entry["choice"], "Receipt decision differs from native tape")
                        entry.update(controlled_after=after["active"], pressure_after="pressure" in after["sticky"],
                                     teammate_pressure_after="team_pressure" in after["sticky"])
    if policy in RECEIPT_POLICIES:
        result["receipt_choices"] = live.get("receipt_log",[])
    if policy in TURN_AFTER_RELEASE:
        result["turn_after_release"]=live.get("turn_after_release",[])
    if policy in KEEPER_ADVANCE:
        result["keeper_cover_choices"]=live.get("keeper_cover_choices",[])
    if policy in BYPASSED_PLAYER+LOOSE_SWITCH:
        from evaluate_the_upfield_switch import outcome
        result["bypassed_choices"]=live.get("bypassed_choices",[])
        for e in result["bypassed_choices"]:
            if e["key"]!="w":
                continue
            t=e["tick"]
            if policy in LOOSE_SWITCH:
                check(history[t]["state"]["possession"][0]==-1,"Switched after the ball was already controlled")
            j=t-result["first_changed_frame"]
            check(j>=0 and buttons[j]=="w","Upfield switch missing from native tape")
            e["after"]=outcome(history[t]["state"],states[j:j+80])
    if policy in ("cover-and-reassess","cover-and-reassess-archive"):
        result["added_box_cover"] = live.get("added_box_cover",[])
    if policy in ("keep-ground-outlet","keep-ground-outlet-archive"):
        result["keeper_outlet_reads"] = live.get("keeper_outlet_reads",[])
    if policy in SPRINT_PRESSURE:
        result["added_to_sprint"]=live.get("added_to_sprint",[])
    if policy in NEXT_TOUCH:
        result["next_touch_choices"]=live.get("next_touch_choices",[])
    if policy in FIRST_TOUCH_SPEED:
        result["new_control_choices"]=live.get("new_control_choices",[])
    if policy in GROUND_RESTART:
        result["free_kick_choices"]=live.get("free_kick_choices",[])
    if policy in RECEIVER_EVIDENCE:
        result["matched_receiving_choices"]=live.get("matched_receiving_choices",[])
    if policy in EARLY_SCREEN:
        result["early_screen_choices"]=live.get("early_screen_choices",[])
    if policy in NUMBERED_KICKS+RESPONDING_KICKS+RUNUP_AIM:
        result["numbered_kick_choices"]=live.get("numbered_kick_choices",[])
    if policy in RUNUP_AIM:
        result["restart_aim_choices"]=live.get("restart_aim_choices",[])
        result["restart_choices"]=sorted(result["numbered_kick_choices"]+result["restart_aim_choices"],key=lambda e:e["tick"])
    if policy in DRIVEN_KICKS+LEVEL_RESTART+INCUMBENT_RESTART:
        result["driven_restart_choices"]=live.get("driven_restart_choices",[])
    if policy in REVIEW_PRESS:
        result["press_release_reviews"]=live.get("press_release_reviews",[])
    if policy in LANE_COVER:
        result["lane_cover_choices"]=live.get("lane_cover_choices",[])
    if policy in CLOSE_CARRIER+REACHABLE_PRESS+REVIEW_PRESS:
        from close_an_unopposed_central_run import HOLD
        result["unopposed_run_choices"]=live.get("unopposed_run_choices",[])
        for e in result["unopposed_run_choices"]:
            if e["key"]==e["original"]:
                continue
            j=e["tick"]-result["first_changed_frame"]
            check(j>=0 and buttons[j]==e["key"],"Different action on the unopposed run")
            if e["stage"]=="first":
                check(HOLD[e["key"]][0] in states[j]["sticky"],"First defender failed to press")
            else:
                check(HOLD[e["key"].lower()][0] not in states[j]["sticky"],"Press failed to release")
    if policy in PRESS_HANDOFF_POLICIES+SPRINT_PRESSURE:
        result["post_switch_actions"]=live.get("post_switch_actions",[])
        if result["first_changed_frame"] is not None:
            for e in result["post_switch_actions"]:
                j=e["tick"]-result["first_changed_frame"]
                if j>=0:
                    check(buttons[j]==e["choice"],"Different actual handover action")
                    e["pressure_after"]="pressure" in states[j]["sticky"]
                    if e["stage"]=="first":
                        check(e["previous"]!=e["active"] and j>0 and buttons[j-1]=="w","Missing first-tick native switch")
                        if e["choice"]=="c":
                            check(e["pressure_after"],"New defender failed to engage pressure")
    if policy in HANDOFF_POLICIES+PRESS_HANDOFF_POLICIES+SPRINT_PRESSURE:
        result["trailing_handoffs"] = live.get("trailing_handoffs",[])
    dest=out/policy/path.name.replace("match-","seed-")
    if policy in LOOSE_SWITCH+RESPONDING_KICKS+DRIVEN_KICKS+LEVEL_RESTART+RUNUP_AIM+REACHABLE_PRESS+REVIEW_PRESS:
        from reuse_identical_full_football_matches import install_absent
        if not install_absent(dest,result):
            # A proof of identical controls may have finished while this native game was running.
            # Keep the original packet hash for downstream audits, after checking the actual replay.
            saved=read(dest)["records"][0]
            core=("seed","source_sha256","decisions","current","challenger","first_changed_frame","changes","buttons","end")
            logs=("bypassed_choices","numbered_kick_choices","driven_restart_choices","restart_aim_choices",
                  "restart_choices","unopposed_run_choices","press_release_reviews")
            check(all(saved.get(k)==result.get(k) for k in core) and
                  all(saved.get(k,[])==result.get(k,[]) for k in logs),"Concurrent full-match results differ")
    else:
        save(dest,dict(records=[result]))


def main(policy):
    out=study(policy)
    out.mkdir(exist_ok=True)
    cfg=settings(policy)
    lead_reference=policy in APPROACH_POLICIES or policy in ("fresh-regain-shot","fresh-regain-shot-confirmation")
    reference, arm = (TRIALS/"protect-clean-lead-v1","challenger") if lead_reference else (PARENT,"current")
    if policy.endswith("-archive"):
        files=[Path(f) for f in read(PARENT/"learned-goalward-exits/design.json")["fixtures"]["held"]]
        batches=[files]
        seeds=[[int(p.stem[6:]) for p in files]]
        check(len(set(seeds[0]))==len(files)==60 and all(identity(d)==identity(reference/"players"/arm)
              for d in {p.parent for p in files}),"Different archived player or repeated fixture")
    elif policy in CONFIRMATIONS:
        from hard_evals import put_profile, reserve
        from shutil import copyfile
        parent_policy, trial_name, feature = CONFIRMATIONS[policy]
        check(read(study(parent_policy)/"scorecard.json")["passed"],"Public full-match test failed")
        trial=TRIALS/trial_name
        source=reference/"players"/arm
        put_profile(source,trial/"players/current")
        contender=trial/"players/challenger"
        contender.mkdir(parents=True,exist_ok=True)
        frozen_json(contender/"features.json",{**read(source/"features.json"),feature:cfg})
        for name in ("sampler-checkpoint.txt","tactics.txt"):
            if not (contender/name).exists():
                copyfile(source/name,contender/name)
            check(signature(contender/name)==signature(source/name),"Unexpected player profile change")
        seeds=reserve(trial)["confirmation"]
        batches=[[trial/f"confirmation-{i}/current"/f"match-{s}.json" for s in block] for i,block in enumerate(seeds,1)]
    else:
        seeds=read(reference/"design.json")["screen"]
        batches=[[reference/f"screen-{i}"/arm/f"match-{s}.json" for s in block] for i,block in enumerate(seeds,1)]
    full_set="60 separate archived Hard fixtures" if policy.endswith("-archive") else "40 public Hard fixtures"
    if policy in CONFIRMATIONS:
        full_set={"fresh-regain-shot-confirmation":"40 new Hard confirmation fixtures reserved exclusively for this frozen first-touch change",
                  "cover-pass-behind-presser-confirmation":"40 new Hard confirmation fixtures reserved exclusively for the covering defender",
                  "incumbent-scoreless-delivery-confirmation":"40 new Hard confirmation fixtures reserved exclusively for the scoreless delivery prompt on the incumbent",
                  "matched-receipt-advice-confirmation":"40 new Hard confirmation fixtures reserved exclusively for the frozen matched-receipt player",
                  "reassess-duel-speed-confirmation":"40 new Hard confirmation fixtures reserved exclusively for the frozen sprint reassessment",
                  "shadow-box-entry-confirmation":"40 new Hard confirmation fixtures reserved exclusively for the frozen box-entry coverage prompt",
                  "handoff-trailing-marker-confirmation":"40 new Hard confirmation fixtures reserved exclusively for the frozen defender handover prompt"}[policy]
    frozen_json(out/"design.json",dict(fixtures=seeds,source=identity(reference/"players"/arm),coaching=cfg,
        method="Apply the frozen hosted coaching policy at every eligible decision. Reuse the verified original "
        "trajectory through the first changed input. Replay the entire prefix, play the suffix using live "
        "Inkling choices, then reproduce every suffix observation with the same native controls. Score all "
        +full_set+" using the established wins, clean wins, concessions and goal difference gate."))
    records=[]
    for paths in batches:
        if policy in CONFIRMATIONS:
            from hard_evals import play_block
            play_block(source,paths[0].parent,[int(p.stem[6:]) for p in paths],CACHE)
        cache=cached_player(paths[0].parent)
        try:
            records.extend(collect(paths,policy,cache,out,__file__))
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
    check(len(records)==sum(map(len,seeds)) and all(r["decisions"]==3001 for r in records),"Incomplete matches")
    card=comparison(records)
    save(out/"scorecard.json",card)
    print(policy,card["totals"],card["passed"],flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main(sys.argv[1])
