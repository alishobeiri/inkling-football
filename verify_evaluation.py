"""Verify an Inkling episode against the native game, the hosted action cache, and an optional recording."""
import argparse
from contextlib import ExitStack, closing
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import subprocess

from football_loop import football, state, INKLING
from decision_timing import changed
from lead_management import match_horizon
from match_store import digest, load_match
from sampling_protocol import DELIBERATION, defense_sampler, policy_id
from pressure_controls import PRESSURE_RULES
from defensive_switch import SWITCH_RULES
from phase_controls import KEEPER_RULES, RUN_RULES, keys_for, native_controls, options
from player_context import ACTIONS, KEY_TO_ACTION, messages_at


def verify(path, cache):
    settings = json.loads((path.parent / "settings.json").read_text())
    game = load_match(path)
    seed, view = game["seed"], game["view"]
    assert game["finished"] and settings["view"] == view
    assert settings["system_sha256"] == digest(game["system_prompt"])
    systems={game["system_prompt"]}
    if game.get("features", {}).get("crossing"):
        from crossing_play import CROSS_GUIDE
        systems.add(game["system_prompt"]+"\n"+CROSS_GUIDE)
    if game.get("features", {}).get("passing_incentive"):
        from passing_incentive import instruction
        systems.add(game["system_prompt"] + "\n" + instruction(game["features"]["passing_incentive"]))
    features=game.get("features",{})
    if features.get("wing_outlet"):
        from wing_outlet_context import SYSTEM, runtime
        systems.add(SYSTEM)
        assert settings["wing_outlet_sha256"] == runtime()
    if "box_entry_read" in features:
        from box_entry_read import SYSTEM, runtime
        systems.add(SYSTEM)
        assert settings["box_entry_read_sha256"] == runtime()
        if features.get("choose_box_scheme_by_cover"):
            from box_entry_scheme import runtime as scheme_runtime
            assert settings["box_entry_scheme_sha256"] == scheme_runtime()
        if features.get("compare_distinct_box_directions"):
            from box_movement_policy import runtime as direction_runtime
            assert settings["box_movement_policy_sha256"] == direction_runtime()
    if "cover_pass_behind_presser" in features:
        from mark_the_pass_while_a_teammate_closes import GUIDE
        from pass_lane_defense import runtime
        systems.add(GUIDE)
        assert settings["cover_pass_behind_presser_sha256"] == runtime(features["cover_pass_behind_presser"])
    if "reassess_duel_speed" in features:
        from defensive_duel_speed import SYSTEMS, runtime
        systems.update(SYSTEMS.values())
        assert settings["reassess_duel_speed_sha256"] == runtime(features["reassess_duel_speed"])
    if "goalward_kick" in features:
        from goalward_kick_policy import systems as kick_systems
        systems.update(kick_systems(features["goalward_kick"]))
        modules = ("goalward_kick_context", "goalward_kick_policy")
        if features["goalward_kick"].get("goal_line_only"):
            modules += ("goalward_trajectory",)
        assert settings["goalward_kick_sha256"] == {n: digest(Path(__file__).with_name(n + ".py").read_text()) for n in modules}
    if "second_read_after" in features.get("unranked_defender_options", {}):
        module = Path(__file__).with_name("second_defender_read.py")
        assert settings["second_defender_read_sha256"] == digest(module.read_text())
    for name in ("carrier_under_pressure", "first_defender_at_loss", "central_carry_cover", "long_carry_screen",
                 "central_runner_cross", "unranked_defender_options"):
        if name in features:
            systems.add(features[name]["system"])
    if "hard_game_read" in features:
        systems.add(features["hard_game_read"]["system"])
    if "defend_wide_delivery" in features:
        systems.add(features["defend_wide_delivery"]["system"])
    if "pending_outlet_context" in features:
        systems.add(features["pending_outlet_context"]["system"])
    if "lead_contact" in features:
        from lead_contact_policy import DIRECTION_SYSTEM, BUTTON_SYSTEM
        systems.update((DIRECTION_SYSTEM,BUTTON_SYSTEM))
        if "system" in features["lead_contact"]:
            systems.add(features["lead_contact"]["system"])
        if features["lead_contact"].get("include_scoreless"):
            systems.add(features["lead_contact"]["scoreless_system"])
        if early:=features["lead_contact"].get("early_ground_outlet"):
            systems.add(early["system"])
        if aiming:=features["lead_contact"].get("first_ground_pass_aim"):
            systems.add(aiming["system"])
        if delivery:=features["lead_contact"].get("pass_delivery"):
            systems.add(delivery["system"])
        if support:=features["lead_contact"].get("second_defender"):
            systems.add(support["system"])
        if settled:=features["lead_contact"].get("secure_regain_pass"):
            systems.add(settled["system"])
        if assignment:=features["lead_contact"].get("counterattack_assignment"):
            systems.add(assignment["system"])
            if "switch_system" in assignment:systems.add(assignment["switch_system"])
        if progressive:=features["lead_contact"].get("first_progressive_regain"):
            systems.add(progressive["system"])
        if direction:=features["lead_contact"].get("contested_touch_direction"):
            systems.add(direction["system"])
        if control:=features["lead_contact"].get("first_touch_control"):
            systems.add(control["system"])
        if escape:=features["lead_contact"].get("first_touch_escape_lane"):
            systems.add(escape["system"])
        if regain:=features["lead_contact"].get("regain_match_read"):
            systems.add(regain["system"])
        if recovery:=features["lead_contact"].get("recovery_example"):
            from recovery_examples import SYSTEM as RECOVERY_SYSTEM
            systems.update((RECOVERY_SYSTEM,recovery.get("initial_instruction",RECOVERY_SYSTEM)))
        if pace:=features["lead_contact"].get("reception_pace"):
            systems.add(pace["system"])
        if value:=features["lead_contact"].get("forward_pass_value"):
            from forward_pass_value import SYSTEM as PASS_VALUE
            systems.add(value.get("system",PASS_VALUE))
        if extra:=features["lead_contact"].get("crowded_warning"):
            systems.add(extra["system"])
    if "turnover_cover" in features:
        from turnover_duel import SYSTEM as COVER_SYSTEM
        systems.add(COVER_SYSTEM)
    if "outlet_pass_intent" in features:
        from outlet_pass_intent import SYSTEM, SECOND, REMEMBER
        systems.update((SYSTEM,SECOND,REMEMBER))
    if "contested_sprint" in features:
        systems.add(features["contested_sprint"]["system"])
    if "passing_target_comparison" in features:
        systems.add(features["passing_target_comparison"]["system"])
        if features["passing_target_comparison"].get("cover_loose_ball"):
            systems.add(features["passing_target_comparison"]["cover_loose_ball_system"])
        if features["passing_target_comparison"].get("hard_first_touch"):
            systems.add(features["passing_target_comparison"]["hard_first_touch_system"])
        if features["passing_target_comparison"].get("first_touch_danger"):
            systems.add(features["passing_target_comparison"]["first_touch_danger_system"])
        if features["passing_target_comparison"].get("receipt_outlet"):
            systems.add(features["passing_target_comparison"]["receipt_outlet_system"])
        if features["passing_target_comparison"].get("hard_defense_rl"):
            systems.add(features["passing_target_comparison"]["hard_defense_rl_system"])
        if features["passing_target_comparison"].get("pass_outlet"):
            systems.add(features["passing_target_comparison"]["pass_outlet_system"])
        if features["passing_target_comparison"].get("restart_mark"):
            systems.add(features["passing_target_comparison"]["restart_mark_system"])
        if features["passing_target_comparison"].get("restart_switch"):
            systems.add(features["passing_target_comparison"]["restart_switch_system"])
        if features["passing_target_comparison"].get("counterattack"):
            systems.add(features["passing_target_comparison"]["counterattack_system"])
        if features["passing_target_comparison"].get("selected_keeper"):
            systems.add(features["passing_target_comparison"]["selected_keeper_system"])
        if features["passing_target_comparison"].get("regain_outlet_timing"):
            systems.add(features["passing_target_comparison"]["regain_outlet_timing_system"])
        if features["passing_target_comparison"].get("defender_first"):
            systems.add(features["passing_target_comparison"]["defender_first_system"])
        if features["passing_target_comparison"].get("keeper_cover"):
            systems.add(features["passing_target_comparison"]["keeper_cover_system"])
        for feature in ("defender_first","keeper_cover","restart_mark"):
            cfg=features["passing_target_comparison"]
            if cfg.get(feature):
                system=cfg[feature+"_system"]
                systems.add(system.replace(DELIBERATION,SWITCH_RULES+" "+DELIBERATION))
        if features["passing_target_comparison"].get("moving_receipt"):
            systems.add(features["passing_target_comparison"]["moving_receipt_system"])
        if features["passing_target_comparison"].get("first_outlet"):
            systems.add(features["passing_target_comparison"]["first_outlet_system"])
        if features["passing_target_comparison"].get("space_before_pass"):
            systems.add(features["passing_target_comparison"]["space_before_pass_system"])
        if features["passing_target_comparison"].get("box_handoff"):
            from box_receiver_handoff import CHALLENGE_SYSTEM,FORECAST_SYSTEM,PRESS_SYSTEM,SYSTEM
            systems.update((SYSTEM,PRESS_SYSTEM,FORECAST_SYSTEM,CHALLENGE_SYSTEM))
        if features["passing_target_comparison"].get("arrival_heading"):
            systems.add(features["passing_target_comparison"]["arrival_system"])
    if "wide_first_touch" in features:
        systems.add(features["wide_first_touch"]["system"])
    if "interrupted_pass_aim" in features:
        systems.add(features["interrupted_pass_aim"]["system"])
    if "progressive_onside_outlet" in features:
        systems.add(features["progressive_onside_outlet"]["system"])
    if "predicted_shot_defense" in features:
        from predicted_shot_defense import system_for_options
        systems.add(features["predicted_shot_defense"]["system"])
        systems.add(system_for_options(features["predicted_shot_defense"]["system"],["w"]))
    if "follow_named_runner" in features:
        systems.add(features["follow_named_runner"]["system"])
    if "early_onside_pass" in features:
        systems.add(features["early_onside_pass"]["system"])
    if "goal_line_clearance" in features:
        systems.add(features["goal_line_clearance"]["system"])
    if "handoff_press_read" in features:
        systems.add(features["handoff_press_read"]["system"])
    if "pass_aim_change" in features:
        systems.add(features["pass_aim_change"]["system"])
    if "contact_speed" in features:
        systems.add(features["contact_speed"]["system"])
    if "pass_defender_assignment" in features:
        systems.add(features["pass_defender_assignment"]["system"])
    if "delayed_pass_switch" in features:
        systems.add(features["delayed_pass_switch"]["system"])
    if "selective_pass_switch" in features:
        systems.add(features["selective_pass_switch"]["system"])
    if "leave_onside_runner" in features:
        systems.add(features["leave_onside_runner"]["system"])
    if "kick_release_aim" in features:
        systems.add(features["kick_release_aim"]["system"])
    if "release_lane_safety" in features:
        systems.add(features["release_lane_safety"]["system"])
    if "contested_outlet" in features:
        systems.add(features["contested_outlet"]["system"])
    if "pass_review" in features:
        systems.add(features["pass_review"]["system"])
    replay_layered_choices = any(k in features for k in ("pass_review", "defend_wide_delivery", "hard_game_read",
                                                        "carrier_under_pressure", "first_defender_at_loss", "central_carry_cover", "long_carry_screen",
                                                        "defensive_demonstration_context", "central_runner_cross",
                                                        "unranked_defender_options", "reassess_duel_speed", "cover_pass_behind_presser", "box_entry_read", "wing_outlet"))
    if replay_layered_choices:
        replay_rows = []
        replay_game = dict(game, decisions=replay_rows)
    if "offside_attempt" in features:
        systems.add(features["offside_attempt"]["system"])
    if "restart_receiver_risk" in features:
        systems.add(features["restart_receiver_risk"]["system"])
    if "restart_reception" in features:
        systems.add(features["restart_reception"]["system"])
    if "support_followthrough" in features:
        systems.add(features["support_followthrough"]["system"])
    if "onside_support" in features:
        systems.add(features["onside_support"]["system"])
    if "contested_clearance" in features:
        systems.add(features["contested_clearance"]["system"])
    if "offside_guard" in features:
        systems.add(features["offside_guard"]["system"])
    if "onside_windup" in features:
        systems.add(features["onside_windup"]["system"])
    keeper = features.get("keeper_rush")
    if isinstance(keeper, dict) and keeper.get("screening_rule") == "one_on_one":
        systems.add(keeper["system"])
    if "backward_loft" in features:
        systems.add(features["backward_loft"]["system"])
    if "return_first_touch" in features:
        systems.add(features["return_first_touch"]["system"])
    if "pass_handoff" in features:
        systems.add(features["pass_handoff"]["system"])
    if "escape_touch" in features:
        systems.add(features["escape_touch"]["system"])
    if "delivery_aim" in features:
        systems.update(features["delivery_aim"][key] for key in ("system", "route_system"))
    if "wing_service" in features:
        from wing_service import CROSS_SYSTEM
        systems.update((CROSS_SYSTEM,features["wing_service"]["system"]))
    if "possession_routes" in features:
        systems.add(features["possession_routes"]["system"])
    if "pursuit_cover" in features:
        systems.add(features["pursuit_cover"]["system"])
    if "dribble_pursuit" in features:
        systems.add(features["dribble_pursuit"]["system"])
    if "box_edge_choice" in features:
        systems.add(features["box_edge_choice"]["system"])
    if "turnover_heading" in features:
        systems.add(features["turnover_heading"]["system"])
    if "field_value_defense" in features:
        systems.add(features["field_value_defense"]["system"])
    if "protect_carry" in features:
        systems.add(features["protect_carry"]["system"])
    if "pass_gauge" in features:
        systems.add(features["pass_gauge"]["system"])
    if "outlet_windup" in features:
        systems.add(features["outlet_windup"]["system"])
    if "moving_offside" in features:
        systems.add(features["moving_offside"]["system"])
    if "regain_control" in features:
        systems.add(features["regain_control"]["system"])
    if "wing_cutback" in features:
        systems.add(features["wing_cutback"]["system"])
    if "exposed_recovery" in features:
        systems.add(features["exposed_recovery"]["system"])
    if "recovery_read" in features:
        systems.add(features["recovery_read"]["system"])
    if "recovery_sequence" in features:
        systems.add(features["recovery_sequence"]["system"])
    if "regain_loft" in features:
        systems.add(features["regain_loft"]["system"])
    if "pass_reception_race" in features:
        systems.add(features["pass_reception_race"]["system"])
    if "central_regain" in features:
        systems.add(features["central_regain"]["system"])
    if "possession_followup" in features:
        systems.add(features["possession_followup"]["system"])
    if "regain_distribution" in features:
        systems.add(features["regain_distribution"]["system"])
    if "assigned_duel" in features:
        systems.add(features["assigned_duel"]["system"])
    if "outlet_clock" in features:
        systems.add(features["outlet_clock"]["system"])
    if "circulation" in features:
        systems.add(features["circulation"]["system"])
    if "circulation_timing" in features:
        systems.add(features["circulation_timing"]["system"])
    if "mark_or_press" in features:
        systems.add(features["mark_or_press"]["system"])
    if "defensive_intent" in features:
        systems.add(features["defensive_intent"]["system"])
    if "carrier_turn" in features:
        systems.add(features["carrier_turn"]["system"])
    for name in ("return_run","return_combination","clearance_release","shoulder_challenge","duel_forecast","goal_kick_landing","shooting_lane","receive_outlet","keeper_closing_time","pass_counter_risk","pass_comparison","receiver_pressure","pass_destination"):
        if name in features:
            systems.add(features[name]["system"])
    if "box_approach" in features:
        systems.add(features["box_approach"]["system"])
    if "switch_followup" in features:
        from switch_followup import SYSTEM
        systems.add(SYSTEM)
    if "race_decision" in features:
        systems.update((features["race_decision"]["system"],features["race_decision"]["forecast"]["system"]))
    for name in ("carry_pressure","recovery_momentum","marking_assignments","regain_touch","marking_board","defensive_offside_line","switch_play","transition_handoff","reachable_handoff","threatened_carry","running_ball","centre_restart","anticipate_loss"):
        if name in features:
            systems.add(features[name]["system"])
    if "onside_passing" in features:
        systems.add(features["onside_passing"]["system"])
    if "restart_flight" in features:
        systems.add(features["restart_flight"]["system"])
    if "turnover_steps" in features:
        systems.add(features["turnover_steps"]["system"])
    if "central_break" in features:
        systems.add(features["central_break"]["system"])
    if "keeper_backpass" in features:
        systems.add(features["keeper_backpass"]["system"])
    if "pass_length" in features:
        systems.add(features["pass_length"]["system"])
        if "pending_contact_system" in features["pass_length"]:
            systems.add(features["pass_length"]["pending_contact_system"])
    if "wing_marking" in features:
        systems.add(features["wing_marking"]["system"])
    if "winger_cover" in features:
        systems.add(features["winger_cover"]["system"])
    if "inside_runner" in features:
        systems.add(features["inside_runner"]["system"])
    if "lead_outlet" in features:
        systems.add(features["lead_outlet"]["system"])
    if "rebound_touch" in features:
        systems.add(features["rebound_touch"]["system"])
    if "goalbound_reception" in features:
        systems.add(features["goalbound_reception"]["system"])
    if "danger_outcomes" in features:
        systems.add(features["danger_outcomes"]["system"])
    if "clearance_heading" in features:
        systems.add(features["clearance_heading"]["system"])
    if "danger_press" in features:
        systems.add(features["danger_press"]["system"])
    if "closest_presser" in features:
        systems.add(features["closest_presser"]["system"])
    if "targeted_switch" in features:
        systems.add(features["targeted_switch"]["system"])
    if "midfield_screen" in features:
        systems.add(features["midfield_screen"]["system"])
    if "pass_outcomes" in features:
        systems.add(features["pass_outcomes"]["system"])
    if "concession_risk" in features:
        systems.add(features["concession_risk"]["geometry_system"])
    if "turnover_press" in features:
        systems.add(features["turnover_press"]["system"])
    if "kick_memory" in features:
        systems.add(features["kick_memory"]["system"])
    if "ground_reception" in features:
        systems.add(features["ground_reception"]["system"])
    if "receiver_defense" in features:
        systems.add(features["receiver_defense"]["system"])
    if "forecast_defense" in features:
        systems.add(features["forecast_defense"]["system"])
    if "field_context_phases" in features:
        systems.add(features["field_context_phases"]["geometry_system"])
    if "kick_direction" in features:
        systems.add(features["kick_direction"]["system"])
    if "clearance_followthrough" in features:
        systems.add(features["clearance_followthrough"]["system"])
    if "unordered_by_phase" in features:
        systems.add(features["unordered_by_phase"]["system"])
    if "incoming_cross" in features:
        systems.add(features["incoming_cross"]["system"])
    if "possession_outlet" in features:
        systems.add(features["possession_outlet"]["system"])
    if "defensive_choice" in features:
        systems.add(features["defensive_choice"]["system"])
    if "box_defense" in features:
        systems.add(features["box_defense"]["system"])
    if "timed_press_release" in features:
        systems.add(features["timed_press_release"]["system"])
    if "defensive_preferences" in features:
        systems.add(features["defensive_preferences"]["system"])
    if "lead_management" in features:
        systems.add(features["lead_management"]["attacking_system"])
    if features.get("demonstration_scout",{}).get("scope","all")!="all":
        from demonstration_scout import SCOUT_RULES
        systems.add(game["system_prompt"]+"\n"+SCOUT_RULES)
    pressure,switch,keeper=options(features)
    action_set, indices, _ = native_controls(pressure,switch,keeper)
    key_map = keys_for(pressure,switch,keeper)
    if keeper:
        systems.add(game["system_prompt"]+"\n"+KEEPER_RULES)
    if "attacking_run" in features:
        systems.add(game["system_prompt"]+"\n"+RUN_RULES)
    if pressure:
        systems.add(game["system_prompt"] + "\n" + PRESSURE_RULES)
    if switch:
        system=game["system_prompt"] + ("\n"+PRESSURE_RULES if pressure else "")
        systems.add(system+"\n"+SWITCH_RULES)
    if "deliberation" in game.get("features",{}):
        systems.add(game["system_prompt"] + "\n" + DELIBERATION)
    if "specialist" in game.get("features",{}): systems.add(game["features"]["specialist"]["system"])
    if "sprint_guidance" in game.get("features",{}):
        from sprint_context import SPRINT_GUIDE
        systems.update(prompt+"\n"+SPRINT_GUIDE for prompt in tuple(systems))
    if "opponent_scout" in features or "marking_menu" in features:
        from sampling_protocol import BALANCED_SUFFIX, MENU_SUFFIX
        systems.update(s+MENU_SUFFIX for s in tuple(systems) if not s.endswith((MENU_SUFFIX,BALANCED_SUFFIX)))
        if features.get("marking_menu",{}).get("system"):
            systems.add(features["marking_menu"]["system"])
    policies={system:policy_id(defense_sampler(features,system,settings.get("sampler_checkpoint",INKLING)),system)
              for system in systems}
    render = settings.get("render",False)
    with ExitStack() as resources:
        db=resources.enter_context(closing(sqlite3.connect(f"file:{cache.resolve()}?mode=ro",uri=True)))
        @lru_cache(maxsize=8192)
        def answer(system, observation):
            hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",
                           (policies[system],observation)).fetchone()
            if hit is None:
                raise ValueError(f"Missing hosted reply while verifying seed {seed}")
            return json.loads(hit[0])["key"]
        env = football.create_environment(env_name=settings["scenario"], representation="raw",render=render,
            other_config_options={"game_engine_random_seed":seed,"episode_number":seed%2,"action_set":action_set,
                                  "render_resolution_x":960,"render_resolution_y":540})
        resources.callback(env.close)
        obs=env.reset()[0]
        done=False
        tick=0
        for i,r in enumerate(game["decisions"]):
            if tick!=r["frame"] or state(obs,view,game.get("features"))!=r["state"]:
                raise ValueError(f"The native observation differs at step {tick}")
            if replay_layered_choices:
                if "pass_review" not in features:
                    def decide(g,index,choose):
                        return choose(messages_at(g,index))
                elif "pending_outlet_context" in features:
                    from pending_outlet_read import decide
                elif "lead_contact" in features:
                    from lead_contact_policy import decide
                elif "turnover_cover" in features:
                    from turnover_duel import decide
                elif "outlet_pass_intent" in features:
                    from outlet_pass_intent import decide
                elif "contested_sprint" in features:
                    from sprint_contested_touch import decide
                elif "passing_target_comparison" in features:
                    from passing_target_comparison import decide
                elif "wide_first_touch" in features:
                    from wide_first_touch import decide
                elif "interrupted_pass_aim" in features:
                    from interrupted_pass_aim import decide
                elif "progressive_onside_outlet" in features:
                    from progressive_onside_outlet import decide
                elif "predicted_shot_defense" in features:
                    from predicted_shot_defense import decide
                elif "follow_named_runner" in features:
                    from follow_named_runner import decide
                elif "situational_long_review" in features:
                    from situational_long_review import decide
                elif "protected_early_pass" in features:
                    from protected_early_pass import decide
                elif "lead_long_review" in features:
                    from lead_long_review import decide
                elif "early_onside_pass" in features:
                    from early_onside_pass import decide
                elif "protect_lead_pass" in features:
                    from protect_lead_pass import decide
                elif "release_lane_safety" in features:
                    from release_lane_safety import decide
                elif "kick_release_aim" in features:
                    from kick_release_aim import decide
                else:
                    from pass_review import decide
                live = dict(frame=r["frame"], state=r["state"])
                replay_rows.append(live)
                def cached_choice(prompt):
                    return answer(prompt[0]["content"],prompt[1]["content"])
                sampled = decide(replay_game,i,cached_choice)
                if "defend_wide_delivery" in features:
                    from wide_delivery import reconsider
                    sampled = reconsider(replay_game,i,sampled,cached_choice)
                    assert live.get("cross_forecast") == r.get("cross_forecast")
                    assert live.get("defend_wide_delivery") == r.get("defend_wide_delivery")
                if "hard_game_read" in features:
                    from hard_demonstration_read import reconsider
                    sampled = reconsider(replay_game, i, sampled, cached_choice)
                    assert live.get("hard_game_read") == r.get("hard_game_read")
                if "carrier_under_pressure" in features:
                    from carrier_under_pressure import reconsider
                    sampled = reconsider(replay_game, i, sampled, cached_choice)
                    assert live.get("carrier_under_pressure") == r.get("carrier_under_pressure")
                if "first_defender_at_loss" in features:
                    from first_defender_at_loss import reconsider
                    sampled = reconsider(replay_game, i, sampled, cached_choice)
                    assert live.get("first_defender_at_loss") == r.get("first_defender_at_loss")
                if "central_carry_cover" in features:
                    from central_carry_cover import reconsider
                    sampled = reconsider(replay_game, i, sampled, cached_choice)
                    assert live.get("central_carry_alert") == r.get("central_carry_alert")
                    assert live.get("central_carry_cover") == r.get("central_carry_cover")
                if "long_carry_screen" in features:
                    from long_carry_screen import reconsider
                    sampled = reconsider(replay_game, i, sampled, cached_choice)
                    assert live.get("long_carry_screen") == r.get("long_carry_screen")
                if "defensive_demonstration_context" in features:
                    from defensive_demonstration_context import reconsider
                    sampled = reconsider(replay_game, i, sampled, cached_choice)
                    assert live.get("defensive_demonstration_context") == r.get("defensive_demonstration_context")
                if "central_runner_cross" in features:
                    from central_runner_cross import reconsider
                    sampled = reconsider(replay_game, i, sampled, cached_choice)
                    assert live.get("central_runner_cross") == r.get("central_runner_cross")
                if "unranked_defender_options" in features:
                    if "second_read_after" in features["unranked_defender_options"]:
                        from second_defender_read import reconsider
                    else:
                        from unranked_defender_options import reconsider
                    sampled = reconsider(replay_game, i, sampled, cached_choice)
                    assert live.get("unranked_defender_options") == r.get("unranked_defender_options")
                if "goalward_kick" in features:
                    if features["goalward_kick"].get("goal_line_only"):
                        from goalward_trajectory import reconsider
                    else:
                        from goalward_kick_policy import reconsider
                    sampled = reconsider(replay_game, i, sampled, cached_choice)
                    assert live.get("goalward_kick") == r.get("goalward_kick")
                if "reassess_duel_speed" in features:
                    from defensive_duel_speed import reconsider
                    sampled = reconsider(replay_game, i, sampled, cached_choice)
                    assert live.get("reassess_duel_speed") == r.get("reassess_duel_speed")
                if "cover_pass_behind_presser" in features:
                    from pass_lane_defense import reconsider
                    sampled = reconsider(replay_game,i,sampled,cached_choice)
                    assert live.get("cover_pass_behind_presser") == r.get("cover_pass_behind_presser")
                if "box_entry_read" in features:
                    from box_movement_policy import reconsider
                    sampled = reconsider(replay_game,i,sampled,cached_choice)
                    assert live.get("box_entry_read") == r.get("box_entry_read")
                    assert live.get("box_entry_declined") == r.get("box_entry_declined")
                if features.get("wing_outlet"):
                    from wing_outlet_context import reconsider
                    sampled = reconsider(replay_game, i, sampled, cached_choice)
                    assert live.get("wing_outlet") == r.get("wing_outlet")
                assert live.get("proposed_reply") == r.get("proposed_reply")
                assert live.get("steering_reply") == r.get("steering_reply")
                assert live.get("release_reply") == r.get("release_reply")
                assert live.get("early_reply") == r.get("early_reply")
                assert live.get("runner_track") == r.get("runner_track")
                assert live.get("wide_carry") == r.get("wide_carry")
                assert live.get("target_comparison") == r.get("target_comparison")
                assert live.get("sprint_touch") == r.get("sprint_touch")
                assert live.get("interrupted_pass") == r.get("interrupted_pass")
                assert live.get("outlet_check") == r.get("outlet_check")
                assert live.get("lead_contact") == r.get("lead_contact")
                assert live.get("forward_pass_value") == r.get("forward_pass_value")
                assert live.get("pending_outlet_context") == r.get("pending_outlet_context")
                assert live.get("reception_pace") == r.get("reception_pace")
                assert live.get("first_ground_pass_aim") == r.get("first_ground_pass_aim")
                assert live.get("pass_delivery") == r.get("pass_delivery")
                assert live.get("second_defender") == r.get("second_defender")
                assert live.get("secure_regain_pass") == r.get("secure_regain_pass")
                assert live.get("counterattack_assignment") == r.get("counterattack_assignment")
                assert live.get("first_progressive_regain") == r.get("first_progressive_regain")
                assert live.get("regain_match_read") == r.get("regain_match_read")
                assert live.get("first_touch_escape_lane") == r.get("first_touch_escape_lane")
                assert live.get("contested_touch_direction") == r.get("contested_touch_direction")
                assert live.get("first_touch_control") == r.get("first_touch_control")
                assert live.get("recovery_example") == r.get("recovery_example")
                assert live.get("crowded_warning") == r.get("crowded_warning")
                assert live.get("early_ground_outlet") == r.get("early_ground_outlet")
                assert live.get("carry_screen") == r.get("carry_screen")
                assert live.get("opening_contact_plan") == r.get("opening_contact_plan")
                assert live.get("turnover_cover") == r.get("turnover_cover")
                assert live.get("outlet_intent") == r.get("outlet_intent")
                assert live.get("outlet_style") == r.get("outlet_style")
                assert live.get("shot_check") == r.get("shot_check")
                assert sampled == r["reply"] and key_map[sampled] == r["action"]
                replay_rows[-1] = r
            else:
                messages=messages_at(game,i)
                assert answer(messages[0]["content"],messages[-1]["content"])==r["reply"] and key_map[r["reply"]]==r["action"]
            timing=game.get("features",{}).get("cadence",{})
            for j in range(match_horizon(game,i,r["action"],settings["interval"],timing)):
                assert not done
                new,_,done,_=env.step(indices[r["action"]] if j==0 else 0)
                tick+=1
                obs=new[0]
                if done or changed(r["state"],obs,timing):break
        assert done and tick==game["frames"] and state(obs,view,game.get("features"))==game["final_state"]
        assert list(obs["score"])==game["score"]
    result=dict(seed=seed, score=game["score"], frames=tick, verified_decisions=len(game["decisions"]))
    if render:
        out=subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0","-show_entries",
            "stream=codec_name,width,height,duration,nb_read_frames","-of","json",str(path.with_suffix(".mp4"))])
        stream=json.loads(out)["streams"][0]
        assert stream["codec_name"]=="h264" and int(stream["nb_read_frames"])==tick+10
        result["video"]=stream
    print(json.dumps(result),flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matches", type=Path, nargs="+")
    parser.add_argument("--cache",type=Path, required=True)
    opts=parser.parse_args()
    for path in opts.matches:verify(path,opts.cache)
