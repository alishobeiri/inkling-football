import unittest
from unittest.mock import patch

from balance_the_free_kick_labels import SYSTEM as NUMBERED_GUIDE,decisions as numbered_kicks
from choose_the_ground_restart import GUIDE as RESTART_GUIDE,opening as restart_opening
from choose_a_driven_free_kick import PLANS,SYSTEM as DRIVEN_GUIDE,pick_plan
from close_an_unopposed_central_run import GUIDE as RUN_GUIDE,opening as run_opening,reconsider as review_run
from complete_the_turn_after_easing_off import menu, reconsider
from compare_the_next_touch_under_pressure import GUIDE as RECEIVER_GUIDE,options as receiver_options
from compare_similar_receiving_choices import SYSTEM as MATCHED_GUIDE,evidence
from compare_the_first_change_of_pass_recipient import after_pass
from cover_the_open_side_of_the_keeper import advance, closest_point, opening
from distinguish_a_contested_touch_from_a_turnover import reattribute
from grade_movement_after_receiving_a_pass import receiver_read
from grade_free_kick_receivers import delivery
from grade_warnings_before_the_scoring_shot import assess as warning_coverage
from grade_the_contested_first_touch import outcomes as first_touch_outcomes
from hard_decision_opportunities import assess
from locate_first_goals_against_the_sprint_player import inspect_match,summarize
from measure_recovery_after_a_live_switch import recovery_summary
from measure_passing_moves_ending_in_a_goal import moves
from measure_which_turnovers_cost_the_sprint_player import inspect_match as turnover_match
from phase_controls import prompt_keys
from replay_the_pressured_receivers_options import outcomes as receiving_outcomes
from sampling_protocol import displayed_keys
from screen_the_unopposed_carrier import GUIDE as COVER_GUIDE,offer as run_cover
from secure_a_contested_first_touch import GUIDE as TOUCH_GUIDE,opening as touch_opening
from shot_preparation import M
from switch_when_the_ball_bypasses_the_forward import GUIDE as SWITCH_GUIDE,opening as switch_opening


def pitch(**fields):
    return dict(dict(active=1,possession=[1,1],mode="normal",score=[1,0],steps_left=100,
                     sticky=["right"],ball=[-.7,.1,0],ball_direction=[0,0,0],
                     ours=[[-.84,.1],[-.67,-.1],[-.45,0]],ours_direction=[[.01,0],[0,0],[0,0]],
                     ours_active=[1,1,1],theirs=[[1,0],[-.7,.1]],theirs_direction=[[0,0],[-.01,0]],
                     theirs_active=[1,1]),**fields)


class SprintFollowup(unittest.TestCase):
    def test_only_offer_a_distinct_turn_to_the_same_defender(self):
        before=pitch(sticky=["right","sprint"])
        self.assertIsNotNone(menu(before,pitch(),"4","r"))
        for after,intended,usual in ((pitch(active=2),"4","r"),(pitch(sticky=["left"]),"4","r"),
                                    (pitch(),"4","4"),(pitch(possession=[0,1]),"4","5"),
                                    (pitch(),"4","t"),(pitch(),"6","r")):
            with self.subTest(after=after,intended=intended,usual=usual):
                self.assertIsNone(menu(before,after,intended,usual))

    @patch("complete_the_turn_after_easing_off.speed",side_effect=["R","r","5"])
    def test_a_verified_release_has_only_one_followup(self,_speed):
        game=dict(decisions=[dict(state=pitch(sticky=["right","sprint"])),dict(state=pitch()),dict(state=pitch())])
        self.assertEqual(reconsider(game,0,"4",lambda _:self.fail()),"R")
        self.assertEqual(reconsider(game,1,"r",lambda _:"4"),"4")
        self.assertEqual(reconsider(game,2,"5",lambda _:self.fail()),"5")
        self.assertEqual(game["turn_after_release"],[dict(tick=1,original="r",intended="4",key="4")])


class FirstDefender(unittest.TestCase):
    @patch("review_what_the_press_is_still_defending.reachable_press")
    def test_release_uses_current_possession_and_requires_agreement_to_change_the_prior_choice(self,parent):
        from review_what_the_press_is_still_defending import reconsider
        s=pitch()
        s["possession"]=[0,1]
        def previous(game,t,key,choose):
            game["unopposed_run_choices"].append(dict(stage="review",tick=t,original="6",key="6"))
            return "6"
        parent.side_effect=previous
        for replies,expected in ((["1","2"],"C"),(["2","1"],"6"),(["1","1"],"6")):
            held=dict(start=0,button="c",review=4,active=1,possession=[1,1],mode="normal")
            opening=dict(tick=0,stage="first",carrier=1,other=2,key="c")
            game=dict(decisions=[dict(state=s)]*5,central_run_press=held,unopposed_run_choices=[opening])
            menu=[]
            answers=iter(replies)
            def choose(messages):
                menu.append(messages[1]["content"])
                return next(answers)
            self.assertEqual(reconsider(game,4,"6",choose),expected)
            self.assertIn("our #1 has the ball",menu[0])
            self.assertEqual(game["unopposed_run_choices"][-1]["key"],expected)
            self.assertEqual("central_run_press" in game,expected=="6")
            self.assertEqual(game["press_release_reviews"][-1]["original"],"6")

    @patch("press_only_with_a_reachable_defender.speed",side_effect=lambda game,t,k,choose:k)
    @patch("press_only_with_a_reachable_defender.offer")
    def test_only_the_models_reachable_defender_can_engage_pressure(self,offer,_speed):
        from press_only_with_a_reachable_defender import reconsider
        s=pitch()
        offer.return_value=(dict(menu="carrier approaching",active=1,other=2,carrier=1),"b")
        for choice, expected in (("4","4"),("c","4"),("b","b")):
            game=dict(decisions=[dict(state=s),dict(state=s)])
            self.assertEqual(reconsider(game,1,"4",lambda _:choice),expected)
            self.assertEqual("central_run_press" in game,choice=="b")
        offer.return_value=None
        game=dict(decisions=[dict(state=s),dict(state=s)])
        self.assertEqual(reconsider(game,1,"4",lambda _:self.fail()),"4")

    def approach(self):
        return pitch(ours=[[-.96,0],[-.76,.02],[-.4,0]],theirs=[[1,0],[-.58,0]],
                     theirs_direction=[[0,0],[-.009,0]])

    def test_offer_a_distinct_goal_side_direction_only_when_drifting_outside_the_lane(self):
        s=dict(self.approach(),ours=[[-.96,0],[-.60,.13],[-.4,0]])
        cue=run_cover(s,"6")
        self.assertIn(cue["heading"],("7","8","4"))
        self.assertEqual(set(displayed_keys(cue["menu"],prompt_keys(COVER_GUIDE))),{"6",cue["heading"]})
        self.assertIsNone(run_cover(s,cue["heading"]))
        self.assertIsNone(run_cover(dict(s,ours=[[-.96,0],[-.73,0],[-.4,0]]),"6"))

    def test_only_unopposed_carriers_moving_toward_goal(self):
        s=self.approach()
        memory={}
        event=run_opening(memory,10,s,s,"4")
        self.assertEqual(set(displayed_keys(event["menu"],prompt_keys(RUN_GUIDE))),{"4","b","c"})
        self.assertIsNone(run_opening(memory,59,s,s,"4"))
        for change in (dict(ours=[[-.96,0],[-.6,0],[-.4,0]]),dict(theirs_direction=[[0,0],[.008,0]]),
                       dict(sticky=["team_pressure"]),dict(score=[0,1])):
            other=dict(s,**change)
            self.assertIsNone(run_opening({},1,other,other,"4"))

    @patch("grade_warnings_before_the_scoring_shot.opening",side_effect=lambda _,t,*args:t==1)
    def test_warning_before_a_turnover_does_not_get_credit_for_the_later_goal(self,_opening):
        s=self.approach()
        states=[s]*7+[dict(s,score=[1,1])]
        shot=dict(tick=6,kind=0,team=1,action=8,shirt=1)
        goal=dict(tick=7,last_kick=shot)
        data=dict(states=states,touches=[shot],tape="4"*7,seed=12)
        self.assertTrue(warning_coverage(data,goal)["warnings"][0]["concession"])
        states[3]=dict(s,possession=[0,2])
        w=warning_coverage(data,goal)["warnings"][0]
        self.assertFalse(w["concession"] or w["shot"] or w["censored"])

    @patch("close_an_unopposed_central_run.speed",side_effect=lambda game,t,key,choose:key)
    def test_each_press_goes_to_review_on_a_change_of_owner(self,_speed):
        for button,sticky,release in (("c","pressure","C"),("b","team_pressure","B")):
            s=self.approach()
            game=dict(decisions=[dict(state=s),dict(state=s)])
            self.assertEqual(review_run(game,1,"4",lambda _:button),button)
            game["decisions"].append(dict(state=dict(s,sticky=[sticky])))
            self.assertEqual(review_run(game,2,"4",lambda _:self.fail()),"4")
            game["decisions"].append(dict(state=dict(s,sticky=[sticky],possession=[0,1])))
            self.assertEqual(review_run(game,3,"4",lambda _:release),release)
            self.assertNotIn("central_run_press",game)


class RestartReceiver(unittest.TestCase):
    def test_named_outlet_aim_expires_at_contact_and_each_change_requires_model_agreement(self):
        from choose_the_receiver_during_the_runup import steer
        s=pitch(mode="free_kick",ball=[-.7,-.1,0])
        s["ours"][2]=[-.7,.1]
        plan=dict(start=0,taker=1,outlet=2,forward=0,score=s["score"])
        def scenario():
            return dict(decisions=[dict(state=s)],pending_restart_aim=plan.copy())
        game=scenario()
        votes=iter(("2","1"))
        self.assertEqual(steer(game,0,"6",lambda _:next(votes)),"2")
        self.assertIn("pending_restart_aim",game)
        votes=iter(("1","1"))
        self.assertEqual(steer(game,0,"6",lambda _:next(votes)),"6")
        self.assertNotIn("pending_restart_aim",game)
        game=scenario()
        game["decisions"][0]["state"]=dict(s,mode="normal")
        self.assertEqual(steer(game,0,"6",lambda _:self.fail()),"6")
        self.assertNotIn("pending_restart_aim",game)

    def test_targeted_restart_aim_applies_only_during_the_same_takers_runup(self):
        from aim_the_ground_restart_at_support import aim
        s=dict(mode="free_kick", active=1, ours=[[0,0],[0,0],[0,.2]], ours_active=[True]*3, ball=[0,0,0])
        event=dict(taker=1,outlet=2)
        self.assertEqual(aim("hold",0,s,event,"p"),"p")
        self.assertEqual(aim("tap",1,s,event,"6"),"2")
        self.assertEqual(aim("tap",2,s,event,"6"),"6")
        self.assertEqual(aim("hold",3,s,event,"6"),"2")
        for changed in (dict(mode="normal"),dict(active=2),dict(ours_active=[True,True,False])):
            self.assertEqual(aim("hold",3,dict(s,**changed),event,"6"),"6")

    def test_restart_comparison_counts_both_new_and_prevented_losses(self):
        from hard_restart_comparisons import inspect
        def arm(lost,scored,target):
            return dict(lost_before_secured=lost,secured=not lost,scored=scored,conceded=0,kick=4,target=target)
        def event(t,a,b):
            return dict(tick=t,seed=11,score=[0,0],usual=a,fixed=a,reacting=dict(b,first_followup_change=2))
        a,b=arm(True,0,1),arm(False,1,2)
        packets=[dict(seed=11,records=[event(2,a,b),event(3,b,a)]),dict(seed=13,records=[])]
        r=inspect(packets)
        self.assertEqual(r["matches_with_opportunities"],1)
        self.assertEqual(r["slices"]["all"]["changes"]["lost_before_secured"],
                         dict(original=1,candidate=1,added=1,removed=1))
        self.assertEqual(r["slices"]["different physical target"]["positions"],2)
        self.assertEqual(r["paired_interval_per_100"]["scored"],[0,0])
        self.assertEqual(r["action_ranking"]["choices"],{"loft better":1,"ground better":1})

    def test_ranked_lofts_must_help_separate_fixtures_and_preserve_goals_against(self):
        from rank_the_two_reacting_restarts import CUTS,fit,prefers_loft
        rows=[]
        for i in range(16):
            features={name:0 for name,_ in CUTS}
            features["depth"]=35 if i>=8 else 20
            ground=dict(scored=0,conceded=0)
            rows.append(dict(seed=i,features=features,usual=dict(ground,scored=int(i>=8)),reacting=ground))
        rule=fit(rows)
        self.assertFalse(prefers_loft(rows[0],rule))
        self.assertTrue(prefers_loft(rows[-1],rule))
        rows[-1]["usual"]["conceded"]=1
        self.assertIsNone(fit(rows))

    def test_three_pass_plans_each_take_every_number(self):
        cue=dict(intro="Our restart. ",plans=PLANS)
        labels=[]
        def choose(prompt):
            menu=prompt[1]["content"]
            self.assertEqual(set(displayed_keys(menu,prompt_keys(DRIVEN_GUIDE))),{"1","2","3"})
            label=next(n for n in "123" if n+"=drive a long pass" in menu)
            labels.append(label)
            return label
        self.assertEqual(pick_plan(cue,choose),("l",["l"]*3))
        self.assertEqual(set(labels),set("123"))
        key,votes=pick_plan(cue,lambda _:"1")
        self.assertEqual((key,set(votes)),("h",set("hlp")))

    def test_numbered_kick_still_maps_to_the_same_physical_button_after_swap(self):
        def pick_ground(prompt):
            menu=prompt[1]["content"]
            self.assertEqual(set(displayed_keys(menu,prompt_keys(NUMBERED_GUIDE))),{"1","2"})
            return "1" if "1=ground pass" in menu else "2"
        menu="Ball in our half. h=lob pass | p=ground pass"
        self.assertEqual(numbered_kicks(menu,pick_ground),["p","p"])
        self.assertEqual(numbered_kicks(menu,lambda _:"1"),["h","p"])

    def test_danger_and_open_support_use_only_current_state(self):
        s=pitch(active=1,mode="free_kick",ball=[-.45,0,0],ours=[[-.95,0],[-.45,0],[-.51,.02],[-.3,.005]],
                ours_active=[1]*4,theirs=[[1,0],[-.24,.01]],possession=[-1,-1])
        rows=[dict(state=pitch()),dict(state=s)]
        e=restart_opening(rows,1,"h")
        self.assertEqual((e["forward"],e["outlet"]),(3,2))
        self.assertEqual(set(displayed_keys(e["menu"],prompt_keys(RESTART_GUIDE))),{"p","h"})
        self.assertIsNone(restart_opening(rows,1,"p"))
        rows.append(dict(state=s))
        self.assertIsNone(restart_opening(rows,2,"h"))

    def test_goal_after_a_stoppage_is_separate_from_the_original_restart(self):
        k=dict(tick=0,ms=5,team=0,shirt=1,target=2,action=6,kind=0)
        start=pitch(mode="free_kick",possession=[-1,-1])
        own=pitch(possession=[0,2])
        enemy=pitch(possession=[1,1])
        stopped=pitch(mode="throw_in")
        goal=pitch(score=[1,1])
        z=delivery([start,own,enemy,stopped,goal],[k],k,4)
        self.assertTrue(z["lost_before_secured"])
        self.assertFalse(z["secured"] or z["conceded_before_restart"])
        self.assertEqual((z["first_control"],z["conceded"]),([0,2],1))
        z=delivery([start,*[own]*5,enemy,goal],[k],k,7)
        self.assertTrue(z["secured"] and z["conceded_before_restart"])
        self.assertFalse(z["lost_before_secured"])


class OpportunityScoring(unittest.TestCase):
    def test_receiver_evidence_uses_distinct_other_matches(self):
        e=dict(usual="4",menu="Pressured @. 4=move left | p=ground pass")
        clean=dict(loss=False,advance=True,goals_for=0,goals_against=0)
        lost=dict(clean,loss=True)
        def example(seed,x,alt):
            return dict(seed=seed,action="pass",x=[x],usual=lost,alternative=alt)
        ref=[example(1,0,lost),example(2,0,clean),example(2,2,lost),*[example(i,1,clean) for i in range(3,7)]]
        text=evidence(e,{"p":("pass",[0])},1,ref)
        self.assertIn("5 similar matches",text)
        self.assertIn("turnovers 5 vs 0",text)
        self.assertEqual(set(displayed_keys(text,prompt_keys(MATCHED_GUIDE))),{"4","p"})
        self.assertIsNone(evidence(e,{"p":("pass",[0])},1,ref[:3]))

    def test_ignore_idle_and_only_credit_tactical_gains_at_equal_or_better_goals(self):
        def arm(loss,gf,ga):
            return dict(loss=loss,goals_for=gf,goals_against=ga)
        arms={"4":arm(True,1,0),"p":arm(False,0,0),"5":arm(False,1,0)}
        result=assess(arms,["4","p"],"4","4","loss")
        self.assertEqual((result["responsive"],result["missed"],result["missed_no_goal_cost"]),(1,1,0))
        self.assertEqual(result["chance_good"],.5)
        arms["p"]=arm(False,1,0)
        self.assertEqual(assess(arms,["4","p"],"4","4","loss")["missed_no_goal_cost"],1)
        self.assertEqual(assess(arms,["4","p"],"4","p","loss")["rescued"],1)
        self.assertEqual(assess(arms,["4"],"4","4","loss")["responsive"],0)


class AdvanceCover(unittest.TestCase):
    def test_project_onto_segment_and_stay_behind_keeper(self):
        self.assertEqual(closest_point((1,3),(0,0),(2,0)),(1,0))
        self.assertEqual(closest_point((3,3),(0,0),(2,0)),(2,0))
        s=pitch()
        cue=advance(s)
        self.assertLess(cue["post"],0)
        self.assertGreaterEqual(cue["target"][0],-M+1)
        self.assertLess(cue["target"][0],M*(s["ours"][0][0]+3*s["ours_direction"][0][0]))
        self.assertIsNone(advance(pitch(ours_direction=[[-.01,0],[0,0],[0,0]])))
        self.assertIsNone(advance(pitch(active=0)))
        self.assertIsNone(advance(pitch(possession=[0,1])))

    def test_cooldown_and_preserve_urgent_controls(self):
        s=pitch()
        memory={}
        first=opening(memory,10,s,"6")
        self.assertIsNotNone(first["menu"])
        self.assertIsNone(opening(memory,59,s,"6"))
        self.assertIsNone(opening(memory,60,s,"t")["menu"])
        self.assertIsNone(opening({},10,s,first["heading"])["menu"])


class FirstConcession(unittest.TestCase):
    def test_later_own_goal_does_not_turn_an_earlier_opponent_shot_into_a_goal(self):
        states=[pitch() for _ in range(15)]
        states[6]=pitch(mode="goal_kick")
        states[13:]=[pitch(score=[1,1]),pitch(score=[1,1])]
        def event(t,team,action):
            return dict(tick=t,team=team,action=action,kind=0,shirt=1,ms=t*100)
        g=inspect_match(dict(states=states,tape="5"*14,seed=4,score=[1,1],
                             touches=[event(5,1,8),event(12,0,4)]))
        self.assertEqual(g["first_goal"]["last_kick"]["team"],0)
        self.assertFalse(g["shots"][0]["scoring"])
        self.assertEqual(summarize([g])["last_kick"],{"our short pass":1})


class DefensiveSwitch(unittest.TestCase):
    @patch("compare_restart_deliveries_while_level.sprint",return_value="h")
    @patch("compare_restart_deliveries_while_level.choose_delivery",return_value="l")
    def test_restart_prompt_is_only_available_before_the_opening_goal(self,three_way,sprint):
        from compare_restart_deliveries_while_level import reconsider
        for score,expected in (([0,0],"l"),([1,0],"h"),([1,1],"h"),([0,1],"h")):
            game=dict(decisions=[dict(state=pitch(score=score))])
            self.assertEqual(reconsider(game,0,"h",None),expected)
        self.assertEqual((three_way.call_count,sprint.call_count),(1,3))

    def test_ball_race_excludes_the_controlled_forward_and_keeper(self):
        from read_the_race_before_switching import race
        s=pitch(ball=[-.50,0,0],ball_direction=[0,0,0],ours=[[-.50,0],[-.50,0],[-.47,0]],
                ours_direction=[[0,0],[0,0],[-.01,0]],theirs=[[1,0],[-.8,0]])
        self.assertEqual(race(s,"ours")[::2],(1,2))
        self.assertEqual(race(s,"theirs")[2],1)

    def test_early_switch_eval_counts_transient_warnings_and_keeps_its_delayed_control(self):
        from measure_how_early_to_switch_on_a_loose_ball import opportunities, WINDOW
        loose=pitch(possession=[-1,-1],ball=[-.45,0,0],ball_direction=[-.025,0,0],
                    ours=[[-.95,0],[.05,0],[-.48,0]])
        regained=dict(loose,possession=[0,2])
        for duration,expected in ((1,None),(4,3)):
            states=[loose]*duration+[regained]*(WINDOW+1-duration)
            events,censored=opportunities(states,"6"*WINDOW)
            self.assertEqual(list(events),[0])
            self.assertEqual((events[0]["delay"],events[0]["nearest"],censored),(expected,2,0))

    def test_waits_for_one_shirt_and_exposes_two_legal_buttons(self):
        s=pitch(ours=[[-.98,0],[.25,0],[-.68,.1]],possession=[-1,-1],ball_direction=[-.012,0,0])
        memory={}
        self.assertIsNone(switch_opening(memory,0,s,"6"))
        self.assertIsNone(switch_opening(memory,1,s,"6"))
        self.assertIsNone(switch_opening(memory,2,dict(s,active=2),"6"))
        for t in (3,4,5):
            self.assertIsNone(switch_opening(memory,t,s,"6"))
        cue=switch_opening(memory,6,s,"6")
        self.assertEqual(cue["shirt"],2)
        self.assertEqual(set(displayed_keys(cue["menu"],prompt_keys(SWITCH_GUIDE))),{"6","w"})
        self.assertIsNone(switch_opening(memory,7,s,"6"))

    def test_include_timeouts_in_capped_wait(self):
        def event(ticks,a,b):
            return dict(ticks=ticks,usual=dict(regain=a,conceded=False),pressure=dict(regain=b,conceded=False))
        arms=recovery_summary([event(50,None,10),event(50,20,None),event(45,3,8)])
        self.assertEqual(arms["usual"]["average_wait_capped_at_5s"],3.5)
        self.assertEqual(arms["pressure"]["average_wait_capped_at_5s"],3)
        self.assertEqual(arms["pressure"]["within_1s"],1)


class ReceiverMovement(unittest.TestCase):
    def test_count_the_return_in_the_same_move_and_exclude_a_pass_before_a_turnover(self):
        states=[pitch(possession=[0,1]) for _ in range(8)]
        states[6]=pitch(score=[2,0])
        def reception(t,rt,passer,receiver):
            return dict(tick=t,passer=passer,controlled_receipt=True,type="short pass",receipt=dict(tick=rt,shirt=receiver))
        events=[reception(1,2,1,2),reception(3,4,2,1)]
        played,unlinked,cut=moves(states,events,6)
        self.assertEqual((played[0]["passes"],played[0]["goal"],played[0]["return_pass"],unlinked,cut),
                         (2,True,True,0,False))
        states[3]=pitch(possession=[1,1])
        played,_,_=moves(states,events,6)
        self.assertEqual([(a["passes"],a["goal"]) for a in played],[(1,False),(0,True)])

    def test_separate_quick_release_and_later_loss(self):
        states=[pitch(possession=[0,1]) for _ in range(35)]
        m=dict(receipt=2,receiver=1)
        shot=dict(tick=3,shirt=1,team=0,action=8,kind=0)
        self.assertTrue(receiver_read(states,[shot],0,m)["quick_release"])
        states[10]=pitch(possession=[1,1])
        late=dict(shot,tick=10)
        r=receiver_read(states,[late],0,m)
        self.assertTrue(r["lost"])
        self.assertFalse(r["shot"])
        self.assertEqual(r["metres_moved"],0)

    @patch("compare_the_next_touch_under_pressure.routes")
    @patch("compare_the_next_touch_under_pressure.carrying_lanes")
    def test_display_only_available_turn_and_onside_outlet(self,lanes,routes):
        lanes.return_value={"6":{"room":1,"gain":3},"8":{"room":3,"gain":0}}
        route=dict(shirt=2,gain=3,offside=False,features=[0]*10+[2,4])
        routes.return_value={"p":route}
        close=pitch(theirs=[[1,0],[-.67,-.09]],possession=[0,1])
        states=[pitch(possession=[0,2]),*[close]*6]
        offered=receiver_options(states,6,"6")
        self.assertEqual(set(displayed_keys(offered["menu"],prompt_keys(RECEIVER_GUIDE))),{"6","8","p"})
        route["offside"]=True
        self.assertEqual(set(receiver_options(states,6,"6")["buttons"]),{"6","8"})
        self.assertIsNone(receiver_options(states,6,"s"))
        self.assertIsNone(receiver_options([pitch(possession=[1,1]),*states[1:]],6,"6"))

    def test_progress_after_an_interception_is_excluded(self):
        s=pitch(possession=[0,1])
        r=receiving_outcomes(s,[pitch(possession=[1,1]),pitch(possession=[0,2],ball=[0,0,0])])
        self.assertTrue(r["loss"])
        self.assertFalse(r["advance"])
        self.assertFalse(r["teammate"])


class TurnoverAttack(unittest.TestCase):
    def test_receiver_value_stops_the_move_at_the_first_loss(self):
        start=pitch(mode="free_kick",possession=[0,1])
        caught=pitch(possession=[0,2])
        lost=pitch(possession=[1,2])
        regained=pitch(possession=[0,2],ball=[.2,0,0])
        goal=pitch(mode="kickoff",score=[2,0])
        shot=dict(tick=3,team=0,kind=0,action=8)
        states=[start,caught,lost,regained,goal]
        result=after_pass(states,[shot],4)
        self.assertFalse(result["progressed_8m"] or result["shot_in_move"])
        self.assertTrue(result["opponent_won_ball_in_move"])
        self.assertEqual((result["goals_for"],result["goals_against"]),(1,0))
        self.assertIsNone(after_pass(states,[shot],5))

    def test_receiver_value_counts_the_shot_that_ends_the_move(self):
        start=pitch(mode="free_kick",possession=[0,1])
        advanced=pitch(possession=[0,2],ball=[.1,0,0])
        goal=pitch(mode="kickoff",score=[2,0])
        result=after_pass([start,start,advanced,goal],[dict(tick=2,team=0,kind=0,action=8)],3)
        self.assertTrue(result["progressed_8m"] and result["shot_in_move"])
        self.assertFalse(result["opponent_won_ball_in_move"])
        self.assertEqual(result["goals_for"],1)

    def test_first_contested_touch_offers_release_once(self):
        prev=pitch(possession=[-1,-1])
        s=pitch(possession=[0,1],theirs=[[.98,0],[-.67,-.09]],sticky=["right","sprint"])
        memory={}
        e=touch_opening(memory,2,prev,s,"l")
        self.assertEqual(set(displayed_keys(e["menu"],prompt_keys(TOUCH_GUIDE))),{"l","R"})
        self.assertIsNone(touch_opening(memory,3,prev,s,"l"))
        self.assertIsNone(touch_opening({},2,s,s,"l"))
        self.assertIsNone(touch_opening({},2,prev,dict(s,sticky=["right"]),"l"))

    def test_distinguish_a_later_loss_from_a_failed_recovery(self):
        own=pitch(possession=[0,1])
        enemy=pitch(possession=[1,1])
        secured=first_touch_outcomes(own,[own,own,enemy])
        self.assertTrue(secured["lost"] and secured["secured"])
        self.assertFalse(secured["lost_before_secured"])
        self.assertTrue(first_touch_outcomes(own,[own,enemy,own])["lost_before_secured"])

    def test_brief_own_touch_does_not_end_an_established_opposition_attack(self):
        states=[pitch(possession=[side,1]) for side in (0,0,0,1,1,1,0,1,1,1,1)]
        for s in states[:3]:
            s["ball"]=[.45,0,0]
        states[-1]["score"]=[1,1]
        self.assertEqual(reattribute(states,1)["first"]["turnover"]["origin"],"defensive third")
        self.assertEqual(reattribute(states,3)["first"]["turnover"]["origin"],"attacking half")
        self.assertIsNone(reattribute(states,5)["first"]["turnover"])

    def test_recovery_resets_attribution_and_restart_clears_origin(self):
        states=[pitch(possession=p) for p in ([0,1],[-1,-1],[1,1],[0,1],[1,1],[1,1],[1,1])]
        states[3]["ball"]=[.4,0,0]
        states[-1]["score"]=[1,1]
        touches=[dict(tick=2,team=1,action=8,kind=0,shirt=1)]
        r=turnover_match(dict(seed=2,states=states,touches=touches))
        self.assertEqual([(e["origin"],e["shot"],e["outcome"]) for e in r["events"]],
                         [("defensive third",True,"our control"),("attacking half",False,"first goal against")])
        states[3]["mode"]="throw_in"
        after=turnover_match(dict(seed=2,states=states,touches=touches))
        self.assertIsNone(after["first_goal"]["direct_loss"])


if __name__=="__main__":
    unittest.main()
