"""Regression cases for clean wins, paired fixtures and tactical scoring."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hard_evals import DEVELOPMENT, FILES, check_design, first_difference, reserve, verified_game, verdict
from hard_eval_metrics import comparison, count_outlet, count_transition, reliability, tactical_counts, tactics_summary
from hard_replay_evals import grade, rank_action_pairs, replace_observations, same_menu_control, state_pairs
from hard_eval_review import first_concession
from hard_finishing_evals import outcome as finishing_outcome
from unranked_defender_options import reconsider as reconsider_defender
from collections import Counter


def situation(side,shirt,score=(0,0),mode="normal"):
    return dict(possession=[side,shirt],active=4,ball=[-.4,0,0],score=list(score),mode=mode)


class OutcomeTests(unittest.TestCase):
    def test_same_menu_control_excludes_siblings_and_weights_donor_matches_equally(self):
        cases = [dict(id=k, task="shot", seed=seed, buttons=buttons) for k, seed, buttons in
                 (("a", 1, "ps"), ("b", 1, "sp"), ("c", 2, "ps"), ("d", 3, "ps"), ("e", 4, "6s"))]
        picks = dict(a="s", b="s", c="p", d="p", e="6")
        # Only action s on position d scores. Seeds 1 and 2 donate an equal vote at d.
        answers = {c["id"]:dict(outcomes={k:dict(goals_for=int(c["id"]=="d" and k=="s"), goals_against=0)
                                          for k in c["buttons"]}) for c in cases}
        result = same_menu_control(cases, answers, picks)["shot"]
        self.assertEqual(result["matched_positions"], 4)
        self.assertEqual(result["exam_positions"], 5)
        self.assertEqual(result["goals_for"], 0)
        self.assertEqual(result["other_seed_goals_for"], .5)

    def test_button_rankings_respect_ties_goal_tradeoffs_and_turnover_direction(self):
        task = "carry or pass after a regain"
        cases = [dict(id="first", task=task, buttons=["p", "6", "s", "h"])]
        def outcome(gf, ga, loss):
            return dict(goals_for=gf, goals_against=ga, lost_3s=loss)
        answers = {"first":dict(outcomes={"p":outcome(0, 0, False), "6":outcome(0, 0, True),
                                          "s":outcome(1, 0, True), "h":outcome(1, 1, True)})}
        ranking = {"first":dict(mean_logprobs={"p":-1, "6":-2, "s":-1, "h":-3})}
        score = rank_action_pairs(cases, answers, ranking)[task]
        self.assertEqual(score["goal_difference"], dict(pairs=3, correct=2, tied=1, positions=1))
        self.assertEqual(score["lost_3s"], dict(pairs=1, correct=1, tied=0, positions=1))
        del ranking["first"]["mean_logprobs"]["h"]
        with self.assertRaises(ValueError):
            rank_action_pairs(cases, answers, ranking)

    def test_analyses_without_full_match_stages_can_share_the_fixture_directory(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            analysis = root / "shot-forecast"
            analysis.mkdir()
            (analysis / "design.json").write_text('{"groups":{"training":[]}}')
            trial = root / "full-match-trial"
            for arm in ("current", "challenger"):
                profile = trial / "players" / arm
                profile.mkdir(parents=True)
                for name in FILES:
                    (profile / name).write_text(name)
            with patch("hard_evals.TRIALS", root), patch("hard_evals.RUNS", root):
                plan = reserve(trial)
            check_design(plan, ("screen", "confirmation", "reliability"))

    def test_new_context_preserves_all_native_buttons_and_frozen_cases(self):
        cases=[dict(id="case",buttons=["p","s"],system="",observation="s=shoot | p=pass")]
        revised=replace_observations(cases,{"case":"p=pass to the striker | s=shoot now"})
        self.assertTrue(revised[0]["observation"].startswith("p="))
        self.assertTrue(cases[0]["observation"].startswith("s="))
        for bad in ({},{"case":"s=shoot now"},{"case":"s=shoot | p=pass | 6=carry"}):
            with self.assertRaises(ValueError):
                replace_observations(cases,bad)

    def test_state_read_requires_two_correct_different_actions_on_distinct_seeds(self):
        cards=[dict(id=k,seed=i,task="finishing",buttons=["s","6"]) for i,k in enumerate(("a","b","c"))]
        yes,no=dict(goals_for=1,goals_against=0),dict(goals_for=0,goals_against=0)
        labels={"a":dict(usual="s",outcomes={"s":yes,"6":no}),
                "b":dict(usual="s",outcomes={"s":no,"6":yes}),
                "c":dict(usual="s",outcomes={"s":yes,"6":yes})}
        fixed=dict.fromkeys(labels,"s")
        example,=state_pairs(cards,labels,fixed)
        self.assertFalse(example["both_best"])
        self.assertFalse(example["different_choices"])
        self.assertTrue(state_pairs(cards,labels,dict(fixed,b="6"))[0]["both_best"])
        cards[1]["seed"]=cards[0]["seed"]
        self.assertFalse(state_pairs(cards,labels,fixed))

    def test_finishing_credit_stops_at_an_interception_or_restart(self):
        opening = situation(0,4)
        teammate = situation(0,9)
        defender = situation(1,3)
        goal = situation(-1,-1,score=(1,0),mode="kick_off")
        before = finishing_outcome([teammate,defender,goal], opening)
        self.assertEqual(before, dict(goals_for=1, goals_against=0, teammate_received_before_loss=1,
                                      opponents_gained_in_open_play=1))
        after = finishing_outcome([defender,teammate], opening)
        self.assertEqual(after["teammate_received_before_loss"], 0)
        restart = finishing_outcome([situation(-1,-1,mode="throw_in"),defender], opening)
        self.assertEqual(restart["opponents_gained_in_open_play"], 0)

    def test_trailing_defender_scope_uses_current_ball_position(self):
        cfg = dict(interval=1, cooldown=80)
        state = dict(active=1, ours=[[0,0],[0,0]], ball=[0,0])
        game = dict(features={"unranked_defender_options":cfg}, decisions=[dict(state=state)])
        with patch("unranked_defender_options.menu", return_value=None) as menu:
            self.assertEqual(reconsider_defender(game, 0, "4", None), "4")
            self.assertEqual(menu.call_count, 1)
            cfg["only_when_trailing_ball"] = True
            for ball_x in (0, .1, -.1):
                state["ball"][0] = ball_x
                self.assertEqual(reconsider_defender(game, 0, "4", None), "4")
            self.assertEqual(menu.call_count, 2)

    def test_review_reports_last_control_before_conceding_and_respects_restarts(self):
        states = [situation(0,4), situation(-1,-1), situation(1,8)]
        game = dict(decisions=[dict(state=s, action="right") for s in states],
                    final_state=situation(-1,-1,score=(0,1),mode="kick_off"))
        event = first_concession(game)
        self.assertEqual(event["scoring_transition"], 2)
        self.assertEqual(event["last_own_control_within_8s"]["frame"], 0)
        states[1]["mode"] = "throw_in"
        self.assertIsNone(first_concession(game)["last_own_control_within_8s"])
        game["final_state"]["score"] = [0,0]
        self.assertIsNone(first_concession(game))

    def test_clean_draw_is_not_a_clean_win(self):
        pairs=[dict(seed=1,current=[1,1],challenger=[0,0],first_changed_frame=2)]
        result=comparison(pairs)
        self.assertEqual(result["totals"]["challenger"]["clean_sheets"],1)
        self.assertEqual(result["totals"]["challenger"]["clean_wins"],0)

    def test_an_extra_win_can_cost_a_clean_win(self):
        pairs=[dict(seed=1,current=[2,0],challenger=[2,1],first_changed_frame=0),
               dict(seed=2,current=[0,0],challenger=[3,1],first_changed_frame=7)]
        result=comparison(pairs)
        self.assertTrue(result["checks"]["preserve_wins"])
        self.assertFalse(result["checks"]["preserve_clean_wins"])
        self.assertFalse(result["passed"])

    def test_genuine_clean_improvement_and_noop(self):
        pair=dict(seed=7,current=[1,1],challenger=[1,0],first_changed_frame=6)
        good=comparison([pair])
        self.assertTrue(good["passed"])
        self.assertEqual(verdict(dict(screen=good)),"await fresh paired confirmation")
        same=comparison([dict(pair,challenger=[1,1],first_changed_frame=None)])
        self.assertFalse(same["passed"])
        self.assertEqual(same["paired_deltas"]["win_rate"]["bootstrap_95"],[0,0])
        self.assertEqual(verdict(dict(screen=good,confirmation=same)),"keep incumbent after confirmation")
        with self.assertRaises(ValueError):
            comparison([pair,pair])

    def test_reliability_is_two_independent_perfect_blocks(self):
        a=[dict(seed=i,score=[1,0]) for i in range(20)]
        b=[dict(seed=100+i,score=[2,0]) for i in range(20)]
        self.assertTrue(reliability([a,b])["passed"])
        for score in ([0,0],[2,1],[0,1]):
            self.assertFalse(reliability([a,[*b[:-1],dict(b[-1],score=score)]])["passed"])
        for incomplete in ([a,a],[a,b[:-1]]):
            with self.assertRaises(ValueError):
                reliability(incomplete)

    def test_reused_confirmation_seed_is_rejected(self):
        with self.assertRaises(ValueError):
            check_design(dict(screen=DEVELOPMENT,confirmation=DEVELOPMENT),("screen","confirmation"))

    def test_native_divergence_preceding_a_decision_is_invalid(self):
        a=dict(seed=42,decisions=[dict(state={"score":[0,0]},action="right")],final_state={})
        b=dict(a,decisions=[dict(state={"score":[0,0]},action="left")])
        self.assertEqual(first_difference(a,b),0)
        b["decisions"][0]["state"]["score"]=[0,1]
        with self.assertRaises(ValueError):
            first_difference(a,b)

    def test_partial_native_proof_is_rejected(self):
        game=dict(seed=42,finished=True,view=12,score=[3,0],final_state={"score":[3,0]},frames=3001)
        proof=dict(seed=42,score=[3,0],frames=3001,verified_decisions=3000)
        with patch("hard_evals.folder_info",return_value=({}, {42:proof}, {}, "hash")), patch("hard_evals.load_match",return_value=game):
            with self.assertRaisesRegex(ValueError,"native proof"):
                verified_game(Path("fixtures"),42)


class TacticalTests(unittest.TestCase):
    def test_late_transition_with_only_seven_seconds_is_censored(self):
        states=[situation(0,4)]+[situation(1,5) for _ in range(72)]
        game=dict(decisions=[dict(state=s,frame=i,action="idle") for i,s in enumerate(states[:-1])],
                  frames=len(states)-1,final_state=states[-1])
        c=tactical_counts(game)
        self.assertEqual(c["transition_cases"],0)
        self.assertEqual(c["transition_censored"],1)

    def test_each_attack_is_counted_once_on_box_entry(self):
        states=[situation(0,4) for _ in range(92)]
        for s in states[2:]:
            s["ball"]=[.85,0,0]
        for s in states[11:]:
            s["mode"]="kick_off"
            s["score"]=[1,0]
        game=dict(decisions=[dict(state=s,frame=i,action="idle") for i,s in enumerate(states[:-1])],
                  frames=len(states)-1,final_state=states[-1])
        c=tactical_counts(game)
        self.assertEqual(c["attacking_box_entries"],1)
        self.assertEqual(c["box_entry_goals"],1)
    def test_receiver_must_keep_three_consecutive_touches(self):
        counts=Counter()
        s=situation(0,4)
        teammate=situation(0,8)
        count_outlet(counts,[teammate,teammate,situation(-1,-1),teammate,situation(1,7)],s)
        self.assertEqual(counts["stable_outlets"],0)
        self.assertEqual(counts["regain_lost_in_own_half"],1)
        count_outlet(counts,[teammate]*3+[situation(1,7)],s)
        self.assertEqual(counts["stable_outlets"],1)
        self.assertEqual(counts["regain_lost_in_own_half"],1)
        count_outlet(counts,[situation(-1,-1,mode="throw_in")]+[teammate]*3,s)
        self.assertEqual(counts["stable_outlets"],1)

    def test_recovery_ends_scoring_attribution(self):
        counts=Counter()
        them=situation(1,5)
        goal=situation(-1,-1,score=(0,1),mode="kick_off")
        count_transition(counts,[situation(0,2)]*2+[goal],them)
        count_transition(counts,[situation(0,2)]*3+[goal],them)
        self.assertEqual(counts["conceded_before_recovery"],1)
        self.assertEqual(counts["stable_recoveries"],1)

    def test_rates_are_opportunity_weighted_and_zero_denominators_are_missing(self):
        scores=tactics_summary(Counter(stable_outlets=3,regain_cases=12))
        self.assertEqual(scores["pressured_regain_outlet_3s"]["rate"],.25)
        self.assertIsNone(scores["central_shots_per_wide_loft"]["rate"])

    def test_fixed_replays_require_every_case_and_a_measured_button(self):
        c=[dict(id="a",task="covering a runner",buttons=["6","3"])]
        v=dict(goals_for=0,goals_against=1,stable_regain_by_8s=0,box_before_regain=1)
        o={"a":dict(usual="6",outcomes={"6":v,"3":dict(v,goals_against=0)})}
        result=grade(c,o,{"a":"3"})["tasks"]["covering a runner"]
        self.assertEqual(result["candidate"]["goals_against"],0)
        self.assertEqual(result["goal_difference"]["usual_shortfall"],1)
        self.assertEqual(result["goal_difference"]["candidate_best_on_sensitive_decisions"],1)
        self.assertEqual(result["goal_difference"]["candidate_shortfall"],0)
        missed=grade(c,o,{"a":"6"})["missed_goal_difference"]
        self.assertEqual(missed[0]["best_buttons"],["3"])
        self.assertEqual(missed[0]["goal_difference_shortfall"],1)
        for picks in ({},{"a":"p"},{"a":"6","extra":"5"}):
            with self.assertRaises(ValueError):
                grade(c,o,picks)
        hidden={"a":dict(o["a"],outcomes=dict(o["a"]["outcomes"],s=dict(v,goals_for=5)))}
        with self.assertRaises(ValueError):
            grade(c,hidden,{"a":"3"})


if __name__=="__main__":
    unittest.main()
