"""Regression cases for event attribution to the initiating decision."""
import unittest
from hard_event_metrics import compare,measure
from hard_event_report import receiver_prediction


def situation(owner=(1,1),defender_x=-.3,score=(0,0),mode="normal",receiver_x=.4):
    return dict(mode=mode,score=list(score),active=1,possession=list(owner),ball=[-.45,0,0],
                ours=[[-.97,0],[defender_x,.01],[receiver_x,.01]],theirs=[[.97,0],[-.45,0],[-.4,0]])


def touch(step,team,shirt,action,target=None):
    return dict(step=step,team=team,shirt=shirt,action=action,type="kicked",target=target)


class EventTests(unittest.TestCase):
    def test_forecast_is_scored_against_kick_target_and_actual_receiver_separately(self):
        text = "If the ground pass arrives at #7 in about 0.8 s"
        metrics = dict(pass_type="short pass", target=5, receiver=7, receipt=12)
        r = receiver_prediction(text, metrics)
        self.assertEqual((r["forecast_shirt"], r["engine_target"], r["actual_receiver"]), (7, 5, 7))
        self.assertEqual(r["arrival_minus_forecast_seconds"], .4)
        self.assertIsNone(receiver_prediction(text, dict(metrics, receiver=5))["arrival_minus_forecast_seconds"])
        self.assertIsNone(receiver_prediction(text, dict(metrics, pass_type="high pass"))["engine_target"])
        self.assertIsNone(receiver_prediction("No estimate", metrics))

    def test_goal_side_must_precede_release_and_follow_original_matchup(self):
        start=situation()
        future=[situation(defender_x=-.48)]*8
        past=measure(start,future,[touch(2,1,1,"shot")],"covering a runner")
        self.assertEqual((past["goal_side"],past["shot_lane_block"],past["shot_before_regain"]),(1,1,2))
        self.assertIsNone(measure(start,future,[touch(1,1,1,"shot")],"covering a runner")["goal_side"])
        other=situation((1,2),defender_x=-.48)
        self.assertIsNone(measure(start,[other,*future],[],"covering a runner")["goal_side"])

    def test_regain_needs_three_ticks_and_paired_timing_reports_disappearing_shot(self):
        start=situation()
        got=situation((0,2))
        a=measure(start,[got,got,start,got,got,got],[touch(3,1,1,"shot")],"covering a runner")
        b=measure(start,[got]*6,[],"covering a runner")
        self.assertEqual((a["stable_regain"],b["stable_regain"]),(6,3))
        r=compare([(a,b)])
        self.assertEqual(r["paired_timing"]["stable_regain"]["median_change_seconds"],-.3)
        self.assertEqual(r["paired_timing"]["shot_before_regain"]["only_usual"],1)
        self.assertIsNone(r["paired_timing"]["shot_before_regain"]["median_change_seconds"])

    def test_physical_pass_target_receipt_and_followup(self):
        start=situation((0,1))
        future=[situation((-1,-1)),situation((0,2)),situation((0,2)),situation((0,2),receiver_x=.44),
                situation((1,2)),situation((1,2)),situation((1,2))]
        p=measure(start,future,[touch(1,0,1,"short pass",2)],"outlet under pressure")
        self.assertEqual((p["pass_released"],p["receipt"],p["secured_receipt"],p["target"]),(1,2,4,2))
        self.assertGreater(p["receiver_05s_metres"],1)
        self.assertTrue(p["loss_in_own_half"])
        self.assertIsNone(measure(start,future,[],"outlet under pressure")["receipt"])

    def test_shot_at_goal_and_offside_whistle_are_physical_events(self):
        start=situation((0,1))
        goal=situation((-1,-1),score=(1,0),mode="kickoff")
        m=measure(start,[goal,goal],[touch(1,0,1,"shot"),touch(2,1,1,"shot")],"shoot, carry or pass")
        self.assertEqual(m["shot_for"],1)
        self.assertIsNone(m["shot_against"])
        stop=situation((-1,-1),mode="free_kick")
        m=measure(start,[stop],[touch(1,0,2,"offside whistle")],"outlet under pressure")
        self.assertTrue(m["own_offside"])


if __name__=="__main__":unittest.main()
