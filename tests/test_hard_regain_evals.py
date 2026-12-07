import unittest

from hard_regain_evals import fixtures_events, sequence, summarize
from hard_eval_report import first_touch_choices


def state(side=-1, shirt=-1):
    return dict(score=[0,0], mode="normal", possession=[side,shirt], ball=[-.4,0.,0.],
                active=1, ours=[[-1,0],[-.4,0],[-.6,0]], theirs=[[1,0],[-.38,0]],
                theirs_active=[True,True])


def game(states):
    return dict(seed=1, score=states[-1]["score"], decisions=[dict(state=s,action="right") for s in states[:-1]],
                final_state=states[-1])


class RegainTests(unittest.TestCase):
    def test_only_same_teammate_for_three_uninterrupted_ticks_counts(self):
        states = [state(0,1)] + [state() for _ in range(80)]
        for t in (2,3,5,6,7):
            states[t]["possession"] = [0,2]
        states[7]["ball"][0] = .01
        states[10]["possession"] = [1,1]
        record = sequence(states,0)
        self.assertEqual((record["receiver"],record["secure_outlet"],record["exit"],record["lost"]), (2,7,7,10))

    def test_never_attributes_a_goal_across_our_touch_or_a_restart(self):
        for interruption in ("none","our_touch","restart"):
            with self.subTest(interruption=interruption):
                states = [state(0,1),state(1,1)] + [state() for _ in range(79)]
                if interruption=="our_touch":
                    states[2]["possession"] = [0,2]
                if interruption=="restart":
                    states[2]["mode"] = "free_kick"
                states[3]["score"] = [0,1]
                r = sequence(states,0)
                self.assertEqual(r["conceded_after_loss"], 3 if interruption=="none" else None)

    def test_a_regain_is_counted_once_and_only_with_full_followup(self):
        states = [state(1,1),state(),state(0,1),state(0,1)] + [state() for _ in range(80)]
        states[-2:] = [state(1,1),state(0,1)]
        r = fixtures_events(game(states))
        self.assertEqual([e["tick"] for e in r["regains"]], [2])
        self.assertEqual(r["censored"], {"scoreless":1})
        states[1]["mode"] = "throw_in"
        self.assertFalse(fixtures_events(game(states))["regains"])

    def test_boundaries_and_opening_goal_at_final_observation(self):
        states = [state(1,1),state(0,1)] + [state() for _ in range(80)]
        states[31]["possession"] = [1,1]
        states[-1].update(score=[0,1], mode="kick_off")
        report = summarize([fixtures_events(game(states))])
        self.assertEqual(report["opening"]["after_measured_regain_and_loss_8s"],1)
        s = report["groups"]["scoreless"]
        self.assertEqual((s["opportunities"],s["lost_1s"],s["lost_3s"],s["lost_before_secure_outlet_3s"]), (1,0,1,1))

    def test_regret_uses_only_situations_where_the_buttons_change_the_outcome(self):
        def record(carry_loses, pass_loses, chosen):
            return dict(choices=dict(usual="6", low_pass="p", hosted=chosen),
                        arms={"6":dict(outcomes=dict(lost_3s=carry_loses)), "p":dict(outcomes=dict(lost_3s=pass_loses))})
        rows = [record(True,True,"6"), record(False,False,"p"),
                record(True,False,"p"), record(False,True,"p")]
        self.assertEqual(first_touch_choices(rows), dict(both_lost=1, sensitive=2, chosen_safe=1,
                                                         prevented=1, introduced=1))


if __name__ == "__main__":
    unittest.main()
