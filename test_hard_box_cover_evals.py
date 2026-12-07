import unittest

from hard_box_cover_evals import evaluate_alert, lane_cover, summarize


def pitch(**changes):
    return dict(dict(ours=[[-.98, 0], [-.74, 0], [-.5, .2]], ours_active=[1, 1, 1],
                     theirs=[[.98, 0], [-.7, 0]], possession=[1, 1],
                     active=1, mode="normal", score=[1, 0]), **changes)


class BoxCoverTest(unittest.TestCase):
    def test_screen_needs_available_outfielder_between_carrier_and_goal(self):
        self.assertEqual(lane_cover(pitch(), 1), "controlled defender")
        self.assertEqual(lane_cover(pitch(active=2), 1), "teammate only")
        self.assertEqual(lane_cover(pitch(ours_active=[1, 0, 1]), 1), "no outfielder")
        self.assertEqual(lane_cover(pitch(ours=[[-.74, 0], [-.68, 0], [-.74, .1]]), 1), "no outfielder")

    def test_half_second_requires_original_runner_and_live_ball(self):
        start = pitch()
        states = [start] * 51
        states[1] = pitch(possession=[-1, -1])
        self.assertEqual(evaluate_alert(states, 0)["cover_at_half_second"], "controlled defender")
        states[5] = pitch(possession=[-1, -1])
        self.assertIsNone(evaluate_alert(states, 0)["cover_at_half_second"])
        states[5] = start
        states[3] = pitch(possession=[1, 2])
        self.assertIsNone(evaluate_alert(states, 0)["cover_at_half_second"])

    def test_regains_and_restarts_end_the_scoring_attack(self):
        goal = pitch(score=[1, 1], mode="kickoff")
        states = [pitch()] * 9 + [goal] * 42
        self.assertTrue(evaluate_alert(states, 0)["lost_clean_sheet_on_attack"])
        states[4:7] = [pitch(possession=[0, 2])] * 3
        result = evaluate_alert(states, 0)
        self.assertEqual(result["stable_recovery_tick"], 6)
        self.assertFalse(result["lost_clean_sheet_on_attack"])
        self.assertIsNone(result["cover_at_half_second"])
        states[4:7] = [pitch(mode="throw_in")] * 3
        self.assertFalse(evaluate_alert(states, 0)["lost_clean_sheet_on_attack"])

    def test_truncation_and_rate_denominators(self):
        self.assertIsNone(evaluate_alert([pitch()] * 50, 0))
        covered = evaluate_alert([pitch()] * 51, 0)
        loose = evaluate_alert([pitch()] + [pitch(possession=[-1, -1])] * 50, 0)
        counts = summarize([dict(cases=[covered, loose])])
        self.assertEqual(counts["all"]["alerts"], 2)
        self.assertEqual(counts["all"]["same_carrier_half_second"], 1)
        self.assertEqual(counts["all"]["screened_half_second"], 1)


if __name__ == "__main__":
    unittest.main()
