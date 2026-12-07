import unittest

from hard_receiver_defense_evals import receptions, summarize


def state():
    return dict(score=[0, 0], mode="normal", possession=[-1, -1], ball=[-.6, 0., 0.],
                active=1, ours_active=[True]*3, ours=[[-.95, 0.], [-.63, 0.], [-.32, -.2]],
                theirs=[[.95, 0.], [-.45, 0.], [-.60, 0.]])


def kick(t, team, shirt, action):
    return dict(tick=t, team=team, shirt=shirt, type="kicked", action=action)


class ReceiverTests(unittest.TestCase):
    def setUp(self):
        self.states = [state() for _ in range(110)]
        self.states[3]["possession"] = [1, 2]
        for s in self.states[6:]:
            s["score"] = [0, 1]
        self.kicks = [kick(1, 1, 1, "short pass"), kick(3, 1, 2, "shot")]

    def test_same_tick_shot_and_goal(self):
        rows = receptions(self.states, self.kicks)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["receipt"], rows[0]["shot"], rows[0]["goal"]), (3, 3, 6))
        self.assertTrue(rows[0]["at_receipt"]["screened"])
        self.assertEqual(summarize(rows)["median_seconds_to_shot"], 0)

    def test_interception_or_restart_breaks_pass(self):
        self.states[2]["possession"] = [0, 2]
        self.assertEqual(receptions(self.states, self.kicks), [])
        self.states[2].update(possession=[-1, -1], mode="free_kick")
        self.assertEqual(receptions(self.states, self.kicks), [])

    def test_another_shot_cannot_earn_goal_for_first(self):
        self.kicks.append(kick(5, 1, 1, "shot"))
        result = summarize(receptions(self.states, self.kicks))
        self.assertEqual((result["receipts"], result["shots"], result["goals"]), (1, 1, 0))

    def test_near_full_time_is_excluded(self):
        self.assertEqual(receptions(self.states[:65], self.kicks), [])


if __name__ == "__main__":
    unittest.main()
