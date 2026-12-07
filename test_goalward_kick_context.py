import unittest

from goalward_kick_context import choose_kick, offer
from goalward_kick_policy import messages
from goalward_trajectory import crosses_between_posts, reconsider
from sampling_protocol import BALANCED_SUFFIX


def carrier(width, speed):
    return dict(active=1, possession=[0, 1], mode="normal", ball=[-.8, width, 0],
                ours=[[0, 0], [-.8, width]], ours_direction=[[0, 0], [speed, 0]],
                sticky=["right"], theirs_active=[True], theirs=[[.9, 0]], theirs_direction=[[0, 0]])


class KickContextTests(unittest.TestCase):
    def test_goal_line_intersection_and_reconstruction_of_the_final_hosted_prompt(self):
        s = carrier(-.02, -.01)
        s["ball_direction"] = [-.01, 0, 0]
        game = dict(features={"goalward_kick": {"goal_line_only":True, "describe_loft":True}},
                    decisions=[dict(state=s)])
        self.assertTrue(crosses_between_posts(s))
        seen = []
        def sample(prompt):
            seen.append(prompt)
            return ("9", "h", "9")[len(seen)-1]
        self.assertEqual(reconsider(game, 0, "h", sample), "9")
        self.assertEqual(messages(game,0), seen[-1])
        self.assertIn("Our keeper", seen[-1][1]["content"])
        s["ours_direction"][1][1] = -.02
        self.assertFalse(crosses_between_posts(s))
        self.assertEqual(reconsider(game, 0, "h", lambda _: self.fail("Outside the posts")), "h")

    def test_body_velocity_and_touchline_determine_the_offered_turn(self):
        for width, key in [(-.04, "9"), (.04, "3")]:
            options = offer(carrier(width, -.008), "h")
            self.assertIn("Aim right. Body still travelling toward our goal", options[0])
            self.assertIn(f"{key}=turn", options[0])
            self.assertNotEqual(options[0], options[1])
        self.assertIsNone(offer(carrier(-.04, .008), "h"))
        self.assertIsNone(offer(carrier(-.04, -.008), "p"))

    def test_split_is_resolved_by_the_requested_hosted_protocol(self):
        state = carrier(-.04, -.008)
        seen = []
        def choose(messages):
            seen.append(messages[0]["content"])
            return ("9", "s", "9")[len(seen)-1]
        self.assertEqual(choose_kick(state, "s", choose), ("s", ["9", "s"]))
        seen.clear()
        self.assertEqual(choose_kick(state, "s", choose, True), ("9", ["9", "s"]))
        self.assertTrue(seen[-1].endswith(BALANCED_SUFFIX))


if __name__ == "__main__":
    unittest.main()
