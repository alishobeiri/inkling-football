import unittest

from hard_danger_receipt_evals import ARMS, metrics, openings, summarize
from hard_danger_receipt_pack import SYSTEM, observation
from phase_controls import prompt_keys
from sampling_protocol import displayed_keys, menu_orders


def obs(owner, *, score=(0, 0), mode="normal", x=-.8, y=0):
    return dict(possession=owner, mode=mode, score=list(score), ball=[x, y, 0], active=2)


class DangerReceiptTests(unittest.TestCase):
    def test_switch_of_receiver_survives_loose_ball_but_not_our_touch_or_restart(self):
        passer, receiver = obs([1, 7]), obs([1, 9])
        self.assertEqual(list(openings([passer, obs([-1, -1]), receiver])), [2])
        for middle in (obs([0, 2]), obs([-1, -1], mode="free_kick")):
            self.assertEqual(list(openings([passer, middle, receiver])), [])
        self.assertEqual(list(openings([passer, obs([-1, -1]), passer])), [])

    def test_receipt_must_be_central_and_clean_with_no_overlapping_windows(self):
        passer, receiver = obs([1, 8]), obs([1, 10])
        self.assertEqual(list(openings([passer, receiver] * 27)), [1, 51])
        self.assertEqual(list(openings([passer, obs([1, 10], y=.35)])), [])
        self.assertEqual(list(openings([passer, obs([1, 10], score=(2, 1))])), [])

    def test_stable_regain_requires_three_consecutive_open_ticks(self):
        start, our, loose = obs([1, 9]), obs([0, 3]), obs([-1, -1])
        future = [our, our, loose, our, our, our]
        self.assertEqual(metrics(start, future)["regain"], 6)
        future[2] = obs([-1, -1], mode="throw_in")
        self.assertIsNone(metrics(start, future)["regain"])

    def test_equal_goal_totals_can_hide_a_goal_saved_and_a_goal_introduced(self):
        events = []
        for baseline in (False, True):
            arms = {k:dict(regain=None, scored=False, conceded=baseline if k=="usual" else not baseline)
                    for k in ARMS}
            events.append(dict(arms=arms))
        count = summarize(events)["arms"]["controlled_press"]
        self.assertEqual((count["conceded"], count["goals_prevented"], count["goals_introduced"]), (1, 1, 1))

    def test_existing_switch_button_keeps_one_label_in_both_contexts(self):
        state = dict(obs([1, 1]), ours_active=[True]*3, ours=[[-.99,0],[-.8,0],[-.6,0]],
                     theirs=[[.95,0],[-.75,0]])
        for detailed in (True,False):
            text = observation(state, "w", detailed)
            self.assertEqual(set(displayed_keys(text,prompt_keys(SYSTEM))), {"w","b","c"})
            self.assertEqual(len(menu_orders(text,prompt_keys(SYSTEM))), 3)


if __name__ == "__main__":
    unittest.main()
