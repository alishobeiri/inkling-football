import unittest
from unittest.mock import patch

from second_defender_read import TAG, reconsider, scheduled_read
from unranked_defender_options import reconsider as first_read


class SecondReadTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(interval=8, cooldown=80, second_read_after=16,
                        only_when_trailing_ball=True, system="Choose the defender movement")
        self.rows = [dict(state=dict(ours=[[0, 0]], active=0, ball=[-.5, 0])) for _ in range(190)]

    def test_lead_only_read_begins_after_scoring(self):
        cfg = dict(self.cfg, only_while_leading=True)
        game = dict(decisions=self.rows, features={TAG:cfg})
        with patch("unranked_defender_options.menu",return_value=None) as menu:
            for score in ([0,0],[0,1],[1,1]):
                self.rows[0]["state"]["score"]=score
                self.assertEqual(first_read(game,0,"1",None),"1")
            menu.assert_not_called()
            self.rows[0]["state"]["score"]=[1,0]
            self.assertEqual(first_read(game,0,"1",None),"1")
            menu.assert_called_once()

    def test_one_followup_keeps_original_schedule(self):
        self.rows[0][TAG] = {"votes": ["4", "4"]}
        self.assertEqual(scheduled_read(self.rows, 8, self.cfg), (False, 0))
        self.assertEqual(scheduled_read(self.rows, 15, self.cfg), (False, None))
        self.assertEqual(scheduled_read(self.rows, 16, self.cfg), (True, 0))
        self.rows[72][TAG] = {"followup_to": 0}
        self.assertEqual(scheduled_read(self.rows, 80, self.cfg), (True, None))
        self.rows[80][TAG] = {"votes": ["1", "4"]}
        self.assertEqual(scheduled_read(self.rows, 88, self.cfg), (False, 80))
        self.assertEqual(scheduled_read(self.rows, 96, self.cfg), (True, 80))
        self.rows[96][TAG] = {"followup_to": 80}
        self.assertEqual(scheduled_read(self.rows, 152, self.cfg), (False, None))
        self.assertEqual(scheduled_read(self.rows, 160, self.cfg), (True, None))

    def test_followup_waits_for_eligible_position_and_requires_agreement_to_change(self):
        self.rows[0][TAG] = {"votes": ["1", "1"]}
        game = dict(decisions=self.rows, features={TAG: self.cfg})
        offered = (["first", "reverse"], {"options": ["1", "4"]})
        with patch("second_defender_read.menu", side_effect=[None, offered, offered]):
            self.assertEqual(reconsider(game, 16, "1", lambda _: "4"), "1")
            self.assertEqual(reconsider(game, 24, "1", lambda _: "4"), "4")
            self.assertEqual(self.rows[24][TAG]["followup_to"], 0)
            self.assertEqual(reconsider(game, 40, "1", lambda _: "4"), "1")
            votes = iter(["4", "1"])
            self.assertEqual(reconsider(game, 80, "1", lambda _: next(votes)), "1")
            self.assertNotIn("followup_to", self.rows[80][TAG])


if __name__ == "__main__":
    unittest.main()
