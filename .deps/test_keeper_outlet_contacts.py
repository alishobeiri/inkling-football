import unittest

from grade_keeper_outlets_before_contact import line_at_goal, physical_log, resolve, summarize
from shot_preparation import M


class KeeperOutletContacts(unittest.TestCase):
    def setUp(self):
        self.request = dict(tick=0, passer=4, predicted=1, keeper_line=0)
        self.states = [dict(mode="normal", score=[0,0]) for _ in range(51)]
        self.kick = ["P 2 200 0 4 4 1 0 0 0.3 7", "T 2 200 0 4 4 0"]

    def result(self, lines):
        contacts = physical_log(lines)
        return resolve(self.request,self.states,contacts,[t["tick"] for t in contacts])

    def test_target_and_contact_are_different_labels(self):
        r = self.result(self.kick+["T 5 500 1 3 2 1"])
        self.assertEqual(r["kick"]["target"],0)
        self.assertEqual(r["first_touch"]["team"],1)
        counts = summarize([dict(events=[r])])
        self.assertEqual(counts["correct"],0)
        self.assertEqual(counts["actual_keeper"],1)
        self.assertEqual(counts["rival_touched_first"],1)

    def test_goal_or_restart_ends_flight(self):
        self.states[6] = dict(mode="kickoff",score=[0,1])
        self.assertTrue(self.result(self.kick+["T 7 700 0 3 2 1"])["direct_goal"])
        self.assertFalse(self.result(self.kick+["T 5 500 0 4 2 1"])["direct_goal"])
        self.states[3] = dict(mode="throw_in",score=[0,0])
        self.assertFalse(self.result(self.kick)["direct_goal"])

    def test_reject_intervening_touch_or_different_deliberate_kick(self):
        self.assertIsNone(self.result(["T 1 100 1 2 2 1",*self.kick])["kick"])
        self.assertIsNone(self.result(["T 1 100 0 4 8 0",*self.kick])["kick"])

    def test_keeper_corridor_projects_beyond_recipient(self):
        self.assertEqual(line_at_goal((-M+20,2),(-M+2,.2)),0)
        self.assertIsNone(line_at_goal((-M+10,0),(-M+11,0)))
        self.assertIsNone(line_at_goal((-M+10,0),(-M-1,0)))


if __name__ == "__main__":
    unittest.main()
