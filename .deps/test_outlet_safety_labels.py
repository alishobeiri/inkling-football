import unittest

from fit_short_pass_interception_risk import summary
from grade_the_safety_of_observed_outlets import outcome
from shot_preparation import M


class OutletSafetyLabels(unittest.TestCase):
    def setUp(self):
        self.request=dict(tick=0,passer=4,kick=dict(tick=2),first_touch=dict(team=0,shirt=6))
        self.opening=dict(mode="normal",score=[0,0],ball=[-.6,0,0],possession=[0,4])
        self.states=[dict(self.opening) for _ in range(101)]

    def test_touch_and_progress_are_separate(self):
        self.states[5]=dict(self.opening,possession=[0,6],ball=[-.6+11/M,0,0])
        r=outcome(self.states,self.request)
        self.assertEqual((r["first"],r["advanced"],r["first_goal_10s"]),("teammate",True,[0,0]))
        self.states[4]=dict(self.opening,possession=[1,7])
        self.assertFalse(outcome(self.states,self.request)["advanced"])

    def test_only_first_goal_in_a_complete_window(self):
        self.states[60]=dict(self.opening,score=[0,1])
        self.states[85]=dict(self.opening,score=[1,1])
        self.assertEqual(outcome(self.states,self.request)["first_goal_10s"],[0,1])
        self.assertIsNone(outcome(self.states[:100],self.request)["first_goal_10s"])

    def test_auc_counts_ties(self):
        r=summary([dict(opponent=False),dict(opponent=True)],[[.4,.6,.1],[.4,.2,.9]])
        self.assertEqual([s["auc"] for s in r["scores"].values()],[.5,0,1])


if __name__=="__main__":
    unittest.main()
