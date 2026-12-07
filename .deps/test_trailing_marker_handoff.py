import unittest

from hand_off_the_runner_from_the_wrong_side import menu
from shot_preparation import M
from tactical_context import Y_SCALE


def point(x,y):
    return [x/M,y/(M*Y_SCALE)]


def pitch(actor, other):
    return dict(active=1,possession=[1,1],ours=[point(-52,0),point(*actor),point(*other)],
                theirs=[point(49,0),point(-37,18)],ours_active=[True]*3,
                ours_direction=[[0,0]]*3,theirs_direction=[[0,0]]*2)


class TrailingMarkerHandoff(unittest.TestCase):
    def test_diagonal_route_to_goal(self):
        # @ is further left than the runner, but the extra width puts @ behind on the diagonal to goal.
        self.assertIn("w=hand #1",menu(pitch((-38,20),(-44,10)),"4"))
        self.assertIsNone(menu(pitch((-36,16),(-44,10)),"4"))

    def test_originally_nearest_active_outfielder(self):
        s=pitch((-34,21),(-36,19))
        self.assertIsNone(menu(s,"4"))
        s["ours_active"][2]=False
        self.assertIsNone(menu(s,"4"))

    def test_no_second_switch_or_goalkeeper_handoff(self):
        s=pitch((-38,20),(-44,10))
        self.assertIsNone(menu(s,"w"))
        s["active"]=0
        self.assertIsNone(menu(s,"4"))


if __name__=="__main__":
    unittest.main()
