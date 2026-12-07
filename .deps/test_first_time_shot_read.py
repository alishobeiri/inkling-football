import unittest

from read_a_possible_first_time_shot import opening


def pitch(**changes):
    defaults = dict(mode="normal", score=[0,0], possession=[-1,-1], active=1,
                    ball=[-.72,0,.2], ball_direction=[-.01,0,0],
                    ours=[[-.98,0],[-.55,0]], ours_direction=[[0,0],[0,0]], ours_active=[1,1],
                    theirs=[[.98,0],[-.74,0]], theirs_direction=[[0,0],[0,0]], theirs_active=[1,1])
    return {**defaults,**changes}


class FirstTimeShotRead(unittest.TestCase):
    def test_receiving_opponent_and_cooldown(self):
        memory = {}
        offer = opening(memory,5,pitch())
        self.assertEqual((offer["receiver"],offer["steps"]),(1,2))
        self.assertIsNone(opening(memory,6,pitch()))
        opening(memory,7,pitch(possession=[0,1]))
        self.assertIsNone(opening(memory,8,pitch()))
        self.assertIsNotNone(opening(memory,35,pitch()))

    def test_exclude_recent_kicker_and_unreachable_or_unplayable_ball(self):
        memory = {}
        opening(memory,1,pitch(possession=[1,1]))
        self.assertIsNone(opening(memory,2,pitch()))
        self.assertIsNotNone(opening(memory,5,pitch()))
        self.assertIsNone(opening({},0,pitch(ball=[-.72,0,3.1],ball_direction=[-.01,0,.2])))
        self.assertIsNone(opening({},0,pitch(ball_direction=[0,0,0])))
        self.assertIsNone(opening({},0,pitch(theirs_active=[1,0])))

    def test_ignore_keeper_control_stoppages_and_lost_clean_sheets(self):
        self.assertIsNone(opening({},5,pitch(active=0)))
        self.assertIsNone(opening({},5,pitch(mode="goal_kick")))
        self.assertIsNone(opening({},5,pitch(score=[0,1])))


if __name__ == "__main__":
    unittest.main()
