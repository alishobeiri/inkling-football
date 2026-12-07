import unittest
from unittest.mock import patch

from incoming_receiver_switch import incoming, offer
from phase_controls import prompt_keys
from sampling_protocol import displayed_keys
from incoming_receiver_switch import SHAPE, SYSTEM


class IncomingSwitchTests(unittest.TestCase):
    def setUp(self):
        self.current = dict(mode="normal", score=[1,1], possession=[-1,-1], active=1, ball=[-.3,0.,0.],
                            ball_direction=[-.04,0.,0.], ours_active=[True]*3,
                            ours=[[-.98,0.],[-.2,.1],[-.58,0.]], theirs=[[.99,0.],[-.6,0.],[-.2,0.]])
        self.previous = dict(self.current,possession=[1,2])
        self.pred = dict(index=12,probability=.74,eta=7.,target=[-32.,0.])

    def test_can_read_release_after_a_concession(self):
        with patch("incoming_receiver_switch.forecast",return_value=self.pred) as predictor:
            self.assertEqual(incoming(self.previous,self.current,{}),self.pred)
            predictor.assert_called_once_with(self.current,{"kicker":2},{})

    def test_do_not_repeat_for_every_loose_frame(self):
        with patch("incoming_receiver_switch.forecast") as predictor:
            self.assertIsNone(incoming(self.current,self.current,{}))
            predictor.assert_not_called()

    def test_game_selects_shirt_only_two_buttons_are_offered(self):
        for text in offer(self.current,"4",self.pred):
            for system in (SYSTEM,SHAPE):
                self.assertEqual(set(displayed_keys(text,prompt_keys(system))),{"4","w"})
            self.assertIn("Our #2",text)

    def test_keep_nearest_marker_and_preserve_other_requests(self):
        self.assertIsNone(offer(dict(self.current,active=2),"4",self.pred))
        self.assertIsNone(offer(self.current,"h",self.pred))

    def test_no_forecast_for_interception_or_same_passer(self):
        for index in (2,13):
            with patch("incoming_receiver_switch.forecast",return_value=dict(self.pred,index=index)):
                self.assertIsNone(incoming(self.previous,self.current,{}))


if __name__ == "__main__":
    unittest.main()
