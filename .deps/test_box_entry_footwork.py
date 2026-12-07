import unittest

from box_entry_footwork_context import SYSTEM, menu
from forecast_shot_or_pass_before_box_entry import WINDOW, play_label, predict
from phase_controls import prompt_keys
from sampling_protocol import displayed_keys
from test_pass_lane_defense import position
from train_box_entry_footwork import utility


class BoxEntryFootworkTest(unittest.TestCase):
    def test_touchline_reflection_preserves_text_and_reverses_native_side(self):
        s=position()
        s["theirs"][1][1]=.01
        s["ball"][1]=.01
        mirrored=dict(s,sticky=["bottom"])
        for side in ("ours","theirs","ours_direction","theirs_direction"):
            mirrored[side]=[[x,-y] for x,y in s[side]]
        mirrored["ball"]=[s["ball"][0],-s["ball"][1],s["ball"][2]]
        text,original=menu(s,"7")
        reflected,reverse=menu(mirrored,"1")
        self.assertEqual(text,reflected)
        self.assertEqual(set(displayed_keys(text,prompt_keys(SYSTEM))),set(original))
        self.assertEqual(original["7"],"7")
        self.assertEqual(reverse["7"],"1")

    def test_extended_incumbent_action_remains_selectable(self):
        text,mapping=menu(position(),"w")
        self.assertIn("p=continue switch",text)
        self.assertEqual(mapping["p"],"w")
        self.assertEqual(len(mapping),len(set(mapping.values())))

    def test_a_second_opponent_ends_attribution_to_the_original_carrier(self):
        s=position()
        rows=[dict(state=s) for _ in range(WINDOW+1)]
        kick=dict(tick=5,team=1,shirt=1,action=8)
        self.assertEqual(play_label(rows,0,[kick],[5]),("shot",5))
        rows[3]=dict(state=dict(s,possession=[-1,-1]))
        self.assertEqual(play_label(rows,0,[kick],[5]),("shot",5))
        rows[4]=dict(state=dict(s,possession=[1,2]))
        self.assertEqual(play_label(rows,0,[kick],[5]),("other",None))

    def test_forecast_probabilities_and_undoubled_penalty_cost(self):
        model=dict(intercept=0,weights=[0],mean=[0],scale=[1])
        self.assertEqual(predict([0],dict(release=model,shot=model)),[.5,.25,.25])
        result=dict(scored=False,conceded=False,regain=None,penalty=True)
        self.assertEqual(utility(result),-.35)
        self.assertEqual(utility(dict(result,conceded=True)),-1.5)


if __name__=="__main__":
    unittest.main()
