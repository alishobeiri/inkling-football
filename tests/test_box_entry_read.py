import unittest
from unittest.mock import patch

from box_entry_read import SYSTEM, opening, reconsider
from box_entry_scheme import reconsider as select_scheme
from match_store import discard_finished_timers
from phase_controls import prompt_keys
from player_context import messages_at
from sampling_protocol import displayed_keys
from test_pass_lane_defense import position


class BoxEntryReadTest(unittest.TestCase):
    def setUp(self):
        self.s = position()
        self.s["ball"] = [-.75,.08,.1]
        self.s["theirs"][1] = [-.75,.08]
        self.game = dict(view=12,decisions=[],features=dict(box_entry_read={},
                         defend_wide_delivery=dict(approach_model={"3":[[0.]*10,[0.]*10]})))

    def test_one_offer_on_first_entry_and_none_after_a_concession(self):
        approach = dict(self.s,ball=[-.65,.08,.1])
        memory = {}
        self.assertFalse(opening(memory,0,approach))
        self.assertTrue(opening(memory,1,self.s))
        self.assertFalse(opening(memory,2,self.s))
        self.assertFalse(opening(memory,60,dict(self.s,score=[1,1])))

    def test_comparison_reconstructs_native_button_and_discards_only_live_memory(self):
        self.game["decisions"].append(dict(state=dict(self.s,ball=[-.65,.08,.1])))
        self.assertEqual(reconsider(self.game,0,"4",self.fail),"4")
        self.game["decisions"].append(dict(state=self.s))
        seen = []
        def select(prompt):
            seen.append(prompt)
            return "7"
        with patch("box_entry_read.proposed",return_value="7"):
            self.assertEqual(reconsider(self.game,1,"4",select),"7")
        self.assertEqual(seen,[messages_at(self.game,1)])
        self.assertEqual(set(displayed_keys(seen[0][1]["content"],prompt_keys(SYSTEM))),{"4","7"})
        discard_finished_timers(self.game)
        self.assertNotIn("box_entry_read_memory",self.game)
        self.assertEqual(seen,[messages_at(self.game,1)])

    def test_scheme_commits_only_on_first_different_button(self):
        self.game["decisions"] = [dict(state=self.s) for _ in range(3)]
        for covered in (True,False):
            with self.subTest(covered=covered):
                self.game.pop("box_entry_read_memory",None)
                def compare(game,index,usual,choose):
                    game["decisions"][index]["box_entry_read"] = dict(original=usual,alternative="7")
                    return usual if index==0 else "7"
                with patch("box_entry_scheme.compare_movements",side_effect=compare) as ask:
                    self.assertEqual(select_scheme(self.game,0,"4",self.fail),"4")
                    self.assertNotIn("use_box_coach",self.game["box_entry_read_memory"])
                    with patch("box_entry_scheme.screened",return_value=covered):
                        self.assertEqual(select_scheme(self.game,1,"4",self.fail),"4" if covered else "7")
                    if covered:
                        self.assertEqual(self.game["decisions"][1]["box_entry_declined"]["answer"],"7")
                    with patch("box_entry_scheme.screened",side_effect=AssertionError("Scheme changed")):
                        self.assertEqual(select_scheme(self.game,2,"4",self.fail),"4" if covered else "7")
                    self.assertEqual(ask.call_count,2 if covered else 3)
