import unittest
from unittest.mock import patch

from press_after_the_verified_handover import reconsider


def row(active,sticky=(),carrier=(1,9)):
    return dict(reply="4",state=dict(active=active,sticky=list(sticky),possession=list(carrier),
        mode="normal",score=[0,0],ball=[-.7,0,0],ours=[[-.8,0]]*11))


class PostSwitchPressure(unittest.TestCase):
    def setUp(self):
        first=row(6)
        first["reply"]="w"
        self.game=dict(decisions=[first,row(5)],
                       trailing_handoffs=[dict(tick=0,key="w",original="4",previous=6)])

    @patch("press_after_the_verified_handover.switch",side_effect=lambda game,t,usual,choose:usual)
    @patch("press_after_the_verified_handover.menu",return_value=({"4":"usual","c":"press"},"4=continue | c=press"))
    def test_first_press_and_release_after_possession_changes(self,_menu,_switch):
        self.assertEqual(reconsider(self.game,1,"4",lambda prompt:"c"),"c")
        self.game["decisions"].extend([row(5,["pressure"]),row(5,["pressure"],(0,5))])
        self.assertEqual(reconsider(self.game,2,"4",lambda prompt:self.fail("Unexpected prompt")),"4")
        self.assertEqual(reconsider(self.game,3,"4",lambda prompt:"C"),"C")
        self.assertNotIn("post_switch_press",self.game)
        self.assertEqual([v["stage"] for v in self.game["post_switch_actions"]],["first","review"])

    @patch("press_after_the_verified_handover.switch",side_effect=lambda game,t,usual,choose:usual)
    def test_no_first_press_when_the_shirt_did_not_change(self,_switch):
        self.game["decisions"][1]=row(6)
        self.assertEqual(reconsider(self.game,1,"4",lambda prompt:self.fail("No switch occurred")),"4")
        self.assertNotIn("post_switch_actions",self.game)


if __name__=="__main__":
    unittest.main()
