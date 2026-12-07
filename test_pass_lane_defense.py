import unittest

from match_store import discard_finished_timers
from pass_lane_defense import reconsider, requests
from player_context import messages_at


def position():
    return dict(active=1, possession=[1,1], score=[0,0], mode="normal",
                ball=[-.65,0,.1],sticky=["top"],
                ours=[[-.98,0],[-.735,-.015],[-.63,.02],[-.86,.26]],
                theirs=[[.95,0],[-.65,0],[-.81,.12]],
                ours_active=[True]*4,theirs_active=[True]*3,
                ours_direction=[[0,0]]*4,theirs_direction=[[0,0]]*3)


class PassLaneDefenseTest(unittest.TestCase):
    def test_opposite_labels_must_agree_to_change_direction(self):
        for answers,key in [(("2","1"),"3"),(("2","2"),"8"),(("1","2"),"8")]:
            with self.subTest(answers=answers):
                game=dict(view=12,decisions=[dict(state=position())])
                actual=[]
                def vote(prompt):
                    answer=answers[len(actual)]
                    actual.append((prompt,answer))
                    return answer
                self.assertEqual(reconsider(game,0,"8",vote),key)
                event=game["decisions"][0]["cover_pass_behind_presser"]
                self.assertEqual(requests(event),actual)
                self.assertEqual(messages_at(game,0),actual[-1][0])
                with self.assertRaisesRegex(ValueError,"disagree"):
                    requests(dict(event,key="5"))

    def test_switching_control_ends_the_cover_run(self):
        game=dict(decisions=[dict(state=position())])
        votes=iter(["2","1"])
        reconsider(game,0,"8",lambda prompt:next(votes))
        self.assertIn("tracking",game["lane_cover_memory"])
        changed=dict(position(),active=2)
        game["decisions"].append(dict(state=changed))
        self.assertEqual(reconsider(game,1,"8",lambda _:self.fail("Old defender was still tracked")),"8")
        self.assertNotIn("tracking",game["lane_cover_memory"])
        self.assertNotIn("cover_pass_behind_presser",game["decisions"][-1])
        game["features"]={"cover_pass_behind_presser":{}}
        discard_finished_timers(game)
        self.assertNotIn("lane_cover_memory",game)
        self.assertIn("cover_pass_behind_presser",game["decisions"][0])


if __name__=="__main__":
    unittest.main()
