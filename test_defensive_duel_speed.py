import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from defensive_duel_speed import reconsider, runtime
from match_store import digest, load_match, save, write_match
from player_context import messages_at


def duel(sticky):
    return dict(mode="normal", score=[0,0], active=1, possession=[1,1],
                ball=[-.78,.01,.1], ball_direction=[0,0,0], sticky=sticky,
                ours=[[-.98,0],[-.76,0],[-.72,.12]], ours_active=[True]*3, ours_direction=[[0,0]]*3,
                theirs=[[.98,0],[-.78,.01],[-.5,.2]], theirs_active=[True]*3, theirs_direction=[[0,0]]*3)


class DefensiveDuelSpeedTest(unittest.TestCase):
    def test_every_hosted_decision_can_be_reconstructed(self):
        game = dict(view=12, decisions=[dict(state=duel(["left","sprint"]))])
        prompts=[]
        def choose(prompt):
            prompts.append(prompt)
            return "R" if len(prompts)==1 else "r"
        self.assertEqual(reconsider(game,0,"4",choose),"R")
        self.assertEqual(messages_at(game,0),prompts[0])
        for tick in range(1,7):
            game["decisions"].append(dict(state=duel(["left"])))
            chosen = reconsider(game,tick,"4",choose)
            self.assertEqual(chosen, "r" if tick==6 else "4")
        self.assertEqual(len(prompts),2)
        self.assertEqual(messages_at(game,6),prompts[1])
        self.assertTrue(all("reassess_duel_speed" not in r for r in game["decisions"][1:6]))

    def test_keeping_sprint_does_not_schedule_a_followup(self):
        game = dict(view=12,decisions=[dict(state=duel(["left","sprint"]))])
        self.assertEqual(reconsider(game,0,"4",lambda m:"4"),"4")
        self.assertNotIn("speed_recheck",game)
        self.assertEqual(game["decisions"][0]["reassess_duel_speed"]["stage"],"release")

    def test_profile_pins_both_coaches_and_review_time(self):
        config = dict(coach=digest(Path(__file__).with_name("brake_before_the_shot.py").read_text()),
                      follow=digest(Path(__file__).with_name("reassess_speed_after_braking.py").read_text()),delay=6)
        self.assertIn("defensive_duel_speed",runtime(config))
        with self.assertRaisesRegex(ValueError,"frozen"):
            runtime(dict(config, delay=9))

    def test_replay_starts_without_full_time_timers(self):
        game=dict(system_prompt="test",features={"reassess_duel_speed":{}},decisions=[],
                  last_braking_duel=2900,speed_recheck=2906)
        with TemporaryDirectory() as root:
            path=Path(root)/"match.json"
            write_match(path,game)
            self.assertNotIn("speed_recheck",path.read_text())
            self.assertIn("speed_recheck",game)
            save(path,dict(storage_version=2,prompt_sha256=digest("test"),features=game["features"],decisions=[],
                           last_braking_duel=2900,speed_recheck=2906))
            restored=load_match(path)
            self.assertNotIn("speed_recheck",restored)
            self.assertNotIn("last_braking_duel",restored)


if __name__=="__main__":
    unittest.main()
