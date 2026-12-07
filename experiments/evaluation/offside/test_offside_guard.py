"""Exercise Law 11 boundaries and the actual displayed-key sampler."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offside_guard import SYSTEM, briefing, can_deliver, risky
from phase_controls import keys_for, options
from sampling_protocol import displayed_keys

def state():
    return dict(active=1, ours=[[-.9,0],[.4,0],[.7,0],[.3,.15]], ours_direction=[[0,0] for _ in range(4)],
                ours_active=[True]*4, theirs=[[.85,.08],[.7,-.2],[.65,.24]], theirs_active=[True]*3,
                theirs_direction=[[0,0] for _ in range(3)], sticky=["right"], mode="normal", possession=[0,1],
                ball=[.4,0,.11], steps_left=100)

def cue(s):
    game={"features":{"offside_guard":{"system":SYSTEM}}, "decisions":[{"state":s}]}
    return briefing(game, 0, [{"content":"p=short pass | l=long pass | h=high pass | s=shoot"}])

if __name__ == "__main__":
    s=state()
    assert not risky(s,2,"p") and cue(s) is None  # level with the second-last opponent
    s["ours"][2][0]+=.001
    c=cue(s)
    assert c and "s" in c[2] and set("plh").isdisjoint(c[2])
    assert set(displayed_keys(c[0],keys_for(*options({}))))==set(c[2])
    s["ball"][0]=s["ours"][2][0]
    assert not risky(s,2,"p")  # level with the ball
    s["ball"][0]+=.001
    assert not risky(s,2,"h")  # a cutback can reach a runner behind the ball
    s=state();s["ours"][2][0]=.694;s["ours_direction"][2]=[.004,0]
    assert risky(s,2,"p")  # run crosses the line during the kick
    s["theirs_direction"][1]=[.004,0]
    assert not risky(s,2,"p")  # line moves with the runner
    s=state();s["ours"][2][0]=.705;s["theirs_active"][0]=False
    assert risky(s,2,"h")
    s["theirs_active"][2]=False
    assert not can_deliver(s)
    s=state();s["ours"][2][0]=0;s["theirs"]=[[-.1,0],[-.2,0],[-.3,0]];s["ball"][0]=-.2
    assert not risky(s,2,"p")  # halfway belongs to our half
    s=state();s["ours"][2][0]=.72
    for mode in ("corner","throw_in","goal_kick","kickoff","penalty"):
        s["mode"]=mode
        assert cue(s) is None
    s["mode"]="free_kick"
    assert cue(s)
    s["mode"]="normal";s["sticky"]=[]
    assert cue(s) and "aim" in cue(s)[0]
    print("Offside geometry, restart, moving line and decoder checks passed.")
