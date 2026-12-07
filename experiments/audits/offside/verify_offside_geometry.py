"""Exercise boundary cases in the same receiver-margin calculation the player uses."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from onside_passing import margin
from moving_offside import projection
from match_store import save

def position(ball,run,opp,run_speed=0,active=None):
    return dict(ball=[ball,0,0],ours=[[ball,0],[run,0]],theirs=[[x,0] for x in opp],
                theirs_active=active if active else [True]*len(opp),active=0,
                ours_direction=[[0,0],[run_speed,0]],theirs_direction=[[0,0] for _ in opp])
def run():
    cases=[
        ("Runner in our half, opponents pushed beyond halfway",position(-.7,-.1,[-.3,-.4,-.5]),False),
        ("Level with halfway",position(-.1,0,[-.3,-.4]),False),
        ("Level with second-last opponent",position(.2,.55,[.75,.55,.3]),False),
        ("Beyond the second-last opponent but level with the ball",position(.7,.7,[.75,.55,.3]),False),
        ("Behind a ball played across goal",position(.85,.8,[.65,.58,.4]),False),
        ("A field player is deeper than the goalkeeper",position(.2,.72,[.55,.87,.67]),True),
        ("An inactive opponent does not set the line",position(.3,.7,[.92,.85,.6],active=[False,True,True]),True),
        ("Beyond both ball and second-last opponent in their half",position(.4,.72,[.95,.68,.5]),True)]
    result=[]
    for label,s,expected in cases:
        m=margin(s,1);assert (m>0)==expected
        result.append(dict(case=label,offside_position=m>0,signed_margin_m=round(m,2)))
    at_kick=position(.35,.49,[.94,.50,.35],.012)
    assert margin(at_kick,1)<0 and projection(at_kick,1,3)>0
    result.append(dict(case="Onside at contact, then runs past the defenders before reception",offside_position=False,
                       contact_margin_m=round(margin(at_kick,1),2),three_ticks_later_margin_m=round(projection(at_kick,1,3),2)))
    save(ROOT/"runs/hard-development/offside-attempt-risk/rule-checks.json",result)
    print(len(result),"checks passed")
if __name__=="__main__":run()
