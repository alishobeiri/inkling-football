"""Give both the shooter and likely short-pass recipient a comparable view of goal."""
from math import atan2,degrees,dist

from compare_clean_defenses import frozen_json
from hard_evals import DEVELOPMENT, verified_game
from hard_finishing_evals import PACK
from hard_replay_evals import pack, replace_observations
from pass_release_routes import route
from passing_targets import held_key
from qualify_unranked_defender_options import OUT as SOURCE
from short_pass_projection import projected
from shot_preparation import metres


def shooting_view(state,position,ticks):
    x,y=position
    dx=max(.1,54.4-x)
    line=dist(position,(54.4,0))
    if line<.1:
        return 'at the goal line'
    ux,uy=dx/line,-y/line
    opponents=[projected(state,'theirs',j,ticks) for j,on in enumerate(state['theirs_active']) if j and on]
    gaps=[abs((a-x)*uy-(b-y)*ux) for a,b in opponents if 0<(a-x)*ux+(b-y)*uy<line]
    lane=f'nearest shot blocker {min(gaps):.1f} m from centre line of shot' if gaps else 'no outfielder in front'
    width=degrees(atan2(3.66-y,dx)-atan2(-3.66-y,dx))
    return f'{line:.1f} m to goal, {width:.0f} degrees between posts, {lane}'


def describe(s,text,buttons):
    if 'p' not in buttons:
        return text
    h=held_key(s)
    outlet=route(s,h,'p')
    if not outlet:
        return text
    shirt=outlet['shirt']
    ball=metres(s['ball'])
    target=projected(s,'ours',shirt,4)
    arrival=2+min(20,dist(ball,target)/1.6)
    # Limit the velocity extrapolation to one second as movement can change over the flight.
    steps=min(10,arrival)
    receive=projected(s,'ours',shirt,steps)
    intro=(f"Compare the two shooting positions. @ now: {shooting_view(s,ball,0)}. "
           f"If the ground pass arrives at #{shirt} in about {arrival/10:.1f} s: "
           f"{shooting_view(s,receive,steps)}. ")
    return intro+text


def main():
    cards,_=pack(PACK)
    block={s:i for i,seeds in enumerate(DEVELOPMENT,1) for s in seeds}
    updated={}
    for c in cards:
        game=verified_game(SOURCE/f"screen-{block[c['seed']]}/current",c['seed'])
        state=game['decisions'][c['tick']]['state']
        updated[c['id']]=describe(state,c['observation'],c['buttons'])
    replace_observations(cards,updated)
    frozen_json(PACK/'receivers-next-shot.json',updated)
    print(sum(updated[c['id']]!=c['observation'] for c in cards),'updated receiver comparisons')


if __name__=='__main__':
    main()
