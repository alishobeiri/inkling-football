"""Compare the current and earlier positions at the player's six-tick sprint review."""
from math import dist

from hard_box_cover_evals import lane_cover
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres


GUIDE = ("You control the outfielder marked @. Six ticks ago our team released sprint in a defensive duel. "
         "Use the change in distance and which player now has the ball. Decide if the held direction is useful "
         "for accelerating or if steering at controlled speed will protect the next touch. Sprint keeps the held "
         "direction. Choose one displayed button." + BALANCED_SUFFIX)


def location(s):
    n = s["active"]
    return dist(metres(s["ours"][n]),metres(s["ball"]))


def owner(s):
    side,shirt=s["possession"]
    return "loose" if side<0 else f'{"our" if side==0 else "their"} #{shirt}'


def menu(before, now, usual):
    n=now["active"]
    hold=held_key(now)
    gap=location(now)
    ball=metres(now["ball"])
    side,shirt=now["possession"]
    if side>=0:
        future_ball=projected(now,"ours" if side==0 else "theirs",shirt,4)
    else:
        velocity=metres(now["ball_direction"])
        future_ball=tuple(a+4*b for a,b in zip(ball,velocity))
    projected_gap=dist(projected(now,"ours",n,4),future_ball)
    cover=""
    if side==1:
        me=metres(now["ours"][n])
        rival=metres(now["theirs"][shirt])
        cover=(f'@ is {"goal-side" if me[0]<rival[0] else "upfield"} of their carrier. '
               f'Shooting lane cover: {lane_cover(now,shirt)}. ')
    return (f'At sprint release @ was #{before["active"]}, {location(before):.1f} m from the ball '
            f'({owner(before)}). Now @ is #{n}, {gap:.1f} m from the ball ({owner(now)}). '
            f'On current motion @ projects {projected_gap:.1f} m from the ball or carrier in 0.4 s. '
            +cover+f'{usual}=steer {KEY_TO_ACTION[usual].replace("_"," ")} at controlled speed | '
            f'r=accelerate on the held direction {KEY_TO_ACTION[hold].replace("_"," ")}')
