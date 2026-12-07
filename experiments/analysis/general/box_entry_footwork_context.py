"""Describe one defender's movement options in a common frame on either side of the pitch."""
from math import dist

from hard_box_cover_evals import lane_cover
from keeper_support import open_square_pass
from mirrored_scout import REFLECT
from passing_targets import held_key
from phase_controls import keys_for
from replay_defensive_footwork_at_box_entry import buttons
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import M, metres


SYSTEM = ("You control the outfielder @ as an opponent approaches our box. Keep the clean sheet and recover "
          "possession. The left goal line is at depth 0 m. Width 0 m is the centre; positive width is the "
          "carrier's side of the pitch. Depth and width are shown now and after 0.4 s at current speed. "
          "Choose one listed input for this tick. A movement stays held until changed. Sprint persists until "
          "released. A slide commits @ to the tackle." + MENU_SUFFIX)
NAMES = keys_for(True,True,True)
LABELS = {"4":"toward our goal line","6":"upfield","8":"across toward decreasing width",
          "2":"across toward increasing width","7":"goalward and decreasing width","1":"goalward and increasing width",
          "9":"upfield and decreasing width","3":"upfield and increasing width","5":"keep held controls",
          "r":"sprint","R":"release sprint","x":"release direction","t":"slide","D":"release dribble"}


def menu(s, usual):
    n,carrier = s["active"],s["possession"][1]
    sign = -1 if s["theirs"][carrier][1]<0 else 1
    def canonical(k):
        return REFLECT.get(k,k) if sign==-1 else k
    def coord(p):
        width = round(sign*p[1],1) or 0.
        return f"({M+p[0]:.1f}, {width:+.1f})"
    def motion(team,j):
        return coord(metres(s[team][j]))+" to "+coord(projected(s,team,j,4))
    future = projected(s,"theirs",carrier,4)
    helps = [j for j,on in enumerate(s["ours_active"]) if on and j not in (0,n)]
    helper = min(helps,key=lambda j:dist(future,projected(s,"ours",j,4))) if helps else None
    assist = f"Helper #{helper} {motion('ours',helper)}. " if helper is not None else ""
    held = canonical(held_key(s))
    mapping = {canonical(k) if canonical(k) in LABELS else "p":k for k in buttons(s,usual)}
    baseline = next(code for code,k in mapping.items() if k==usual)
    prefix = (f"Their #{carrier} {motion('theirs',carrier)}. @ #{n} {motion('ours',n)}. {assist}"
              f"Keeper {coord(metres(s['ours'][0]))}. Shot lane covered by {lane_cover(s,carrier)}. "
              f"{'An open square pass' if open_square_pass(s) else 'No clear square pass'} is visible. "
              f"Direction held {held or 'none'}, sprint {'on' if 'sprint' in s['sticky'] else 'off'}. "
              f"Previous policy chose {baseline}. ")
    desc = dict(LABELS,p="continue "+NAMES[usual].replace("_"," "))
    return prefix+" | ".join(code+"="+desc[code] for code in sorted(mapping)),mapping
