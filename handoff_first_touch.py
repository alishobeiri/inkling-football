"""Switch to the nearest presser and play the next touch with directional controls."""
from closest_presser import BACK, geometry, handoff, recent_switches
from passing_targets import held_key
from player_context import ROLES
from tactical_context import direction, xy


GUIDE=("Hand pressure to the nearest teammate before a fullback chases across the pitch. "
       "Switch when a nearby teammate can take over. Recheck which shirt is yours. With that "
       "player, run toward the carrier's next touch if covered, or delay if you are the last "
       "defender. Use one direction at a time and read the pitch again after each action.")


def messages(game,index):
    rows=game["decisions"];s=rows[index]["state"];f=geometry(s)
    if f is None:
        return None
    recent=recent_switches(rows,index,s)
    active=f["active"];other=f["other"]
    cue=None
    if recent and f["closest"]==active and index and rows[index-1].get("reply")=="w":
        # Lead the carrier by two ticks; allow the next tactical decision to
        # change course immediately using the original nineteen action keys.
        mx,my=xy(s["ours"][active]);vx,vy=xy(s["ours_direction"][active])
        bx,by=f["carrier"];ux,uy=xy(s["theirs_direction"][s["possession"][1]])
        close=direction((bx+2*ux,by+2*uy),(mx+vx,my+vy))
        cover=f["cover"]
        if close!=cover:
            help_text="A teammate covers behind." if f["support"] else "The lane behind you is open."
            cue=f"@ #{active} is closest to the carrier. {help_text} {close}=meet their next touch | {cover}=cover goal-side"
    elif f["gap"][other]<=7 and (f["role"] in BACK or recent) and handoff(f):
        if active in recent or len(recent)>=2:
            return None
        target=f"#{other} {ROLES[s['ours_roles'][other]]}"
        ready="is closest" if f["closest"]==other else "is closing on the next touch"
        choices=[f"w=request a switch for {target} to press",f"{f['cover']}=cover our {'flank' if f['flank'] else 'inside lane'}"]
        if held_key(s) and f["cover"]!="x":
            choices.append("x=release current movement")
        cue=f"@ is #{active} {ROLES[f['role']]}. {target} {ready}. "+" | ".join(choices)
    if cue is None:
        return None
    return [dict(role="system",content=game["features"]["closest_presser"]["system"]),
            dict(role="user",content=cue)]
