"""Give Inkling feedback about its last teammate press and keep normal play available."""
from demonstration_scout import messages as normal_play


def messages(game,index):
    rows=game["decisions"]
    row=rows[index];s=row["state"]
    if "team_pressure" not in s["sticky"]:
        return None
    start=next((r["frame"] for r in reversed(rows[max(0,index-90):index]) if r["reply"]=="b"),None)
    age=row["frame"]-start if start is not None else 90+row["frame"]%8
    ended=s["mode"]!="normal" or s["possession"][0]==0 or age>=12
    if not ended:
        return None
    ordinary=normal_play(game,index)
    # Even a declined release cue must allow the player to keep moving, passing and shooting.
    # Reoffer the release occasionally until we observe that the native button is actually off.
    if age>=13 and (age-12)%8!=0:
        return ordinary
    if age<12 and age%3!=0:
        return ordinary
    suggested=ordinary[-1]["content"].split("preference is ",1)[1].split(". Alternative",1)[0]
    phase="We have regained the ball" if s["possession"][0]==0 else "There is a restart" if s["mode"]!="normal" else "The press timer expired"
    feedback="The previous opportunity passed with pressure still ON. " if age>12 else ""
    text=(f"{feedback}{phase}. The teammate's job is over. TEAM PRESSURE is still ON. "
          f"B=turn team pressure OFF now | {suggested} and leave team pressure ON.")
    return [{"role":"system","content":game["features"]["timed_press_release"]["system"]},
            {"role":"user","content":text}]
