"""Use specialized Inkling coaching during specified, visible phases of a match."""
from math import hypot

from positional_context import report as direct_report
from set_piece_context import report as passing_report
from tactical_context import xy


def messages(game,index):
    config=game["features"]
    row=game["decisions"][index];s=row["state"]
    rules=config["specialist"]
    active=s["active"];team,owner=s["possession"]
    me=xy(s["ours"][active]);ball=xy(s["ball"])
    gap=hypot(ball[0]-me[0],ball[1]-me[1])
    use=False
    if s["mode"]=="normal":
        if team==0 and owner==active and s["ours_roles"][active]!=0:
            use=me[0]>rules.get("attack_from",1.1)
        elif team==1 and rules.get("defend"):
            use=rules["defend"]=="always" or (me[0]>ball[0]+.025 and gap>.08)
        elif team==-1 and rules.get("first_time"):
            use=me[0]>.65 and abs(me[1])<.26 and gap<.066
    if rules.get("only_when_needed") and s["score"][0]>s["score"][1]:
        use=False
    if use:
        observation=direct_report(s)
        system=rules["system"]
    else:
        observation=passing_report(s,config)
        system=game["system_prompt"]
    return [{"role":"system","content":system},{"role":"user","content":observation}]
