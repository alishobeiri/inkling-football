"""Keep the earlier passing window available only while the team still needs a goal."""
from early_onside_pass import decide as attack
from protect_lead_pass import decide as usual

def decide(game,i,choose):
    score=game["decisions"][i]["state"]["score"]
    if score[0]<=score[1]:
        return attack(game,i,choose)
    fs=game["features"].copy()
    fs.pop("early_onside_pass")
    return usual(dict(game,features=fs),i,choose)
