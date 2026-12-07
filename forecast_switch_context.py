"""Show the estimated destination of the next switch while Inkling is seeking midfield cover."""
from demonstration_scout import weights
from opponent_receiver import probabilities
from player_context import ROLES
from single_player_switch import messages as target_messages,switch_window
from switch_forecast import encode


def messages(game,index):
    base=target_messages(game,index)
    if base is None or "w=" not in base[-1]["content"]:
        return base
    fs=game["features"]
    cfg=fs["targeted_switch"];model=fs["switch_forecast"]
    rows=game["decisions"];s=rows[index]["state"]
    history=rows[max(0,index-cfg.get("memory_ticks",35)):index]
    dest,_,_=switch_window(s,history,cfg)
    x,m=encode(s,history[-12:])
    p=probabilities(x,m,weights(model["path"],model["sha256"]))
    next_player=int(p.argmax())
    if p[next_player]>=.80:
        shirt=f"#{next_player} {ROLES[s['ours_roles'][next_player]]}"
        report=f"Pressing w now likely leaves @ on {shirt}." if next_player==s["active"] else f"Pressing w now likely selects {shirt}."
    else:
        report="The next switch destination is uncertain."
    if p[dest]<.25:
        report+=" A switch is unlikely to reach the intended midfielder on this tick."
    return [base[0],dict(role="user",content=report+" "+base[-1]["content"])]
