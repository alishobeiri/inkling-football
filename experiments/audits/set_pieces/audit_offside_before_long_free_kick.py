"""Read the exact pass menu before offsides that awarded an opposing high free kick."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import re

from match_store import load_match,save
from offside_attempt import initial_request
from onside_passing import POWER
from pass_release_routes import route
from passing_targets import held_key,receivers,receiver_on_heading
from player_context import messages_at
from verify_restart_recipient import OUT,BASE,PARENT


def audit(path):
    native=json.loads((PARENT/"native-targets"/path.name).read_text())
    game=load_match(path);rows=game["decisions"];records=[]
    for e in native:
        w=e["offside"]
        if not w or "recent_button_tick" not in w:
            continue
        i=w["recent_button_tick"];s=rows[i]["state"];key=rows[i]["reply"]
        menu=messages_at(game,i)[1]["content"]
        who=w["offender"];head=held_key(s);nominal=None;adjusted=None
        if head:
            pitch=receivers(s,rows[i-1]["state"] if i else None)
            nominal=receiver_on_heading(*pitch,head,POWER[key])[0]
            r=route(s,head,key)
            if r:adjusted=r["shirt"]
        records.append(dict(seed=game["seed"],button_tick=i,contact_tick=w["source"]["tick"],offender=who,
            button=key,snapshot_margin=w["margin_at_recent_button"],contact_margin=w["beyond_line_m"],
            first_request=initial_request(rows,i),controlled=s["possession"]==[0,s["active"]],
            initial_target=w["targets"]["initial"] if w["targets"] else None,nominal=nominal,adjusted=adjusted,
            names_receiver=bool(re.search(r"#"+str(who)+r"\b",menu)),
            mentions_offside="offside" in menu.lower(),menu=menu))
    return records


if __name__=="__main__":
    paths=[p for stage in ("development","confirmation") for p in (BASE/stage/"danger_read").glob("match-*.json")]
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=[r for a in pool.map(audit,paths) for r in a]
    def counts(rows):
        return dict(buttons=len(rows),named=sum(r["names_receiver"] for r in rows),
            includes_offside=sum(r["mentions_offside"] for r in rows),first_request=sum(r["first_request"] for r in rows),
            predicted_by_heading=sum(r["nominal"]==r["offender"] for r in rows),
            predicted_by_route=sum(r["adjusted"]==r["offender"] for r in rows),
            native_initial_target_matches=sum(r["initial_target"]==r["offender"] for r in rows),
            actions=Counter(r["button"] for r in rows))
    off=[r for r in data if r["snapshot_margin"]>0]
    summary=dict(all_recent_buttons=counts(data),beyond_line=counts(off),beyond_line_first_requests=counts([r for r in off if r["first_request"]]))
    save(OUT/"offside-menu-audit.json",dict(summary=summary,cases=data))
    print(summary,flush=True)
