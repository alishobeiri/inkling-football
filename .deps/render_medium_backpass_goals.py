"""Render the seven goals against in the current 20-win medium qualification."""
import json
from render_conceded_reels import main
from test_contested_clearance import SOURCE,OLD
from match_store import load_match

if __name__=="__main__":
    directory=OLD/"concession-review"
    cases=json.loads((directory/"official-medium.json").read_text())
    calls={r["seed"]:{e["decision"] for e in r["offsides"] if e["awarded_to"]==1}
           for r in json.loads((directory/"medium-free-kick-calls.json").read_text())}
    for c in cases:
        if c["origin"]["kind"]!="free_kick":continue
        rows=load_match(SOURCE/f"match-{c['seed']}.json")["decisions"]
        j=c["origin"]["tick"]
        while j and rows[j-1]["state"]["mode"]=="free_kick":j-=1
        c["offside_restart"]=j-1 in calls[c["seed"]]
    outcome=json.loads((SOURCE/"result.json").read_text())
    report=dict(cases=cases,summary=dict(matches=len(outcome["scores"]),conceded=outcome["goals_against"]))
    main("all-seven",report,("Medium qualification",SOURCE),directory)
