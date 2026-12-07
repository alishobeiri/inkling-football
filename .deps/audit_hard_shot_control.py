"""Measure the controlled defender's position before opposing goals on the incumbent's hard matches."""
from collections import Counter
from math import dist

from audit_hard_final_pass import describe, meters
from match_store import load_match, save
from player_context import messages_at
from probe_pass_handoff import OUT, SOURCES


def main():
    counts = Counter()
    cases = []
    menus = Counter()
    for source in SOURCES:
        for path in sorted((OUT.parent/source/"development/hard/usual").glob("match-*.json")):
            g = load_match(path)
            rows = g["decisions"]
            counts["matches"] += 1
            for event in describe(g):
                counts["goals_conceded"] += 1
                if not event["spells"]:
                    continue
                last = event["spells"][-1]
                endpoint = last["last"]
                record = dict(seed=g["seed"],goal=event["tick"],last_opposing_touch=endpoint,observations=[])
                for lead in (20,12,6,0):
                    tick = max(0,endpoint-lead)
                    row = rows[tick]
                    s = row["state"]
                    carrier = s["possession"][1]
                    a = s["active"]
                    ball = meters(s["ball"])
                    me = meters(s["ours"][a])
                    cover = [(dist(meters(p),ball),j) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"]))
                             if j and on and meters(p)[0]<ball[0]]
                    text = messages_at(g,tick)[-1]["content"]
                    if lead == 0:
                        counts["traceable"] += 1
                        counts["controlled_goal_side"] += me[0]<ball[0]
                        counts["any_goal_side_outfielder_within_6m"] += bool(cover and min(cover)[0] <= 6)
                        counts["within_3m"] += dist(me,ball)<3
                    menus[text] += 1
                    record["observations"].append(dict(lead=lead,active=a,carrier=carrier,possession=s["possession"],
                            ball=ball,our_position=me,distance=round(dist(me,ball),2),goal_side=me[0]<ball[0],
                            nearest_goal_side=min(cover) if cover else None, key=row["reply"],prompt=text))
                cases.append(record)
    save(OUT/"conceded-positions.json",dict(summary=counts,cases=cases,common_contexts=menus.most_common(20)))
    print(counts,flush=True)


if __name__=="__main__":
    main()
