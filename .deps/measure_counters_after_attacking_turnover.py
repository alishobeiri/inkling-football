"""Measure opponent breakaways after an attacking-half giveaway, before a defensive regain."""
from concurrent.futures import ProcessPoolExecutor
from math import dist

from match_store import load_match,save
from shot_preparation import metres
from test_cover_behind_keeper import archives
from test_first_time_regain_outlet import OUT


def measure(path):
    g=load_match(path);rows=g["decisions"]+[dict(state=g["final_state"])]
    prior=last_home=None;records=[];current=None
    for i,r in enumerate(rows):
        s=r["state"];side,shirt=s["possession"]
        previous=rows[max(i-1,0)]["state"]
        stopped=s["mode"]!="normal" or s["score"]!=previous["score"]
        if current:
            if stopped or side==0 or i-current["start"]>=150:
                current["ticks"]=i-current["start"]
                current["conceded"]=s["score"][1]>previous["score"][1]
                records.append(current);current=None
            else:
                x,y=metres(s["ball"])
                current["box_entry"]=current["box_entry"] or (x< -37.9 and abs(y)<20.2)
        if stopped:
            prior=last_home=None
        elif side==0:
            last_home=i;prior=0
        elif side==1:
            if prior==0 and rows[last_home]["state"]["ball"][0]>0:
                bx,by=metres(s["ball"])
                # Measure numerical cover centrally, between the ball and our penalty spot.
                central={team:[j for j,(p,on) in enumerate(zip(s[team],s[team+"_active"])) if j and on
                               and (metres(p)[0]<bx or (team=="theirs" and j==shirt))
                               and abs(metres(p)[1])<17] for team in ("ours","theirs")}
                active=s["active"];v=metres(s["ours_direction"][active])
                current=dict(seed=g["seed"],start=i,last_home=last_home,box_entry=False,ball_x=bx,
                    ball_y=by,carrier=shirt,active=active,defenders=len(central["ours"]),runners=len(central["theirs"]),
                    moving_upfield=v[0]>.15,active_gap=dist(metres(s["ours"][active]),metres(s["ball"])))
            prior=1
    return records


def main():
    paths=list(archives())
    with ProcessPoolExecutor(max_workers=3) as pool:
        records=[r for b in pool.map(measure,paths) for r in b]
    groups={}
    for name,subset in (("all",records),("attacker parity or overload",[r for r in records if r["runners"]>=r["defenders"]]),
                        ("spare central defender",[r for r in records if r["runners"]<r["defenders"]])):
        groups[name]=dict(turnovers=len(subset),box_entries=sum(r["box_entry"] for r in subset),
                          goals_against=sum(r["conceded"] for r in subset))
    save(OUT/"attacking-turnover-counters.json",dict(matches=len(paths),counts=groups,
        goals=[r for r in records if r["conceded"]],method=
        "Last home-controlled ball was in the attacking half. Start at first opposition control in open play. Count "
        "the first entry into our penalty area and any goal against within fifteen seconds before a restart or "
        "regain. At turnover compare both teams' active outfielders within seventeen metres of either side of the "
        "pitch centre and closer to our goal line than the ball, including the carrier when central. "
        "End-of-match censored spells are excluded."))
    print(groups,flush=True)


if __name__=="__main__":
    main()
