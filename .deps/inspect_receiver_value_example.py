"""Export the two short-pass choices and verify their score against the native branches."""
import json
from match_store import load_match, save
from player_context import ROLES
from player_pass_value import area
from score_expected_receiver_returns import OUT, averaged, probabilities, read_case
from short_pass_projection import projected
from test_pass_value_by_receiver import fixtures, NEW, OUT as TABLE


def main():
    seed=17661
    path=next(p for p in fixtures(NEW) if p.stem==f"match-{seed}")
    [record]=json.loads((TABLE/NEW/f"seed-{seed}.json").read_text())["records"]
    game=load_match(path)
    s=game["decisions"][record["tick"]]["state"]
    model=json.loads((OUT/"model.json").read_text())
    cases=read_case((NEW,path))
    options=cases["opts"]
    p=probabilities(options,model["completion"],model["interception_after_failed_target"])
    ranking=[]
    for i in (0,3):
        target=record["arms"][i]
        o=options[i]
        assert target["kick"]=="p"
        n=target["shirt"]
        sx,sy=projected(s,"ours",n,6)
        values=[averaged(model["receipt_cells"],o["cells"]),
                *[averaged(model["other_returns"],[c,c+"/"+o["origin"]]) for c in ("intercept","other")]]
        ranking.append(dict(shirt=n,role=ROLES[s["ours_roles"][n]],location=area((sx,sy)),aim=target["aim"],
            named_receipt=float(p[i,0]),direct_interception=float(p[i,1]),net_goals=float(p[i]@values),
            observed_result=o["category"],observed_goals=o["thirty"]))
    ref=ranking[0]["net_goals"]
    for r in ranking:
        r["net_per_100_over_nearest"]=round(100*(r["net_goals"]-ref),2)
    ranking.sort(key=lambda r:-r["net_goals"])
    save(OUT/"example.json",dict(seed=seed,frame=record["tick"],controlled=s["active"],ranked_short_passes=ranking))
    print(ranking,flush=True)


if __name__=="__main__":
    main()
