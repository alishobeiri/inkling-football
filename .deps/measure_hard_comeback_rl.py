"""Count the baseline deficits this policy could influence and the paired match outcomes."""
from collections import Counter
import json
from match_analysis import score_totals
from match_store import load_match,save
from summarize_hard_defense_rl import compare
from test_hard_comeback_rl import GROUPS,STUDY


def main():
    all_scores={"usual":[],"trained":[]};groups={};all_pairs=[]
    for name,seeds in GROUPS.items():
        scores={"usual":[],"trained":[]};pairs=[]
        for mode in scores:
            records=json.loads((STUDY/name/mode/"verified-decisions.json").read_text())
            assert {r["seed"] for r in records}==set(seeds)
        for seed in seeds:
            games={m:load_match(STUDY/name/m/f"match-{seed}.json") for m in scores}
            exposure=False;changed=False;first=None;recovered={}
            for m,g in games.items():
                scores[m].append(g["score"]);rows=g["decisions"];behind=False;levelled=False
                for r in rows+[dict(state=g["final_state"])]:
                    gf,ga=r["state"]["score"]
                    if behind and gf>=ga:levelled=True
                    behind=behind or gf<ga
                    if r.get("target_comparison",{}).get("hard_defense_rl"):
                        assert m=="trained" and gf<ga
                        exposure=True
                        if r["reply"]!=r["target_comparison"]["original"]:changed=True
                recovered[m]=dict(trailed=behind,levelled=levelled,avoided_loss=behind and g["score"][0]>=g["score"][1])
            for a,b in zip(games["usual"]["decisions"],games["trained"]["decisions"],strict=True):
                assert a["state"]==b["state"]
                if a["reply"]!=b["reply"]:
                    gf,ga=a["state"]["score"];assert gf<ga and b["target_comparison"].get("hard_defense_rl")
                    first=a["frame"];break
            assert recovered["usual"]["trailed"]==recovered["trained"]["trailed"]
            pairs.append(dict(seed=seed,exposure=exposure,changed=changed,first_change=first,comeback=recovered))
        groups[name]=dict(stats={m:score_totals(v) for m,v in scores.items()},paired=compare(scores,"usual"),matches=pairs)
        for m,sc in scores.items():all_scores[m].extend(sc)
        all_pairs.extend(pairs)
    comeback={m:dict(trailed=sum(r["comeback"][m]["trailed"] for r in all_pairs),
                     got_level=sum(r["comeback"][m]["levelled"] for r in all_pairs),
                     avoided_loss=sum(r["comeback"][m]["avoided_loss"] for r in all_pairs)) for m in all_scores}
    result=dict(stats={m:score_totals(v) for m,v in all_scores.items()},paired=compare(all_scores,"usual"),groups=groups,
                games_with_menu=sum(r["exposure"] for r in all_pairs),games_changed=sum(r["first_change"] is not None for r in all_pairs),comebacks=comeback)
    save(STUDY/"results.json",result)
    print(result["stats"],result["paired"],comeback,flush=True)


if __name__=="__main__":main()
