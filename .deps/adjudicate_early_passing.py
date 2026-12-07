"""Check conflicting early passing results on a separate cohort untouched by the pass policy."""
from concurrent.futures import ThreadPoolExecutor
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from match_analysis import score_totals
from match_store import load_match,save
from measure_early_outlet_coverage import OUT as ARCH
from play_closing_motion import OUT as MOTION
from play_early_ground_outlet import OUT as MAIN
from play_crowded_warning import read
from test_carrier_only_contact import fixture_group
OUT=MAIN/"independent-check"
def main():
    OUT.mkdir(exist_ok=True)
    source=read(MOTION/"design.json");gs=source["cohorts"]["screen"];initial=read(MAIN/"screen.json")
    assert not initial["passed"] and (ARCH/"result.json").is_file()
    assert {r["seed"] for r in initial["pairs"]}.isdisjoint(set(sum(gs,[])))
    frozen_json(OUT/"design.json",dict(groups=gs,profile=read(MAIN/"design.json")["profiles"][1],
        reason="The seven affected matches in the initial forty produced three extra goals against, whereas the 180 archived games showed seven fewer. Check the same unmodified pass context on the separate forty closing-motion opponents. They have complete known incumbent games but no early-pass trajectory or training use. Report this cohort and pooled totals over all eighty distinct recent opponents. Keep the original failed promotion gate; this adjudication alone does not select the policy."))
    with ThreadPoolExecutor(2) as pool:list(pool.map(fixture_group,[(MAIN/"player",OUT/f"group-{j}"/"early_pass",ss) for j,ss in enumerate(gs,1)]))
    pairs=[];changes=0
    for j,seeds in enumerate(gs,1):
        for seed in seeds:
            p=MOTION/f"screen-{j}"/"current"/f"match-{seed}.json";q=OUT/f"group-{j}"/"early_pass"/p.name
            assert any(r["seed"]==seed and r["verified_decisions"]==3001 for r in read(p.parent/"verified-decisions.json"))
            a,b=load_match(p),load_match(q)
            for old,new in zip(a["decisions"],b["decisions"],strict=True):
                assert old["state"]==new["state"]
                if old["reply"]!=new["reply"]:
                    assert new["early_ground_outlet"]["original"]==old["reply"]=="6" and new["reply"]=="p"
                    changes+=1;break
            else:assert a["score"]==b["score"]
            pairs.append(dict(seed=seed,current=a["score"],early_pass=b["score"]))
    def score(rs):return {k:score_totals([r[k] for r in rs]) for k in ("current","early_pass")}
    latest=score(pairs);pooled=score(initial["pairs"]+pairs)
    result=dict(cohort=latest,pooled_recent=pooled,changed_games=changes,passed=bool(changes and qualifies(*latest.values())),pairs=pairs)
    frozen_json(OUT/"result.json",result);print(latest,pooled,changes,flush=True)
if __name__=="__main__":main()
