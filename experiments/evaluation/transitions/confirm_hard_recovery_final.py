"""Give the leading clean-win contender one final independent block on the reserved hard seeds."""
from concurrent.futures import ThreadPoolExecutor

from coach_defensive_examples import wait_for
from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import LEDGER
from match_store import save
from play_crowded_warning import read
from play_hard_defensive_examples import OUT as INITIAL, assess, profile
from qualify_full_time_pass_value import play
from qualify_inkling import file_hash
from replicate_hard_recovery import OUT as REPEAT, successful, summarize
from report_hard_outlet_iteration import differences
from test_clean_sheet_recovery import OUT as GUARDED

OUT=INITIAL/"last-independent-eighty"


def main():
    OUT.mkdir(exist_ok=True)
    seeds=read(GUARDED/"design.json")["new"]
    design=OUT/"design.json"
    if not design.exists():
        assert not list(OUT.glob("*-*/*/match-*.json"))
        assert not list(GUARDED.glob("new-*/*/match-*.json"))
        frozen_json(design,dict(seeds=seeds,profile=file_hash(profile("factual")/"features.json"),
            method="A final prospective confirmation of the always-on factual prompt on eighty already reserved, unseen hard fixtures if the separate score-dependent prompt fails its development gate. The always-on prompt increased wins, clean wins and goal difference across the earlier 120 and had the highest win count among the two versions. The original two decisions stay on record. Require at least equal goals scored and wins, strictly fewer goals against and more clean wins independently on these eighty and across all two hundred. Finish all fixtures. End testing of these two frozen recovery prompts after this confirmation."))
    wait_for(GUARDED/"decision.json")
    if read(GUARDED/"decision.json")["new_80"] is not None:
        frozen_json(OUT/"decision.json",dict(tested=False,reason="Reserved seeds were used by the score-dependent player."))
        return
    assert read(REPEAT/"decision.json")["promoted"] is False
    cohorts={"new-a":seeds[:2],"new-b":seeds[2:]}
    with ThreadPoolExecutor(4) as pool:
        jobs=[pool.submit(play,g,arm,profile(arm),blocks,OUT) for g,blocks in cohorts.items() for arm in ("current","factual")]
        for j in jobs:
            j.result()
    new=[r for g,blocks in cohorts.items() for r in assess(g,"factual",blocks,OUT)["pairs"]]
    all_games=read(INITIAL/"first-factual.json")["pairs"]+read(REPEAT/"first-factual.json")["pairs"]+read(REPEAT/"second-factual.json")["pairs"]+new
    assert len(all_games)==len({r["seed"] for r in all_games})==200
    a,b=summarize(new),summarize(all_games)
    promoted=successful(a) and successful(b)
    def intervals(pairs):
        return differences([dict(current=r["current"],early_pass=r["candidate"]) for r in pairs])
    report=dict(tested=True,promoted=promoted,final_80=a,all_200=b,new_intervals=intervals(new),all_intervals=intervals(all_games))
    frozen_json(OUT/"decision.json",report)
    ledger=read(LEDGER/"selection.json")
    dest=profile("factual")
    assert LEDGER/ledger["player"] in (profile("current"),dest)
    if promoted:
        ledger.update(player=str(dest.relative_to(LEDGER)),prior_player=str(profile("current").relative_to(LEDGER)),
            feature_sha256=file_hash(dest/"features.json"),selected="Defensive recovery examples",
            reason="More clean wins and fewer conceded with at least equal wins and scoring on a final fresh eighty paired hard fixtures and the combined two hundred.",
            paired_report=str((OUT/"decision.json").relative_to(LEDGER)))
    ledger["latest_recovery_final_confirmation"]=str((OUT/"decision.json").relative_to(LEDGER))
    save(LEDGER/"selection.json",ledger)
    print(report,flush=True)


if __name__=="__main__":
    main()
