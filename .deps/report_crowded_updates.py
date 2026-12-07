"""Consolidate verified hard-match outcomes and the separate replay evidence for this iteration."""
import json

from fit_crowded_regain_warning import LEDGER,OUT
from confirm_spaced_clean_results import OUT as CONFIRM
from match_store import save
from match_analysis import score_totals
from play_compared_runs import OUT as RUNS
from play_crowded_warning import OUT as EARLY
from play_local_contact_option import OUT as LOCAL
from play_opening_contact_option import OUT as OPENING
from play_spaced_crowded_runs import OUT as SPACED
from plot_selected_contact_player import main as plot
from probe_incoming_receiver_policy import OUT as RECEIVER
from plot_spaced_series import main as matched_plot
from score_crowded_run_prompt import OUT as RANK
from test_spaced_random_seeds import OUT as RANDOM_CHECK


def read(path):return json.loads(path.read_text())


def main():
    studies={"early_warning":EARLY,"opening_width":OPENING,"local_width":LOCAL,"compared_runs":RUNS}
    if not read(RUNS/"decision.json")["promoted"]:studies["spaced_compared_runs"]=SPACED
    if (CONFIRM/"decision.json").exists():studies["spaced_independent"]=CONFIRM
    results={}
    for name,root in studies.items():
        src=root/"decision.json";decision=read(src)
        phases={}
        for phase in ("screen","repeat","first","second"):
            if decision.get(phase) is None:continue
            checked=read(root/(phase+".json"))
            assert checked["totals"]==decision[phase]
            phases[phase]=dict(matches=len(checked["scores"]["current"]),totals=checked["totals"],
                               changed_matches=checked["changed_matches"],passed=checked["passed"])
        results[name]=dict(phases=phases,promoted=decision["promoted"],source=str(src.relative_to(LEDGER)))
    plot([*studies.values(),RANDOM_CHECK,RANDOM_CHECK/"repeat-40"],OUT)
    matched_plot()
    selected=read(OUT/"selected-hard-results.json")
    receiver=read(RECEIVER/"development.json")
    switch=read(RECEIVER.parent/"switch-shirts/report.json")
    adapter=RANK/"return-trained-adapter"
    report=dict(player=selected["player"],hard_fixtures=selected["games"],hard_results=selected["totals"],
        matched_full_matches=results,matched_30s_wording=read(RANK/"wording-comparison.json"),
        receiver_coverage=read(OUT/"opponent-receivers/report.json"),early_marking=receiver,
        switch_replay=read(RECEIVER/"switch-replays.json")["counts"],
        switch_forecast=switch,adapter_test=read(adapter/"held-served.json"),adapter_weights=read(adapter/"local-weights.json"),
        active_defender_screen=read(RECEIVER.parent/"current-defender-screen/development.json"),
        clean_win_estimate=read(OUT/"clean-win-value/report.json"),
        pitch_adjustment=read(OUT/"clean-win-value/next-goal-adjustment/report.json"),
        graph="selected-hard-results.png",video="full-matches/two-goal-side-decisions.mp4")
    clock=SPACED/"endgame-clock"
    report["clock_to_full_time"]={phase:read(clock/(phase+".json")) for phase in ("discovery","repeat") if (clock/(phase+".json")).exists()}
    release=OUT/"pass-before-challenge"
    report["pass_release_accuracy"]={phase:read(release/(phase+".json")) for phase in ("first","second") if (release/(phase+".json")).exists()}
    report["pass_or_turn"]={phase:read(release/"kick-or-escape"/(phase+".json")) for phase in ("development","confirmation") if (release/"kick-or-escape"/(phase+".json")).exists()}
    report["short_ground_outlet"]={phase:read(release/"short-ground-outlet"/(phase+".json")) for phase in ("development","confirmation") if (release/"short-ground-outlet"/(phase+".json")).exists()}
    report["first_touch_outlet_angle"]={phase:read(release/"first-touch-outlet-angle"/(phase+".json")) for phase in ("development","confirmation") if (release/"first-touch-outlet-angle"/(phase+".json")).exists()}
    counter=OUT/"attacking-half-counter"
    if (counter/"report.json").exists():report["attacking_half_counter"]=read(counter/"report.json")
    report["midfield_cover"]={phase:read(counter/"midfield-cover"/(phase+".json")) for phase in ("development","confirmation") if (counter/"midfield-cover"/(phase+".json")).exists()}
    more=counter/"midfield-cover/larger-sample"
    report["midfield_cover_expanded"]={phase:read(more/(phase+".json")) for phase in ("extra-development","extra-confirmation") if (more/(phase+".json")).exists()}
    if (CONFIRM/"decision.json").exists():
        phases="first-second" if read(CONFIRM/"decision.json")["second"] else "first"
        report["fresh_possession_and_results"]=read(CONFIRM/("review-"+phases+".json"))
        report["fresh_physical_turnovers"]=read(CONFIRM/("physical-"+phases+".json"))["summary"]
        report["paired_graph"]=str((CONFIRM/"paired-hard-results.png").relative_to(OUT))
        film=CONFIRM/"first-b/warning/match-19704.mp4"
        if film.exists():report["full_hard_match"]=str(film.relative_to(OUT))
        clip=CONFIRM/"short-pass-after-challenge.mp4"
        if clip.exists():report["late_kick_video"]=str(clip.relative_to(OUT))
    if (RANDOM_CHECK/"result.json").exists():
        report["unused_random_seeds"]=read(RANDOM_CHECK/"result.json")
    if (RANDOM_CHECK/"comparison.json").exists():
        report["unused_random_pairs"]=read(RANDOM_CHECK/"comparison.json")
    if (RANDOM_CHECK/"goal-review.json").exists():
        report["unused_random_concessions"]=read(RANDOM_CHECK/"goal-review.json")
    if (RANDOM_CHECK/"repeat-40/result.json").exists():
        from review_spaced_results import paired_changes
        extra=read(RANDOM_CHECK/"repeat-40/result.json")
        report["additional_random_forty"]=extra
        first_random=read(RANDOM_CHECK/"comparison.json")["pairs"]
        scores={}
        for name,arm,col in (("prior","current",1),("spaced","warning",2)):
            matched=[s for phase in ("first","second") for s in read(CONFIRM/(phase+".json"))["scores"][arm]]
            scores[name]=matched+[r[col] for r in first_random]+extra["scores"][name]
            assert len(scores[name])==140
        a,b=[[dict(score=s) for s in ss] for ss in scores.values()]
        report["all_after_discovery"]=dict(matches_per_policy=140,totals={n:score_totals(ss) for n,ss in scores.items()},
            paired_wins=paired_changes(a,b,lambda s:int(s[0]>s[1])),
            paired_clean_wins=paired_changes(a,b,lambda s:int(s[0]>0 and not s[1])))
    save(OUT/"report.json",report)
    ledger=read(LEDGER/"selection.json")
    assert ledger["feature_sha256"]==selected["sha256"]
    ledger.update(verified_recent_fixture_series=str((OUT/"selected-hard-results.json").relative_to(LEDGER)),
                  latest_defensive_context_report=str((OUT/"report.json").relative_to(LEDGER)),
                  next_target="Measure whether the receiving player is already moving into the challenge before his first controlled touch. Compare pre-reception body position and motion against the opponent's next physical contact. Turning toward a support angle on the first controlled tick reduced three-second home losses by one but added a concession.")
    save(LEDGER/"selection.json",ledger)
    print(json.dumps(dict(player=selected["player"],games=selected["games"],totals=selected["totals"])),flush=True)


if __name__=="__main__":main()
