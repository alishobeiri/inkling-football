"""Replay a lead-preserving pass rule on both complete hard cohorts from the coaching study."""
from concurrent.futures import ThreadPoolExecutor
import shutil
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from match_analysis import score_totals
from play_coached_full_time_outlets import OUT as COACHED
from play_crowded_warning import read
from qualify_full_time_pass_value import OUT as BASELINE,compare,play
from qualify_inkling import file_hash
from review_two_goal_outlets import OUT as PROBE

OUT=PROBE/"full-match-replay"


def main():
    OUT.mkdir(exist_ok=True)
    base=COACHED/"player";profile=OUT/"player";profile.mkdir(exist_ok=True)
    fs=read(base/"features.json");fs["lead_contact"]["forward_pass_value"]["protect_two_goal_lead"]=True
    frozen_json(profile/"features.json",fs)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (profile/name).is_file():shutil.copyfile(base/name,profile/name)
        assert file_hash(profile/name)==file_hash(base/name)
    cohorts=read(COACHED/"design.json")["cohorts"]
    frozen_json(OUT/"design.json",dict(cohorts=cohorts,player=file_hash(profile/"features.json"),
        method="Test the previously fixed multi-goal lead and relative space rule in full matches with Inkling controlling every tick. The first forty include the motivating example. Outcomes of the ordinary and coached players were known on both groups when the full replay began. Compare the variant with both players on each identical seed. Require the original clean-win promotion criteria against the incumbent separately on both forties, and fewer conceded or more clean wins against the coaches across the eighty before a new prospective trial."))
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(play,stage,"value",profile,seeds,OUT) for stage,seeds in cohorts.items()]
        for job in jobs:job.result()
    pooled={k:[] for k in ("current","coached","guarded")};report={}
    for stage,seeds in cohorts.items():
        baseline=BASELINE if stage=="screen" else COACHED
        compare(stage,seeds,OUT,baseline)
        old=read(COACHED/(stage+".json"));new=read(OUT/(stage+".json"))
        assert [r["seed"] for r in old["pairs"]]==[r["seed"] for r in new["pairs"]]
        for a,b in zip(old["pairs"],new["pairs"],strict=True):
            assert a["current"]==b["current"]
            for name,score in (("current",a["current"]),("coached",a["value"]),("guarded",b["value"])):pooled[name].append(score)
        report[stage]=dict(current=old["totals"]["current"],coached=old["totals"]["value"],guarded=new["totals"]["value"],
                           passes=new["lofts"],passed=new["passed"])
    stats={k:score_totals(v) for k,v in pooled.items()}
    eligible=all(r["passed"] for r in report.values()) and qualifies(stats["coached"],stats["guarded"])
    frozen_json(OUT/"decision.json",dict(eligible_for_new_matches=bool(eligible),groups=report,pooled=stats))
    print(report,stats,eligible,flush=True)


if __name__=="__main__":main()
