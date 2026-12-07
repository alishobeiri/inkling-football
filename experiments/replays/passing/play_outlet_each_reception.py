"""Test whether an onside forward outlet should be considered once per carrier spell."""
from collections import Counter
import shutil

from audit_pre_receipt_motion import SOURCE
from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import LEDGER
from match_store import load_match, save
from play_crowded_warning import read
from play_reception_pace import OUT as PACE
from play_two_goal_outlet_guard import OUT as GUARDED
from qualify_full_time_pass_value import OUT as OLD, compare, play
from qualify_inkling import ROOT, file_hash

OUT=LEDGER/"forward-outlet-on-reception"


def prepare():
    profile=OUT/"player";profile.mkdir(parents=True,exist_ok=True)
    previous=GUARDED/"player";fs=read(previous/"features.json")
    fs["lead_contact"]["forward_pass_value"]["per_reception"]=True
    frozen_json(profile/"features.json",fs)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (profile/name).exists():shutil.copyfile(previous/name,profile/name)
        assert file_hash(previous/name)==file_hash(profile/name)
    cohorts=dict(screen=read(OLD/"design.json")["cohorts"]["screen"],confirmation=read(PACE/"design.json")["groups"]["screen"])
    assert len(set(sum(cohorts["screen"]+cohorts["confirmation"],[])))==80
    frozen_json(OUT/"design.json",dict(cohorts=cohorts,profile=file_hash(profile/"features.json"),
        implementation=file_hash(ROOT/"forward_pass_value.py"),method=
        "Keep the same coached, guarded forward passing option. Present it at the first qualified moment of a carrier spell, including after either side has scored and late in the game. Keep identical geometry, onside, available-space and two-goal safeguards. Use forty archival hard fixtures where the incumbent and guarded scores are known. Compare the new team with both. Require the existing win, clean-win, goals-against and goal-difference gate against the incumbent, plus at least as many clean wins and no more concessions than the earlier guarded team. If it passes, test against the incumbent on the independent forty newly drawn for the pace experiment. Any successful variant still needs a further wholly prospective forty for promotion."))
    return profile,cohorts


def phases(stage):
    counts=Counter()
    for p in OUT.glob(stage+"-*/value/match-*.json"):
        g=load_match(p);last=None
        for row in g["decisions"]:
            s=row["state"]
            if last and (s["score"]!=last[1] or s["mode"]!="normal" or s["possession"] not in ([-1,-1],[0,last[0]])):
                last=None
            if row.get("forward_pass_value"):
                assert last is None
                last=(s["active"],s["score"])
                score=s["score"];name="after_conceding" if score[1] else "clean"
                counts[name+"_offers"]+=1;counts[name+"_passes"]+=row["reply"]=="h"
                if s["steps_left"]<300:counts["last_tenth_offers"]+=1
    return counts


def main():
    profile,groups=prepare()
    for stage,batches in groups.items():
        if stage=="screen":
            play(stage,"value",profile,batches,OUT)
            good=compare(stage,batches,OUT,OLD)
            old=read(GUARDED/"screen.json")["totals"]["value"];new=read(OUT/"screen.json")["totals"]["value"]
            good=good and new["clean_wins"]>=old["clean_wins"] and new["goals_against"]<=old["goals_against"]
        else:
            play(stage,"value",profile,batches,OUT)
            for j,seeds in enumerate(batches,1):
                folder=PACE/f"screen-{j}"/"current"
                assert file_hash(folder/"features.json")==file_hash(SOURCE/"player/features.json")
                assert sorted(r["seed"] for r in read(folder/"verified-decisions.json") if r["verified_decisions"]==3001)==seeds
            good=compare(stage,batches,OUT,PACE,baseline_stage="screen")
        use=phases(stage);save(OUT/(stage+"-usage.json"),use);print(stage,use,good,flush=True)
        if not good:break
    save(OUT/"assessment.json",dict(next_fresh_trial=stage=="confirmation" and good,
                                   last_stage=stage,passed=bool(good)))


if __name__=="__main__":main()
