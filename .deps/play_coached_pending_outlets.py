"""Try the coaches' wind-up read in whole hard matches against the same original and passing players."""
from collections import Counter
from time import monotonic,sleep
import shutil

from coach_pending_reception_outlets import OUT as COACH
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from match_analysis import score_totals
from match_store import load_match,save
from play_crowded_warning import read
from play_outlet_each_reception import OUT as PARENT
from qualify_full_time_pass_value import play
from qualify_inkling import file_hash
from sampling_protocol import MENU_SUFFIX
from validate_outlet_clean_wins import OUT as VALIDATION

OUT=COACH/"full-hard-matches"


def main():
    base=PARENT/"player";profile=OUT/"player";profile.mkdir(parents=True,exist_ok=True)
    assert read(COACH/"fresh.json")["passed"]
    fs=read(base/"features.json")
    fs["pending_outlet_context"]=dict(system="You control @, in our half. "+(COACH/"fable.txt").read_text().strip()+MENU_SUFFIX)
    frozen_json(profile/"features.json",fs)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (profile/name).exists():shutil.copyfile(base/name,profile/name)
        assert file_hash(profile/name)==file_hash(base/name)
    groups=read(VALIDATION/"design.json")["groups"]
    frozen_json(OUT/"design.json",dict(groups=groups,profile=file_hash(profile/"features.json"),method=
        "Astra and Fable saw archived outcomes only. On 32 separate hard-state branches their instruction changed 19 decisions, decreased both scored and conceded by one, and removed two five-second home turnovers. Compare whole hard matches using both other frozen players already being tested on the same independent seeds. Require the original clean-win or concessions criterion with no fewer wins or lower goal difference against both the per-reception player and original team on a first forty, then independently on the second forty."))
    reports={}
    for group,blocks in groups.items():
        play(group,"coached",profile,blocks,OUT)
        pairs=[];use=Counter()
        for j,seeds in enumerate(blocks,1):
            folder=VALIDATION/f"{group}-{j}"
            deadline=monotonic()+1200
            while not all((folder/a/"verified-decisions.json").is_file() for a in ("current","value")):
                if monotonic()>deadline:raise TimeoutError("Missing comparison match verification")
                sleep(3)
            for seed in seeds:
                f=f"match-{seed}.json"
                parent=load_match(folder/"value"/f);new=load_match(OUT/f"{group}-{j}"/"coached"/f)
                current=load_match(folder/"current"/f)
                for row in new["decisions"]:
                    if row.get("pending_outlet_context"):
                        use["offered"]+=1;use["aim"]+=row["reply"]=="6"
                for a,b in zip(parent["decisions"],new["decisions"],strict=True):
                    assert a["state"]==b["state"]
                    if a["reply"]!=b["reply"]:
                        assert b["pending_outlet_context"]["original"]==a["reply"]=="h" and b["reply"]=="6"
                        use["changed_games"]+=1;break
                else:assert parent["score"]==new["score"]
                pairs.append(dict(seed=seed,current=current["score"],parent=parent["score"],coached=new["score"]))
        totals={k:score_totals([r[k] for r in pairs]) for k in ("current","parent","coached")}
        good=bool(use["changed_games"] and all(qualifies(totals[k],totals["coached"]) for k in ("current","parent")))
        report=dict(pairs=pairs,totals=totals,use=use,passed=good)
        frozen_json(OUT/(group+".json"),report);reports[group]=totals
        print(group,totals,use,good,flush=True)
        if not good:break
    frozen_json(OUT/"decision.json",dict(eligible=group=="second" and good,results=reports))


if __name__=="__main__":main()
