"""Test the coaches' revised short tactical paragraph from kickoff against hard opponents."""
from concurrent.futures import ThreadPoolExecutor
from random import Random
import shutil

from audit_pre_receipt_motion import SOURCE
from coach_from_final_pass_returns import OUT as COACH,menu_system
from compare_clean_defenses import frozen_json
from learn_forward_loft import OUT as LOFT
from play_crowded_warning import read
from qualify_full_time_pass_value import OUT as NUMERIC,compare,plan,play
from qualify_inkling import ROOT,file_hash

OUT=COACH/"full-hard-matches"/"separate-pass-history"


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    base=SOURCE/"player";profile=OUT/"player";profile.mkdir(exist_ok=True)
    source=read(base/"features.json");student=read(LOFT/"model.json")
    source["lead_contact"]["forward_pass_value"]=dict(presentation="coach",system=menu_system(),
        opportunity=student["chosen"],opportunity_cut=student["cut"])
    frozen_json(profile/"features.json",source)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (profile/name).exists():shutil.copyfile(base/name,profile/name)
        assert file_hash(profile/name)==file_hash(base/name)
    numeric=plan()
    if not (OUT/"design.json").is_file():
        used={int(p.stem[6:]) for p in (ROOT/"runs").rglob("match-*.json") if p.stem[6:].isdigit()}
        used.update(sum(numeric["confirmation"],[]))
        rng=Random("Independent hard opponents for the two final-score passing coaches")
        seeds=[]
        while len(seeds)<40:
            seed=rng.randrange(1000000,1900000000)
            if seed not in used and seed%2==len(seeds)%2:
                seeds.append(seed);used.add(seed)
        prior_design=OUT.parent/"design.json"
        cohorts=read(prior_design)["cohorts"] if prior_design.exists() else dict(screen=numeric["screen"],confirmation=[sorted(seeds[:20]),sorted(seeds[20:])])
        frozen_json(OUT/"design.json",dict(cohorts=cohorts,incumbent=file_hash(base/"features.json"),
            candidate=file_hash(profile/"features.json"),method="On the independent 25-opening replication, Fable and Astra's final-score revision added four goals for, removed three goals against, and added two clean wins while losing one win versus the previous instruction. Keep that original replay criterion failed. Test the separate question of the complete match on the same 40 recent hard fixtures as the numeric study using the verified baseline. Scores of those baselines were already known. Apply the fixed live opportunity at most once per thirty seconds, with Inkling freely choosing between carrying and the high pass. The confirmation fixtures are forty newly drawn hard games, disjoint from the numeric confirmation. Require no fewer wins, clean wins or net goals, no more conceded, and strictly more clean wins or fewer goals conceded in each group."))
    return profile,read(OUT/"design.json")["cohorts"]


def main():
    profile,cohorts=prepare();results={}
    for stage,seeds in cohorts.items():
        if stage=="screen":
            baseline=NUMERIC
            for j,group in enumerate(seeds,1):
                p=baseline/f"screen-{j}"/"current";verified=read(p/"verified-decisions.json")
                assert sorted(r["seed"] for r in verified if r["verified_decisions"]==3001)==group
                assert file_hash(p/"features.json")==file_hash(SOURCE/"player/features.json")
            play(stage,"value",profile,seeds,OUT)
        else:
            baseline=OUT
            with ThreadPoolExecutor(2) as pool:
                jobs=[pool.submit(play,stage,arm,p,seeds,OUT) for arm,p in (("current",SOURCE/"player"),("value",profile))]
                for job in jobs:job.result()
        passed=compare(stage,seeds,OUT,baseline)
        results[stage]=read(OUT/(stage+".json"))["totals"]
        if not passed:break
    frozen_json(OUT/"decision.json",dict(qualified=stage=="confirmation" and passed,results=results))


if __name__=="__main__":main()
