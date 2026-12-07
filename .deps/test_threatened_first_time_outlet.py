"""Compare the same early-pass prompt with and without the frozen danger gate."""
from collections import Counter
import json
import shutil

from check_threat_before_outlet import OUT
from compare_clean_defenses import frozen_json
from compare_regain_first_headings import run
from match_store import load_match,save
from test_first_time_regain_outlet import player as reference

# The broad arm has an independent full-game test. Reuse those same baseline and broad games
# for a matched comparison of one conditional change, then confirm on unseen fixtures.
SEEDS={"development":list(range(18245,18265)),"confirmation":list(range(18285,18305))}


def player(m):
    if m!="gated":
        return reference(m)
    base=reference("early");dest=OUT/"player"
    dest.mkdir(exist_ok=True,parents=True)
    fs=json.loads((base/"features.json").read_text())
    fs["passing_target_comparison"]["regain_outlet_threat"]={k:fs["concession_risk"][k] for k in ("path","sha256","threshold")}
    frozen_json(dest/"features.json",fs)
    for n in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/n).exists():
            shutil.copyfile(base/n,dest/n)
        assert (base/n).read_bytes()==(dest/n).read_bytes()
    return dest


def main():
    from test_first_time_regain_outlet import OUT as BROAD
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,method=
        "Use the exact existing concession-risk model and its original threshold. Check whether it enriches "
        "prospective early outlet opportunities for goals against within disjoint fifteen-second windows across "
        "140 archived medium matches. Require at least five conceded goals above the threshold and higher "
        "concession incidence than below. Compare giving the same before-contact passing cue only at these "
        "high-risk moments with the frozen incumbent on the ongoing paired twenty medium development seeds. "
        "Also compare with the broad prompt descriptively. Require the usual full-game strict improvement in "
        "clean wins or conceded goals without fewer wins or clean wins, increased concessions or exceeding "
        "a ten-percent drop in scoring. Repeat on a further twenty unused seeds, then official medium."))
    if not json.loads((OUT/"risk-check.json").read_text())["passed"]:
        print("Skipped full games because the existing danger forecast did not separate these positions.",flush=True)
        return
    player("gated")
    for stage in SEEDS:
        if stage=="development":
            assert (BROAD/stage/"usual/summary.json").exists()
            (OUT/stage).mkdir(exist_ok=True)
            link=OUT/stage/"usual"
            if not link.exists():
                link.symlink_to(BROAD/stage/"usual",target_is_directory=True)
            assert link.resolve()==(BROAD/stage/"usual").resolve()
        best=run(stage,["usual","gated"],OUT,SEEDS,player)
        counts=Counter()
        for seed in SEEDS[stage]:
            for r in load_match(OUT/stage/"gated"/f"match-{seed}.json")["decisions"]:
                v=r.get("target_comparison",{})
                if v.get("regain_outlet_timing")=="start":
                    counts["offered"]+=1;counts["short_pass_chosen"]+=r["reply"]=="p"
        save(OUT/(stage+"-offers.json"),counts)
        if not best:
            return
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    dest,res=qualification(OUT/"confirmation/gated","medium")
    save(OUT/"qualification.json",dict(path=str(dest),result=res))
    if res["passed"] and twenty_clean_wins(res["scores"]):
        dest,res=qualification(dest,"hard")
        save(OUT/"hard-qualification.json",dict(path=str(dest),result=res))


if __name__=="__main__":
    main()
