"""Select one field condition per skill on training matches and check it on separate replay seeds."""
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import save

EXPERIMENT = ROOT/"runs/reliability/pressure-replays"
PRESS_FIELDS = {"behind":[-.04,0,.05],"gap":[.06,.12,.20],"helper_advantage":[-.06,0,.06],
                "ball_x":[-.55,-.2,.2],"goalward":[.002,.008],"width":[.16,.34]}
SHOT_FIELDS = {"distance":[.22,.30,.40],"width":[.12,.22,.30],"keeper_out":[.10,.18,.26],
               "pressure":[.04,.075,.12],"alignment":[.5,.85],"carry_lane":[.05,.10],
               "shot_lane":[.035,.08],"keeper_offset":[.035,.08]}
LABELS = {"behind":"@'s position ahead of the carrier's projected touch",
          "gap":"distance to the carrier's projected touch","helper_advantage":"the distance advantage of the covering teammate",
          "ball_x":"the ball's position along the pitch","goalward":"the carrier's pace toward our goal",
          "width":"distance from the centre line running between the goals","distance":"distance to their goal",
          "keeper_out":"the keeper's distance off their line","pressure":"distance to the nearest defender",
          "alignment":"how closely the held direction points at goal","carry_lane":"clearance along the next few metres of the run",
          "shot_lane":"clearance between the ball and the nearest blocker on the shot line",
          "keeper_offset":"how far the keeper is from the line joining ball and goal centre"}


def summarize(games,rule,compare):
    effects = []
    exposed = distinct = goals = against = helps = harms = 0
    for cases in games:
        gf = ga = count = 0
        for c in cases:
            if (c["features"][rule["field"]] <= rule["threshold"]) != rule["below"]:
                continue
            a,b = c["plans"][rule["plan"]], c["plans"][compare]
            count += 1
            gf += a["scored"] - b["scored"]
            ga += a["conceded"] - b["conceded"]
        exposed += count
        distinct += count>0
        goals += gf
        against += ga
        helps += gf-ga>0
        harms += gf-ga<0
        effects.append((gf-ga)/max(1,len(cases)))
    return dict(positions=exposed,seeds=distinct,scored_delta=goals,conceded_delta=against,
                seeds_better=helps,seeds_worse=harms,mean_net_gain=mean(effects),se=stdev(effects)/sqrt(len(effects)))


def select(skill):
    design = json.loads((EXPERIMENT/"design.json").read_text())
    shooting = skill=="finishing"
    fields = SHOT_FIELDS if shooting else PRESS_FIELDS
    plans = ("shoot","drive") if shooting else ("press","recover")
    source = EXPERIMENT/("shooting-branches" if shooting else "branches")
    def load(seeds):
        return [json.loads((source/f"seed-{s}.json").read_text())["cases"] for s in seeds]
    train = load(design["training_seeds"])
    best = None
    for j,plan in enumerate(plans):
        other = plans[1-j]
        for field,thresholds in fields.items():
            for threshold in thresholds:
                for below in (True,False):
                    rule = dict(field=field,threshold=threshold,below=below,plan=plan)
                    base = summarize(train,rule,"base")
                    alt = summarize(train,rule,other)
                    if min(base["seeds"],alt["seeds"])<14 or base["positions"]<35:
                        continue
                    score = min(d["mean_net_gain"]-d["se"] for d in (base,alt))
                    if best is None or score>best[0]:
                        best = score,rule,base,alt,other
    if best is None:
        raise ValueError("Too few eligible positions to fit a cue")
    criterion,rule,base,alt,other = best
    validation = load(design["branch_validation_seeds"])
    test_base = summarize(validation,rule,"base")
    test_alt = summarize(validation,rule,other)
    passed = criterion>0 and all(d["mean_net_gain"]>0 and d["seeds_better"]>=d["seeds_worse"]
                                for d in (test_base,test_alt))
    if skill=="press":
        passed = passed and test_base["conceded_delta"]<=0
    instruction = {"press":"Keep closing the carrier.","recover":"Release the chase and get goal-side.",
                  "shoot":"Take the shooting opportunity now.","drive":"Take a short carry toward goal before finishing."}[rule["plan"]]
    relation = "low" if rule["below"] else "high"
    rule["advice"] = f"Here {LABELS[rule['field']]} is {relation}. {instruction}"
    summary = dict(rule=rule,training_lower_score=criterion,training_vs_base=base,training_vs_other=alt,
                   validation_vs_base=test_base,validation_vs_other=test_alt,passed=passed,comparison_plan=other)
    save(EXPERIMENT/f"{skill}-selection.json",summary)
    print(skill,json.dumps(summary),flush=True)
    return summary


if __name__=="__main__":
    for skill in sys.argv[1:] or ("press","finishing"):
        select(skill)
