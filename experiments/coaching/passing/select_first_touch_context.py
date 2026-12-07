"""Record full-match evidence and update the selected frozen player only after independent confirmation."""
import json
from collect_hard_defense_rl import OUT as ROOT
from compare_clean_defenses import frozen_json
from match_analysis import score_totals
from match_store import save
from play_first_touch_context import OUT,GROUPS,CONFIRM,eligible,source
from qualify_inkling import file_hash
from summarize_hard_defense_rl import compare


def read(path):return json.loads(path.read_text())


def main():
    screen=read(OUT/"screen.json");chosen=screen["selected"];passed=False
    audit=dict(screen="clean-lead-receptions/full-matches/screen.json",challenger=chosen,
               screen_totals=screen["overall"],coaches=["Astra","Fable"])
    if chosen:
        confirmation=read(OUT/"confirmation.json")
        scores={"usual":[],"trained":[]}
        for cohorts in (GROUPS,CONFIRM):
            for group,seeds in cohorts.items():
                for arm,key in (("usual","usual"),(chosen,"trained")):
                    d=OUT/group/arm
                    assert {r["seed"] for r in read(d/"verified-decisions.json")}==set(seeds)
                    scores[key].extend(read(d/"summary.json")["scores"])
        a,b=map(score_totals,(scores["usual"],scores["trained"]))
        passed=confirmation["selected"]==chosen and eligible(b,a)
        audit.update(confirmation="clean-lead-receptions/full-matches/confirmation.json",pooled=dict(usual=a,challenger=b),
                     paired=compare(scores,"usual"),confirmation_totals=confirmation["overall"])
    selected=source(chosen) if passed else source("usual")
    audit.update(selected=str(selected.relative_to(ROOT)),promoted=passed,feature_sha256=file_hash(selected/"features.json"))
    frozen_json(OUT/"selection.json",audit)
    current=read(ROOT/"selection.json")
    if current["feature_sha256"] not in (file_hash(source("usual")/"features.json"),audit["feature_sha256"]):
        raise RuntimeError("Current player has changed since this study")
    if passed:
        current.update(selected="pre-contact movement context while protecting a clean lead",prior_player=str(source("usual").relative_to(ROOT)),
                       player=audit["selected"],feature_sha256=audit["feature_sha256"],paired_report="clean-lead-receptions/full-matches/selection.json",
                       latest_assessment="clean-lead-receptions/full-matches/selection.json",
                       next_target="Protect the remaining clean leads lost after an own-half turnover. Review whether Inkling could prepare the reception in time.",
                       reason="Selected on complete hard fixtures after independent confirmation against the previous frozen player.")
    current["latest_lead_reception_evaluation"]=str((OUT/"selection.json").relative_to(ROOT))
    for name, field in (("geometry-repeat.json", "lead_reception_runner_up"),
                        ("remaining-own-half-losses.json", "lead_reception_turnover_review")):
        report = OUT / name
        if report.exists():
            current[field] = str(report.relative_to(ROOT))
    if passed and "lead_reception_turnover_review" in current:
        current["next_target"] = ("Test whether refreshing first-touch advice when a new defender takes control "
                                  "reduces own-half giveaways while protecting a lead.")
    save(ROOT/"selection.json",current)
    print(json.dumps(audit))


if __name__=="__main__":main()
