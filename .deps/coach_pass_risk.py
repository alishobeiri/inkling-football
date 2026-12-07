"""Ask both coaches to revise the passing instruction using completed matches and matched decisions."""
import json
from dotenv import load_dotenv

from branch_box_approach import ROOT
from fit_pass_counter_risk import OUT
from football_loop import coach
from match_store import load_match,save

COACH=OUT/"coaching"


def main():
    COACH.mkdir(exist_ok=True)
    load_dotenv(ROOT/".env")
    folder=OUT/"full-matches/development"
    notes=json.loads((folder/"pass-outcomes.json").read_text())
    choices=notes["first_changes"]["outlet"]
    seeds=list(dict.fromkeys(r["seed"] for r in choices))
    games=[load_match(folder/"original"/f"match-{n}.json") for n in seeds]
    general=json.loads((OUT/"existing-options/development.json").read_text())
    evidence=dict(same_state=choices,results={m:{k:v[k] for k in ("wins","clean_wins","goals_for","goals_against","choices")}
                                             for m,v in general.items()})
    details=("Give a standalone passing instruction of up to 55 words for a small model, no general playbook. "
             "It already sees its two button options. Each pass is annotated with the lane, receiver pressure, "
             "turnover risk, danger of a counter reaching our box on that attack, and prospect of our own box attack. "
             "Sometimes one choice is a carry or a shot. Both pass targets and forecasts are estimates. "
             "A short pass can be the more reckless pass. Include when a long ball or cross is worth playing, "
             "when to use a safer outlet and how to treat close estimates, based on the supplied outcomes. "
             "The broader warnings previously lost two wins compared with ordinary play. In one matched position "
             "the original long pass created a goal while the offered short pass failed to reach a teammate. "
             "Use only facts Inkling actually sees. Return just the instruction. Additional evidence follows. "+
             json.dumps(evidence,separators=(",",":")))
    save(COACH/"evidence.json",dict(source_seeds=seeds,notes=evidence,request=details))
    final=COACH/"fable.txt"
    if not final.exists():
        final.write_text(coach(games,COACH,details).strip()+"\n")
    for name in ("astra","fable"):
        words=(COACH/f"{name}.txt").read_text().strip()
        if not words or len(words.split())>165:
            raise ValueError("Unexpected length of passing instructions")
        print(name,words,flush=True)


if __name__=="__main__":
    main()
