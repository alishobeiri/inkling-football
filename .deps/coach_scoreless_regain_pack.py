"""Select first-touch coaching on the public exam, then confirm the frozen choice on the archive."""
import subprocess
import sys

from compare_clean_defenses import frozen_json
from hard_evals import ROOT, check, read
from hard_regain_replay_pack import STUDY, TASK
from match_store import save


OUT = STUDY/"coaching"
COACHING = {
    "support-first": ("Under pressure, look for support first. A ground pass can keep possession when the "
                      "receiver has room and the ball can clear the marker. Carry if a rival can intercept "
                      "the pass or the proposed first touch takes you clear of pressure."),
    "compare-the-two-lanes": ("Which option leaves us in control three seconds from now? Trace the pass from "
                              "the ball to the teammate. A free receiver beyond a crowded lane is still risky. "
                              "Compare that route with the first two metres of the carry, especially when "
                              "the carry is taking you toward our own goal."),
}


def evaluate(name, group):
    dest = OUT/(group+"-"+name+".json")
    text = OUT/(name+".txt")
    if not text.exists():
        text.write_text(COACHING[name]+"\n")
    check(text.read_text().strip()==COACHING[name],"Different frozen coaching text")
    subprocess.run([sys.executable, str(ROOT/"hard_replay_evals.py"), "--regain-set",group, "prompt","--rank-every-menu",
                    "--checkpoint",str(STUDY.parent/"players/current/sampler-checkpoint.txt"),
                    "--coaching",str(text),"--out",str(dest)],check=True,stdout=subprocess.DEVNULL)
    result = read(dest)["tasks"][TASK]
    a,b = result["usual"],result["candidate"]
    passed = (result["changes"]>=5 and b["lost_3s"]<a["lost_3s"] and b["goals_against"]<=a["goals_against"] and
              all(b[k]>=a[k] for k in ("secure_outlet_3s","controlled_exit_8s","goals_for")))
    return dict(passed=passed,changes=result["changes"],counts=b,regret=result["turnover_3s"])


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(coaching=COACHING,method="Compare both prompts on the public pack using "
        "the original geometry and mean legal-token log probability across both orders. Use the first-touch "
        "experiment's original criteria on each group. Select by fewer losses, then more secure outlets, "
        "then more controlled exits on the public pack. Only a passing frozen prompt goes to the archive."))
    public = {name:evaluate(name,"public") for name in COACHING}
    eligible = [k for k,v in public.items() if v["passed"]]
    winner = max(eligible,key=lambda k:(-public[k]["counts"]["lost_3s"],public[k]["counts"]["secure_outlet_3s"],
                                        public[k]["counts"]["controlled_exit_8s"])) if eligible else None
    frozen_json(OUT/"selected.json",dict(name=winner))
    result = dict(public=public,selected=winner)
    if winner:
        result["archived"] = evaluate(winner,"archived")
    result["advance"] = bool(winner and result["archived"]["passed"])
    save(OUT/"results.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
