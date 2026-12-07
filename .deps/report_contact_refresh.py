"""Combine the paired screen and independent repeat and report scoring and clean wins."""
from collections import Counter
import json
from pathlib import Path

from match_analysis import score_totals
from match_store import save
from summarize_hard_defense_rl import compare
from test_contact_refresh import LEDGER, OUT, STAGES


def read(p):
    return json.loads(p.read_text())


def main():
    decision=read(OUT/"decision.json")
    arms=("current",read(OUT/"screen.json")["selected"])
    scores={a:[] for a in arms}
    first={a:Counter() for a in arms}
    quarters=[]
    for phase,start in STAGES.items():
        result=read(OUT/(phase+".json"))
        for a in arms:
            scores[a].extend(result["scores"][a])
            first[a].update(result["first_goals"][a])
        for name,offset in (("a",0),("b",20)):
            summary={}
            for a in arms:
                src=OUT/(phase+"-"+name)/a
                check=read(src/"verified-decisions.json")
                assert sorted(r["seed"] for r in check)==list(range(start+offset,start+offset+20))
                assert all(r["verified_decisions"]==3001 for r in check)
                summary[a]=score_totals(read(src/"summary.json")["scores"])
            quarters.append(dict(first_seed=start+offset,stats=summary))
    pooled={k:score_totals(v) for k,v in scores.items()}
    comparison=compare({"usual":scores["current"],"trained":scores[arms[1]]},"usual")
    prior=read(LEDGER/"clean-lead-receptions/full-matches/selection.json")["pooled"]["challenger"]
    recent={k:prior[k]+pooled["current"][k] for k in prior}
    pass_hist=read(OUT/"square-pass/value-results.json")["totals"]
    passing={k:Counter() for k in ("current","all_squares","value_rule")}
    for group,series in pass_hist.items():
        for k,v in series.items():passing[k].update(v)
    for old,fresh in (("current","current"),("all_squares","every_square"),("value_rule","positive_value")):
        r=read(OUT/"square-pass/prospective-screen/report.json")["totals"][fresh]
        passing[old].update(n=r["n"],goals=r["gf"],conceded=r["ga"],named=r["target"],used_square_menu=r["offered"])
    report=dict(pooled=pooled,paired=comparison,quarters=quarters,openings=first,previous_and_current_160=recent,
                pass_opportunities=passing,selected=decision["selected"],promoted=decision["promoted"])
    save(OUT/"comparison.json",report)
    ledger=read(LEDGER/"selection.json")
    assert ledger["latest_assessment"]=="first-touch-refresh/decision.json"
    ledger.update(latest_contact_comparison="first-touch-refresh/comparison.json",
                  latest_square_pass="first-touch-refresh/square-pass/prospective-screen/report.json")
    save(LEDGER/"selection.json",ledger)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
