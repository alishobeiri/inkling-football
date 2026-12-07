"""Compare an exploratory pass-value threshold against playing every available square pass."""
from collections import Counter
import json

from compare_clean_defenses import frozen_json
from estimate_attacking_touch import OUT as MODEL, geometry, prediction
from find_scoreless_square_passes import OUT, PRIOR, option
from match_store import load_match, save
from qualify_inkling import file_hash
from test_contact_refresh import LEDGER


def main():
    frozen_json(OUT/"value-design.json",dict(discount=.6,projection_ticks=5,
        method="Explore a single rule on the already measured paired opportunities. Keep the recorded play unless 0.6 times the estimated nine-second scoring probability after projected control by the named receiver exceeds the passer's probability on the ball. The 0.6 delivery factor is a coarse assumption informed by the observed receipts. Freeze it without optimizing the threshold on these returns. Report actual nine-second goals and named receipts for the resulting policy per block. This remains retrospective and requires unseen matches."))
    report=json.loads((MODEL/"score.json").read_text())
    heads=json.loads((MODEL/"models.json").read_text())
    head=heads["body_and_defenders" if report["reliably_improves"] else "angle"]
    n=len(head["weights"])
    sha=file_hash((LEDGER/"comeback/player")/"features.json")
    paths={}
    for ver in sorted(LEDGER.rglob("verified-decisions.json")):
        p=ver.parent
        if not (p/"features.json").exists() or file_hash(p/"features.json")!=sha:
            continue
        for r in json.loads(ver.read_text()):
            paths.setdefault(r["seed"],p/f"match-{r['seed']}.json")
    for p in PRIOR.glob("*/coached/match-*.json"):
        paths[int(p.stem.split("-")[-1])]=p
    allrows={};totals={}
    for folder,groups in ((OUT,("exploration","holdout")),(OUT/"independent",("additional-1","additional-2"))):
        opportunities=json.loads((folder/"opportunities.json").read_text())
        for group in groups:
            fs={(x["seed"],x["tick"]):x for x in opportunities[group]["records"]}
            counts={x:Counter() for x in ("current","all_squares","value_rule")};samples=[]
            for f in sorted((folder/group).glob("seed-*.json")):
                rows=json.loads(f.read_text())["records"]
                if not rows:continue
                g=load_match(paths[rows[0]["seed"]])
                for r in rows:
                    case=fs[r["seed"],r["tick"]];s=g["decisions"][r["tick"]]["state"]
                    assert g["decisions"][r["tick"]]["reply"] == case["original"]
                    assert option(g["decisions"],r["tick"])["target"] == case["target"]
                    own=prediction(head,geometry(s,s["active"])[:n])
                    receiver=prediction(head,geometry(s,case["target"],5)[:n])
                    pick=bool(.60*receiver>own)
                    for name,arm in (("current","recorded"),("all_squares","hosted"),("value_rule","hosted" if pick else "recorded")):
                        o=r["arms"][arm];counts[name].update(n=1,goals=o["gf"],conceded=o["ga"],named=o["target_first"],
                                                            used_square_menu=(arm=="hosted"))
                    samples.append(dict(seed=r["seed"],tick=r["tick"],own=float(own),receiver=float(receiver),offer=pick))
            totals[group]=counts;allrows[group]=samples
    save(OUT/"value-results.json",dict(totals=totals,samples=allrows,source_model=("full" if report["reliably_improves"] else "angle")))
    print(json.dumps(totals),flush=True)


if __name__=="__main__":
    main()
