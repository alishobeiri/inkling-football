"""Attach the selected player's verified match results and the next defensive question to the ledger."""
import json

from match_store import save
from qualify_inkling import file_hash
from test_contact_refresh import LEDGER, OUT


def read(p):return json.loads(p.read_text())


def main():
    selected=read(LEDGER/"selection.json")
    final=read(OUT/"carrier-only-matches/decision.json")
    results=read(OUT/"selected-hard-results.json")
    assert selected["latest_assessment"]==str((OUT/"carrier-only-matches/decision.json").relative_to(LEDGER))
    assert results["player"]==selected["player"]
    assert results["sha256"]==selected["feature_sha256"]==file_hash(LEDGER/selected["player"]/"features.json")
    if final["promoted"]:assert results["totals"]==final["pooled"]["carrier_only"]
    mechanisms=read(OUT/"own-half-contact-review/report.json")["summary"]
    timing=read(OUT/"own-half-contact-review/timing/report.json")["totals"]
    assert sum(mechanisms["all"].values())==47 and all(x["cases"]==22 for x in timing.values())
    selected.update(verified_recent_fixture_series=str((OUT/"selected-hard-results.json").relative_to(LEDGER)),
                    brief_regain_review=str((OUT/"own-half-contact-review/report.json").relative_to(LEDGER)),
                    brief_regain_timing=str((OUT/"own-half-contact-review/timing/report.json").relative_to(LEDGER)),
                    next_target="Learn whether a movement on a crowded defensive regain can secure the next touch. Compare timing before the trap, at first control, and just after loss on outcome-blind hard fixtures; check clean wins and goals conceded in full matches.")
    save(LEDGER/"selection.json",selected)
    print(results["games"],results["totals"],"promoted",final["promoted"],flush=True)


if __name__=="__main__":main()
