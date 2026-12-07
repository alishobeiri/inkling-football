"""Check how the new pass timing changes own-half losses and the source of conceded goals."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys

from confirm_outlet_each_reception import OUT as REPEAT
from match_store import save
from play_crowded_warning import read
from play_outlet_each_reception import OUT as STUDY
from play_reception_pace import OUT as PACE
from review_reception_pace import analyze
from validate_outlet_clean_wins import OUT as NEW


def main(validation=False):
    tests=[(name,NEW,name,NEW,name) for name in ("first","second")] if validation else [
        ("first",PACE,"screen",STUDY,"confirmation"),("second",REPEAT,"fresh",REPEAT,"fresh")]
    report={}
    with ProcessPoolExecutor(3) as pool:
        for label,base,g1,candidate,g2 in tests:
            allseeds=None;metrics={}
            for source,group,arm in ((base,g1,"current"),(candidate,g2,"value")):
                paths=sorted(source.glob(group+"-*/"+arm+"/match-*.json"))
                assert len(paths)==40
                rows=list(pool.map(analyze,paths));seeds=sorted(z[0] for z in rows)
                assert allseeds is None or seeds==allseeds
                allseeds=seeds
                v=sum((row[1] for row in rows),Counter())
                metrics[arm]=dict(own_half_visits=v["visits"],turnovers=v["turnovers"],turnover_rate=v["turnovers"]/v["visits"],
                    controlled_exits=v["controlled_exits"],our_box_spells=v["our_box_spells"],their_box_spells=v["their_box_spells"],
                    all_conceded={k.removeprefix("concession_"):n for k,n in v.items() if k.startswith("concession_")},
                    first_conceded={k.removeprefix("first_"):n for k,n in v.items() if k.startswith("first_")})
            report[label]=metrics
    save((NEW if validation else REPEAT)/"turnovers-and-goals.json",report)
    for k,vs in report.items():
        print(k,{arm:[q["turnovers"],q["own_half_visits"],q["first_conceded"]] for arm,q in vs.items()},flush=True)


if __name__=="__main__":main("--validation" in sys.argv)
