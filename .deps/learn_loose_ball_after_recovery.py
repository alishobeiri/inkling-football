"""Calibrate the next team to control a loose own-half ball before testing the defensive cue."""
from concurrent.futures import ProcessPoolExecutor
from statistics import median

from audit_pre_receipt_motion import groups
from compare_clean_defenses import frozen_json
from crowded_regain import probability
from fit_first_touch_danger import fit
from learn_hard_defensive_examples import OUT as PARENT
from loose_ball_after_recovery import race, release
from match_store import load_match, save

OUT = PARENT / "while-the-ball-is-loose"


def events(path):
    rows = load_match(path)["decisions"]
    result = []
    for i, row in enumerate(rows[:-25]):
        if release(rows,i) is None:
            continue
        s = row["state"]
        r = race(s)
        if r is None:
            continue
        x, ours, theirs, spot = r
        if not theirs[1] or not -.99 < spot[0] < 0 or abs(spot[1]) > .61:
            continue
        owner, dt = None, None
        for j in range(i+1,i+26):
            z=rows[j]["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"]:
                break
            if z["possession"][0] >= 0:
                owner, dt = z["possession"], j-i
                break
        result.append((x,int(bool(owner and owner[0]==1)),owner==[1,theirs[1]],dt))
    return result


def evaluate(rows, model, cut):
    chosen = [(y,who,dt) for x,y,who,dt in rows if probability(x,model) >= cut]
    positive = sum(y for _,y,_,_ in rows)
    hits = sum(y for y,_,_ in chosen)
    return dict(events=len(rows),positive=positive,warnings=len(chosen),correct_team=hits,
                correct_shirt=sum(who for _,who,_ in chosen), precision=hits/max(1,len(chosen)),
                recall=hits/max(1,positive), median_ticks=median(dt for y,_,dt in chosen if y) if hits else None)


def main():
    OUT.mkdir(exist_ok=True)
    gs = groups()
    frozen_json(OUT/"design.json", dict(method="Look exactly eight loose ticks after own-half control, once per flight. Fit a logistic next-control model using forty archived Inkling matches, including our own recoveries and dead balls as negatives. On another forty, pick the lowest cutoff giving at least 70% precision with 25 warnings, default .70. Freeze it before evaluating forty separate games. Require precision of 65% with 25 warnings and median lead of at least 3 ticks on that set. Then replay two independent sets of forty games, both branches reacting for twenty seconds. Offer a legal move toward the probable reception or protective position depending on teammate cover. Require at least five changed choices, no more concessions or lower goal difference in either set, and strictly fewer pooled concessions or more pooled goals at equal concessions. Test full hard matches only for a qualifying cue."))
    data={}
    with ProcessPoolExecutor(3) as pool:
        for group in ("first","screen","second"):
            data[group]=[r for batch in pool.map(events,gs[group]) for r in batch]
            if group=="first":
                head=fit([(x,y) for x,y,_,_ in data[group]])
            if group=="screen":
                options=[v for v in (.45,.50,.55,.60,.65,.70,.75,.80)
                         if (summary:=evaluate(data[group],head,v))["precision"]>=.70 and summary["warnings"]>=25]
                cut=options[0] if options else .70
                frozen_json(OUT/"model.json",dict(head=head,cut=cut))
    totals={g:evaluate(r,head,cut) for g,r in data.items()}
    v=totals["second"]
    result=dict(cut=cut,groups=totals,eligible=v["warnings"]>=25 and v["precision"]>=.65 and v["median_ticks"]>=3)
    save(OUT/"forecast.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
