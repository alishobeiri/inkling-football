"""Localize the first conceded goal in public matches where sprint coaching lost or gained a clean sheet."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from defend_the_ball_carrier_at_the_box import opening
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from hard_eval_review import clean_win, first_concession
from hard_evals import check,read,signature,verified_game
from match_store import save
from play_defensive_context_through_full_time import study
from replay_box_entry_choices import fixtures
from trace_first_control_in_our_box import in_box


POLICY = "reassess-duel-speed"
OUT = study(POLICY)/"paired-clean-sheets"


def first_attack(game, changes):
    event = first_concession(game)
    check(event is not None,"Expected a first conceded goal")
    tick = event["scoring_transition"]
    rows = game["decisions"]
    score = rows[tick]["state"]["score"]
    start = tick
    while start > 0:
        s = rows[start-1]["state"]
        if s["score"] != score or s["mode"] != "normal" or s["possession"][0] == 0:
            break
        start -= 1
    previous = None
    entry = None
    memory = {}
    warnings = []
    for t,row in enumerate(rows[:tick+1]):
        s = row["state"]
        warned = opening(memory,t,s)
        if t < start or s["mode"] != "normal" or s["possession"][0] != 1:
            continue
        who = s["possession"][1]
        if warned:
            warnings.append(t)
        if entry is None and in_box(s):
            how = "first control inside" if previous is None else "carry" if previous==who else "different receiver"
            entry = dict(tick=t,shirt=who,kind=how)
        previous = who
    near = [c for c in changes if start <= c["tick"] <= tick]
    return dict(**event,score_before=score,attack_start=start,entry=entry,carry_warnings=warnings,
                changed_sprint_on_attack=near)


def inspect(path):
    from football_loop import state
    seed = int(path.stem[6:])
    packet = study(POLICY)/POLICY/f"seed-{seed}.json"
    stamps = [signature(path),signature(packet)]
    dest = OUT/path.name
    if dest.exists():
        result=read(dest)
        check(result["sources"]==stamps,"Paired clean-sheet fixture changed")
        return result
    r = read(packet)["records"][0]
    g = verified_game(path.parent,seed)
    check(stamps[0]==r["source_sha256"] and g["score"]==r["current"],"Wrong incumbent match")
    a,b = r["current"],r["challenger"]
    category = {(True,True):"retained",(True,False):"lost",(False,True):"gained",(False,False):"neither"}[a[1]==0,b[1]==0]
    details = None
    if category=="gained":
        details = first_attack(g,[])
    elif category=="lost":
        original = g["decisions"]
        tape = controls(r,"".join(row["reply"] for row in original))
        with simulator_slot():
            env,keys,ids = setup(g,path)
            try:
                raw = env.reset()[0]
                timeline = []
                for t,button in enumerate(tape):
                    s = state(raw,g["view"],g["features"])
                    if t <= r["first_changed_frame"]:
                        check(s==original[t]["state"],"Unmatched native prefix")
                    timeline.append(dict(state=s,action=keys[button]))
                    raw = env.step(ids[keys[button]])[0][0]
                end = state(raw,g["view"],g["features"])
                check(state_hash(end)==r["end"] and end["score"]==b,"Different final candidate state")
            finally:
                env.close()
        details = first_attack(dict(decisions=timeline,final_state=end),r["changes"])
    result=dict(seed=seed,sources=stamps,current=a,candidate=b,clean_sheet=category,conceding_attack=details)
    save(dest,result)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    paths = fixtures()["public"]
    frozen_json(OUT/"design.json",dict(evaluator=signature(Path(__file__)),scorecard=signature(study(POLICY)/"scorecard.json"),
          method="Pair public fixtures by seed and separate clean sheets gained and lost. Trace the scoring side's first "
                 "concession on those discordant pairs. The beginning of the final attack is the observation after our last "
                 "controlled touch or a restart. A nearby coaching change and a previous turnover are descriptive associations."))
    with ProcessPoolExecutor(2) as pool:
        records = list(pool.map(inspect,paths))
    counts = Counter(r["clean_sheet"] for r in records)
    details = {}
    for subset in ("lost","gained"):
        cases = [r["conceding_attack"] for r in records if r["clean_sheet"]==subset]
        totals = Counter(matches=len(cases))
        for c in cases:
            last = c["last_own_control_within_8s"]
            totals.update(own_half_control_in_8s=int(last is not None and last["own_half"]),carry_alert=int(bool(c["carry_warnings"])),
                          changed_sprint_on_attack=int(bool(c["changed_sprint_on_attack"])))
            totals[c["entry"]["kind"] if c["entry"] else "no controlled entry"]+=1
        details[subset]=totals
    result=dict(matches=len(records),clean_sheets=counts,first_concessions=details,fixtures=records,
                clean_wins_gained=sum(not clean_win(r["current"]) and clean_win(r["candidate"]) for r in records),
                clean_wins_lost=sum(clean_win(r["current"]) and not clean_win(r["candidate"]) for r in records))
    save(OUT/"results.json",result)
    print(counts,details,flush=True)


if __name__=="__main__":
    main()
