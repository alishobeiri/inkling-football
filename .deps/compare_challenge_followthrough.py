"""Compare the first change and every subsequent native control with the same kickoff reference."""
from hard_eval_metrics import comparison
from hard_evals import TRIALS, check, read, signature, verified_game
from finish_ground_outlet_matches import state_hash
from match_store import save
from play_defensive_context_through_full_time import study


def controls(result, baseline):
    t=result["first_changed_frame"]
    if t is None:
        check(result["current"]==result["challenger"] and not result["changes"],"Unchanged player differs")
        return baseline
    own=baseline[:t]+result["buttons"]
    check(len(own)==len(baseline) and own[t]!=baseline[t],"Wrong first changed frame")
    return own


def main():
    reference=TRIALS/"protect-clean-lead-v1"
    policies=("goal-side-approach","follow-goal-side-approach")
    paired=[]
    counts=dict(same_end_after_single=0,changed_single=0,same_end_after_follow=0,changed_follow=0)
    for i,block in enumerate(read(reference/"design.json")["screen"],1):
        folder=reference/f"screen-{i}/challenger"
        for seed in block:
            g=verified_game(folder,seed)
            baseline="".join(r["reply"] for r in g["decisions"])
            a,b=[read(study(p)/p/f"seed-{seed}.json")["records"][0] for p in policies]
            check(len(baseline)==3001 and a["current"]==b["current"]==g["score"]
                  and a["source_sha256"]==b["source_sha256"]==signature(folder/f"match-{seed}.json"),
                  "Different kickoff reference")
            check(a["first_changed_frame"]==b["first_changed_frame"] and a["changes"][:1]==b["changes"][:1],
                  "The two variants must make the same opening choice")
            first,second=controls(a,baseline),controls(b,baseline)
            diff=next((j for j,(x,y) in enumerate(zip(first,second,strict=True)) if x!=y),None)
            if diff is None:
                check(a["challenger"]==b["challenger"] and a.get("end")==b.get("end"),"Same controls have different results")
            else:
                check(a["first_changed_frame"]<diff<=a["first_changed_frame"]+3,"Unmatched follow-up decision")
            for name,r in (("single",a),("follow",b)):
                if r["changes"]:
                    counts["changed_"+name]+=1
                    counts["same_end_after_"+name]+=r["end"]==state_hash(g["final_state"])
            paired.append(dict(seed=seed,current=a["challenger"],challenger=b["challenger"],
                               first_changed_frame=diff,initial_turn=a["first_changed_frame"]))
    score=comparison(paired)
    out=study(policies[1])/"against-single-turn.json"
    save(out,dict(**score,**counts,pairs=paired))
    print(score["totals"],counts,"follow-up changed games",score["changed_matches"],flush=True)


if __name__=="__main__":
    main()
