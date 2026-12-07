"""Check the receiver-only intervention on goals even if the number of giveaways barely changes."""
from match_store import save
from replay_recovery_phases import OUT as REPLAY
from test_regain_distribution import read

OUT=REPLAY/"goals-first"


def qualifies(a,b):
    return (a["altered"] and a["ga"]<=b["ga"] and a["goal_after_giveaway"]<=b["goal_after_giveaway"] and
            a["gf"]>=.9*b["gf"] and (a["ga"]<b["ga"] or a["goal_after_giveaway"]<b["goal_after_giveaway"]))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    arm="after_release"
    dev=read(REPLAY/"development.json")["totals"]
    design=OUT/"design.json"
    if not design.exists():
        assert not (REPLAY/"confirmation.json").exists()
        save(design,dict(arm=arm,development=dev[arm],original=dev["usual"],method="Secondary test added "
             "after development and before inspecting any confirmation outcome. The receiver-only change "
             "prevented goals in development but one extra giveaway excluded it from the primary test. "
             "Keep the primary selection. Independently require the receiver-only change to improve actual "
             "goals against or immediate scoring losses on the forty confirmation fixtures, without worsening "
             "either goals measure, and retain 90% of goals scored. If successful, test on fresh full-match "
             "seeds with the original full-match rules."))
    test=read(REPLAY/"confirmation.json")["totals"]
    passed=bool(qualifies(dev[arm],dev["usual"]) and qualifies(test[arm],test["usual"]))
    save(OUT/"decision.json",dict(stage="confirmation",eligible=[arm] if passed else [],
         results=test[arm],original=test["usual"]))
    print(arm,test[arm],test["usual"],passed,flush=True)
