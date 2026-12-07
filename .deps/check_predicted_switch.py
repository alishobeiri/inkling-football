"""Check the frozen switch-delivery forecast against scoring in already-paired independent branches."""
import json
from audit_final_receptions import OUT
from loose_ball_switch import useful
from match_store import load_match, save
from probe_contested_outlet import BASE
from select_reception_defense import compare

def evaluate(stage, cfg):
    selected=[]
    for level in ("hard","medium"):
        for path in sorted((OUT/(stage+"-"+level)).glob("seed-*.json")):
            group=json.loads(path.read_text())["records"]
            if not group:continue
            seed=group[0]["seed"]
            game=load_match(BASE/("confirmation" if stage=="train" else "development")/level/"guard"/f"match-{seed}.json")
            rows=game["decisions"]
            for r in group:
                i=r["tick"];s=rows[i]["state"];kicker=rows[i-1]["state"]["possession"][1]
                w,auto=useful(s,kicker,r["info"]["shirt"],cfg)
                if w>=cfg["cut"] and auto<=cfg["auto"]:selected.append(r)
    return compare(selected,"switch_only")
def run():
    dest=OUT/"native-switch"
    cfg=json.loads((dest/"model-check.json").read_text());assert cfg["passed"]
    groups={k:evaluate(k,cfg) for k in ("train","reserve")}
    deltas=[r["all"]["delta"] for r in groups.values()]
    # A precision-first subset can be small, so require evidence in both independent sets.
    passed=(min(r["all"]["positions"] for r in groups.values())>=8 and
            all(d["ga"]<=0 and d["gf"]>=0 for d in deltas) and sum(d["ga"] for d in deltas)<0 and
            all(r["all"]["alternative"]["expected_player"]>r["all"]["usual"]["expected_player"] for r in groups.values()))
    save(dest/"scoring-branches.json",dict(passed=passed,groups=groups,method="Apply frozen one-tick selection forecasts to archived, unselected pass situations in two newer fixture sets. Require at least eight forecasted useful calls per set, more correct shirts in both, no loss of attacking goals, and no additional concessions in either with a strict reduction overall."))
    print(passed,[(r["all"]["positions"],r["all"]["delta"]) for r in groups.values()],flush=True)
if __name__=="__main__":run()
