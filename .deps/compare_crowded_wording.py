"""Ask each prompt about identical held replays and score the two genuine model replies."""
from concurrent.futures import ThreadPoolExecutor
import json

from compare_dribble_pursuit import CACHE
from crowded_regain import choice
from evaluate_inkling import DecisionCache
from fit_crowded_action_value import total
from fit_crowded_regain_warning import fixtures
from learn_crowded_movement import OUT as FORKS
from match_store import load_match,save
from play_crowded_warning import OUT as BROAD
from score_crowded_run_prompt import OUT as CORRECTED


def main():
    fs=json.loads((BROAD/"player/features.json").read_text())
    old=fs["lead_contact"]["crowded_warning"]
    cache=DecisionCache(CACHE,"",(BROAD/"player/sampler-checkpoint.txt").read_text().strip())
    def compare(p):
        game=load_match(p);records=json.loads((FORKS/"held"/p.name.replace("match-","seed-")).read_text())["records"]
        new=json.loads((CORRECTED/"held"/p.name).read_text());result=[]
        for row,r in zip(new,records,strict=True):
            i=r["tick"];assert i==row["tick"]
            text,tag=choice(game["decisions"],i,r["usual"],old)
            before=cache.choose(text,old["system"]);after=row["reply"]
            assert {r["usual"],r["inside"]}==set(tag["options"]) and before in tag["options"]
            result.append((r,before==r["inside"],after==r["inside"]))
        return result
    try:
        with ThreadPoolExecutor(5) as pool:rows=[r for rs in pool.map(compare,fixtures()["held"][40:]) for r in rs]
    finally:cache.db.close()
    cases=[r for r,_,_ in rows]
    report=dict(n=len(rows),different=sum(a!=b for _,a,b in rows),
                current=total(cases,[False]*len(rows)),first_prompt=total(cases,[a for _,a,_ in rows]),
                corrected_prompt=total(cases,[b for _,_,b in rows]))
    save(CORRECTED/"wording-comparison.json",report);print(json.dumps(report),flush=True)


if __name__=="__main__":main()
