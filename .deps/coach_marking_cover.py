"""Ask both coaches how to choose a runner when the other covering defender is visible."""
import json

from dotenv import load_dotenv

from branch_guard_receiver import COMPETING,PLAYERS,ROOT
from football_loop import coach
from match_store import load_match,save


if __name__=="__main__":
    load_dotenv(ROOT/".env")
    project=PLAYERS/"neutral-menus"
    out=PLAYERS/"cover-coaching"
    out.mkdir(exist_ok=True)
    results=json.loads((project/"development.json").read_text())
    case=json.loads((COMPETING/"example.json").read_text())["example"][0]
    example={m:[v["target"],v["gf"],v["ga"],v["regained"]] for m,v in case["outcomes"].items()}
    evidence=dict(full_matches={m:{k:v[k] for k in ("wins","clean_wins","goals_for","goals_against")} for m,v in results.items()},
                  known_example=example,other_cover_metres={"3":6.6,"10":2.9},replays=json.loads((PLAYERS/"score-confirmation.json").read_text())["comparisons"])
    request=("Give a standalone football instruction for a small model in at most 50 words. The player controls "
             "one defender and can choose whom to mark. The prompt now says whether another defender already "
             "covers each runner, whether his passing lane is open, whether he is close enough to mark and whether "
             "stepping across could leave another runner free. Keeping an ordinary movement is always an option. "
             "The neutral menu originally had better goal totals than explicitly labeling marking directions. "
             "Any reachable opponent can be a dangerous runner. Include how to choose between two and when to hold "
             "shape. Use only the displayed facts, without invented controls or naming a fixed priority opponent. "
             +json.dumps(evidence,separators=(",",":")))
    save(out/"evidence.json",evidence)
    games=[load_match(p) for p in sorted((project/"development/matchups").glob("match-*.json"))[:2]]
    if not (out/"fable.txt").exists():
        result=coach(games,out,request)
        (out/"fable.txt").write_text(result.strip()+"\n")
    for m in ("astra","fable"):
        print(m,(out/(m+".txt")).read_text().strip(),flush=True)
