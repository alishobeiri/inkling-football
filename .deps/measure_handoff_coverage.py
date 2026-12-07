"""Count how many scoring possessions actually include each type of defensive handoff."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from audit_final_receptions import folders
from compare_clean_defenses import CURRENT,OUT
from handoff_press_read import opening
from match_store import load_match, save
from switch_followup import transferred

def trace(item):
    level,path=item
    game=load_match(path)
    rows=game["decisions"]
    total=Counter(games=1)
    active=[]
    for i,row in enumerate(rows):
        s=row["state"]
        if i>0 and s["score"][1]>rows[i-1]["state"]["score"][1]:
            total["goals"]+=1
            for name in ("manual","automatic","offered","offered_manual","offered_automatic"):
                if any(j>=i-100 and name in names for j,names in active):
                    total["goals_with_"+name]+=1
        if i==0 or s["mode"]!="normal" or s["score"]!=rows[i-1]["state"]["score"] or s["possession"][0]==0:
            active=[]
            continue
        if s["active"]==0:continue
        names=set()
        if s["active"]!=rows[i-1]["state"]["active"]:
            names.add("manual" if transferred(rows,i) else "automatic")
        f=opening(rows,i)
        if f:
            names.update(("offered","offered_manual" if f["manual"] else "offered_automatic"))
        if names:
            active.append((i,names))
            total.update(names)
    assert total["goals"]==game["score"][1]
    return level,total

def main():
    items=[];seen=set()
    for level,folder in folders():
        assert (folder/"features.json").read_bytes()==(CURRENT/"features.json").read_bytes()
        for path in folder.glob("match-*.json"):
            assert (level,path.name) not in seen
            seen.add((level,path.name));items.append((level,path))
    counts={"medium":Counter(),"hard":Counter()}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for level,c in pool.map(trace,items):counts[level].update(c)
    save(OUT/"baseline-handoff-coverage.json",dict(method="Count handoffs while the opponent has possession or the ball is loose. Associate a handoff with a concession only in the preceding ten simulated seconds of the same uninterrupted attack, resetting on our possession, stoppage, or a score change. An automatic handoff can occur as the receiving attacker gains control.",counts=counts))
    print(counts,flush=True)

if __name__=="__main__":main()
