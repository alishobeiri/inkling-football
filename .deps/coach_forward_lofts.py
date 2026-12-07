"""Let Astra and Fable coach the choice between a free carry and a justified forward loft."""
import json
from audit_pre_receipt_motion import groups
from compare_clean_defenses import frozen_json
from learn_forward_loft import OUT as STUDY
from match_store import load_match
from play_crowded_warning import read
from forward_pass_value import coaching_text as wording
from qualify_inkling import ROOT
from dotenv import load_dotenv
OUT=STUDY/"coach-comparison"
def main():
    from football_loop import coach
    OUT.mkdir(exist_ok=True);samples=[];matches=[];seen=set()
    for p in groups()["screen"]:
        g=load_match(p);rows=g["decisions"];rr=read(STUDY/"reference-replay/reference-screen"/p.name.replace("match-","seed-"))["records"]
        for r in rr:
            a,b=[r["arms"][k] for k in ("current","read")]
            delta=(b["gf"]-b["ga"])-(a["gf"]-a["ga"]);kind=1 if delta>0 else -1 if delta<0 else 0
            if len([x for x in samples if x["direction"]==kind])>=3:continue
            samples.append(dict(direction=kind,text=wording(rows,r["tick"]),actions={k:{key:z[key] for key in ("gf","ga","outlet","advanced","own_half_loss")} for k,z in (("carry",a),("loft",b))}))
            if g["seed"] not in seen and len(matches)<3:matches.append(g);seen.add(g["seed"])
    totals=read(STUDY/"reference-replay/screen.json")
    frozen_json(OUT/"coaching-evidence.json",dict(matches=[g["seed"] for g in matches],examples=samples,totals=totals))
    prompt=("For this decision alone write a short standalone instruction, at most 50 words, comparing two legal controls: carrying straight "
            "versus a forward loft over pressure to a possible onside outfielder. The player's screen explicitly shows current pressure, predicted "
            "clearance along the carry route, and the possible receiver's room. Keep forward possession when space exists. A successful "
            "reference policy suggested the loft in these training examples; independent Inkling trajectories were played for 30 s with each opening. "
            "There are worthwhile and harmful lofts. Encourage a contextual decision rather than blindly following a recommendation. No new buttons, "
            "no numeric thresholds unless supported by the examples, no claims the receiver is guaranteed. Return only the instruction. "
            +json.dumps(dict(examples=samples,totals=totals)))
    load_dotenv(ROOT/".env");path=OUT/"fable.txt"
    if not path.exists():path.write_text(coach(matches,OUT,prompt).strip()+"\n")
    print(path.read_text().strip(),flush=True)
if __name__=="__main__":main()
