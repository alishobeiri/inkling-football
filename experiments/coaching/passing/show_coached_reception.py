"""Show the same incoming pass with the receiver's first native button changed."""
from hashlib import sha256
from pathlib import Path
import json

from coach_match_choices import FOLDER,ROOT,store_once
from finish_ground_outlet_matches import state_hash
from match_store import load_match
from phase_controls import keys_for
from receive_in_motion import choice
from render_receiver_place_decision import render_pair
from replay_coached_first_touch import OUT
from test_receivers_in_motion import CARD


def main():
    old=json.loads(CARD.read_text())
    p=ROOT/old["match"]
    source=OUT/"interventions"/f"seed-{old['seed']}.json"
    [case]=json.loads(source.read_text())["records"]
    key=f"medium-{case['seed']}-{case['tick']}"
    dest=FOLDER/(key+".mp4")
    modes=("usual","one_button")
    duration=112
    if not dest.exists():
        render_pair(p,case,modes,("A    Original short pass","B    Take one touch into space"),dest,
            headline="Same pass from #3. Watch #4's first touch.",mark_decision=True,post_ticks=duration)
    rows=load_match(p)["decisions"]
    i=case["tick"]
    text,tag=choice(rows,i,rows[i]["reply"],"turn")
    assert tag["sender"]==3 and rows[i]["state"]["active"]==4
    sides={}
    for side,mode in zip(("left","right"),modes):
        seq=case["arms"][mode]["buttons"]
        sides[side]=dict(policy=mode,first_button=seq[0],action=keys_for(True,True,True)[seq[0]],buttons_in_visible_continuation=seq[:duration])
    store_once(FOLDER/"pairs"/(key+".json"),dict(id=key,seed=case["seed"],decision=i,difficulty="medium",
        match=old["match"],native_branches=str(source.relative_to(ROOT)),predecision_state_sha256=state_hash(rows[i]["state"]),
        video=str(dest.relative_to(ROOT)),video_sha256=sha256(dest.read_bytes()).hexdigest(),sides=sides,sides_blinded=False,
        judge_at_video_seconds=1.0,related_coaching_pair=old["id"],
        comparison="A uses the recorded incumbent. B changes one native button at receipt, then the incumbent plays both branches.",
        common_prompt=[dict(role="system",content="You control @ and attack the right goal. Choose one shown button."),dict(role="user",content=text)]))
    print(dest,flush=True)


if __name__=="__main__":
    main()
