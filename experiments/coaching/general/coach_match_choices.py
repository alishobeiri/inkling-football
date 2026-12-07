"""Present matched simulator clips and record one human preference per pair."""
import argparse
from hashlib import sha256
import json
import os
from tempfile import NamedTemporaryFile

from compare_dribble_pursuit import ROOT
from compare_space_before_pass import OUT, source_paths
from finish_ground_outlet_matches import state_hash
from match_store import load_match
from pass_receiver_place_cue import describe
from sampling_protocol import displayed_keys
from phase_controls import keys_for
from space_before_pass import choice


FOLDER = ROOT / "runs/coaching"
FIRST = "medium-17655-2109"
SIDES = ("left","right")


def store_once(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile(dir=path.parent,mode="w",delete=False) as tmp:
        json.dump(obj,tmp,ensure_ascii=False,indent=2)
        tmp.write("\n")
    try:
        try:
            os.link(tmp.name,path)
        except FileExistsError:
            if json.loads(path.read_text()) != obj:
                raise ValueError(f"A different record already exists at {path}")
    finally:
        os.unlink(tmp.name)


def digest(text):
    return sha256(text.encode()).hexdigest()


def cases():
    for p in source_paths():
        src = OUT/"receiver-place/branches"/p.name.replace("match-","seed-")
        for c in json.loads(src.read_text())["records"]:
            yield f"medium-{c['seed']}-{c['tick']}",p,src,c


def register(first):
    options = []
    for key,p,src,c in cases():
        if first and key==FIRST:
            options = [(key,p,src,c,("geometry","player_place"))]
            break
        if first or key==FIRST or any((FOLDER/folder/(key+".json")).is_file() for folder in ("votes","critiques")):
            continue
        modes = ("usual","player_place")
        if c["arms"][modes[0]]["buttons"][0] == c["arms"][modes[1]]["buttons"][0]:
            continue
        if int(digest("side-order/"+key)[:8],16)%2:
            modes = tuple(reversed(modes))
        options.append((key,p,src,c,modes))
    if not options:
        raise ValueError("There are no remaining pairs with different opening buttons.")
    # Select by match ID alone. Neither the score nor the eventual outcome enters the ordering.
    key,p,src,c,modes = min(options,key=lambda item:digest("coaching-queue/"+item[0]))
    card = FOLDER/"pairs"/(key+".json")
    if card.is_file():
        print(card,flush=True)
        return
    movie = (ROOT/"runs/charts/pass-or-carry-by-receiver.mp4") if first else FOLDER/(key+".mp4")
    FOLDER.mkdir(exist_ok=True)
    if not first:
        from render_receiver_place_decision import render_pair
        render_pair(p,c,modes,("A","B"),movie,mark_decision=True)
    if not movie.is_file():
        raise FileNotFoundError(movie)
    g = load_match(p)
    i = c["tick"]
    rows = g["decisions"]
    text,tag = choice(rows,i,rows[i]["reply"],"carry")
    text = describe(rows,i,text,tag)
    legal = displayed_keys(text,keys_for(True,True,True))
    sides = {}
    for side,mode in zip(SIDES,modes,strict=True):
        arm = c["arms"][mode]
        token = arm["buttons"][0]
        assert token in legal and len(arm["buttons"])>=70 and "50" in arm["checks"]
        sides[side] = dict(policy=mode,first_button=token,action=keys_for(True,True,True)[token],
                           buttons_in_visible_continuation=arm["buttons"][:70])
    assert sides["left"]["first_button"]!=sides["right"]["first_button"]
    store_once(card,dict(id=key,seed=g["seed"],decision=i,difficulty="medium",match=str(p.relative_to(ROOT)),
        native_branches=str(src.relative_to(ROOT)),predecision_state_sha256=state_hash(rows[i]["state"]),
        video=str(movie.relative_to(ROOT)),video_sha256=sha256(movie.read_bytes()).hexdigest(),
        sides_blinded=not first,sides=sides,common_prompt=[
            dict(role="system",content="You control @ and attack the right goal. Choose one shown button."),
            dict(role="user",content=text)]))
    print(card,flush=True)


def vote(key,side):
    card = json.loads((FOLDER/"pairs"/(key+".json")).read_text())
    if sha256((ROOT/card["video"]).read_bytes()).hexdigest()!=card["video_sha256"]:
        raise ValueError("The video has changed since this pair was registered.")
    record = dict(pair=key,source="human coach",scope="visible sequence",choice=side,
                  predecision_state_sha256=card["predecision_state_sha256"])
    if side in SIDES:
        other = next(s for s in SIDES if s!=side)
        record["opening_action_example"] = dict(prompt=card["common_prompt"],
            chosen=[dict(role="assistant",content=card["sides"][side]["first_button"])],
            rejected=[dict(role="assistant",content=card["sides"][other]["first_button"])],
            attribution="Opening action inferred from preference over the whole clip.")
    store_once(FOLDER/"votes"/(key+".json"),record)
    print(key,side,flush=True)


def critique(key,side,phase,comment):
    card=json.loads((FOLDER/"pairs"/(key+".json")).read_text())
    if sha256((ROOT/card["video"]).read_bytes()).hexdigest()!=card["video_sha256"]:
        raise ValueError("The video has changed since this pair was registered.")
    store_once(FOLDER/"critiques"/(key+".json"),dict(pair=key,source="human coach",scope=phase,
        side=side,sentiment="negative",comment=comment,predecision_state_sha256=card["predecision_state_sha256"]))
    print(key,side,phase,flush=True)


def next_reception():
    from closing_receiver_pressure import choice
    from render_receiver_place_decision import render_pair
    from test_receivers_in_motion import OUT as MOVEMENT
    root=MOVEMENT/"closing-pressure"
    sources=json.loads((root/"design.json").read_text())["archives"]
    options=[]
    for raw in sources:
        p=ROOT/raw
        src=root/"branches"/p.name.replace("match-","seed-")
        for c in json.loads(src.read_text())["records"]:
            key=f"medium-{c['seed']}-{c['tick']}"
            if any((FOLDER/folder/(key+".json")).exists() for folder in ("votes","critiques")):
                continue
            if c["arms"]["usual"]["buttons"][0]!=c["arms"]["coach"]["buttons"][0]:
                options.append((key,p,src,c))
    if not options:
        raise ValueError("No unreviewed pairs with different first touches.")
    key,p,src,c=min(options,key=lambda opt:digest("receipt-queue/"+opt[0]))
    card=FOLDER/"pairs"/(key+".json")
    if card.is_file():
        print(card,flush=True)
        return
    modes=("coach","usual") if int(digest("side-order/"+key)[:8],16)%2 else ("usual","coach")
    movie=FOLDER/(key+".mp4")
    render_pair(p,c,modes,("A","B"),movie,headline="Which first touch works better?",mark_decision=True)
    g=load_match(p);i=c["tick"]
    text,tag=choice(g["decisions"],i,g["decisions"][i]["reply"])
    s=g["decisions"][i]["state"]
    sides={}
    for side,m in zip(SIDES,modes):
        seq=c["arms"][m]["buttons"]
        sides[side]=dict(policy=m,first_button=seq[0],action=keys_for(True,True,True)[seq[0]],
                         buttons_in_visible_continuation=seq[:70])
    store_once(card,dict(id=key,seed=g["seed"],decision=i,difficulty="medium",match=str(p.relative_to(ROOT)),
        native_branches=str(src.relative_to(ROOT)),predecision_state_sha256=state_hash(s),video=str(movie.relative_to(ROOT)),
        video_sha256=sha256(movie.read_bytes()).hexdigest(),sides=sides,sides_blinded=True,judge_at_video_seconds=1.,
        passer=tag["sender"],receiver=s["active"],comparison="Same incoming pass. Inkling chose each first touch.",
        common_prompt=[dict(role="system",content="You control @ and attack the right goal. Choose one shown button."),
                       dict(role="user",content=text)]))
    print(card,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest="action",required=True)
    actions.add_parser("register-first")
    actions.add_parser("next")
    actions.add_parser("next-reception")
    v=actions.add_parser("vote")
    v.add_argument("pair")
    v.add_argument("choice",choices=(*SIDES,"tie","skip"))
    c=actions.add_parser("critique")
    c.add_argument("pair")
    c.add_argument("side",choices=SIDES)
    c.add_argument("phase")
    c.add_argument("comment")
    args=parser.parse_args()
    if args.action=="vote":
        vote(args.pair,args.choice)
    elif args.action=="critique":
        critique(args.pair,args.side,args.phase,args.comment)
    elif args.action=="next-reception":
        next_reception()
    else:
        register(args.action=="register-first")
