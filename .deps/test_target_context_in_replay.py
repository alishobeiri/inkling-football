"""Show the exact two-target context and Inkling's choice in the reviewed replay."""
import json
from pathlib import Path
import sys
from branch_return_run import collect
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from passing_target_comparison import SYSTEM,opening,read
from probe_moving_short_target import engine
from render_ground_outlet_shape import PATH
from replay_passing_targets import OUT as RANKING

OUT=RANKING/"reviewed-position"


def cfg_for(arm):
    return dict(json.loads((RANKING/"frozen-ranking.json").read_text()),show_rank=arm in ("ranked","next"),next_play=arm=="next")


def main(arm):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");folder=OUT/arm;folder.mkdir(parents=True,exist_ok=True)
    g=load_match(PATH);rs=g["decisions"];i=518
    text,tag=opening(rs,i,rs[i]["reply"],cfg_for(arm))
    save(folder/"focal-positions.json",[dict(seed=g["seed"],tick=i,key=rs[i]["reply"],text=text,tag=tag)])
    db=DecisionCache(CACHE,"",(PATH.parent/"sampler-checkpoint.txt").read_text().strip())
    # collect starts a child process with the group name as its last argument.
    import os
    os.environ["INKLING_REPLAY_MENU"]=arm
    try:rec=collect([PATH],"focal",db,folder,__file__)[0]
    finally:db.db.close()
    print(arm,text,[(k,v["buttons"],v["first"],v["gf"],v["ga"]) for k,v in rec["outcomes"].items()],flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        import os
        arm=os.environ["INKLING_REPLAY_MENU"];cfg=cfg_for(arm)
        def start(rows,i,key,e,ask):
            text,tag=opening(rows,i,key,cfg);assert text==e["text"] and tag==e["tag"]
            rows[i]["target_comparison"]=tag
            return ask(SYSTEM,text)
        def follow(rows,start,i,key,e,ask):
            text,tag=read(rows,i,key,cfg)
            if tag is None or tag.get("follows")!=start:return key
            rows[i]["target_comparison"]=tag
            return ask(SYSTEM,text)
        engine(Path(sys.argv[2]),"focal",opening=start,follow=follow,output=OUT/arm,variant=arm,measure_defense=True,follow_ticks=15)
    else:main(sys.argv[1])
