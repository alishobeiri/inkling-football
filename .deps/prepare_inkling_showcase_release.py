"""Publish the strongest confirmed local player and a short, source-checked X draft."""
from hard_evals import TRIALS, check, identity, put_profile, read, signature, verified_game
from match_analysis import score_totals
from match_store import save
from qualify_inkling import ROOT


def main():
    dest = ROOT/"runs/showcase"
    trial = TRIALS/"cover-at-first-box-disagreement-v1"
    history = read(dest/"incumbent-held-out.json")
    live = trial/"confirmation.json"
    comparison = read(live)["report"] if live.is_file() else None
    promote = comparison is not None and comparison["passed"]
    arm = "challenger" if promote else "current"
    profile = trial/"players"/arm
    imitation = ROOT/"runs/tinker-imitation/goal-tuned-pair-distillation"
    pass_training = ROOT/"runs/tinker-imitation/concession-risk/pass-length/adapter"
    defense = ROOT/"runs/hard-development/defensive-reinforcement-01/adapter"
    check(signature(profile/"sampler-checkpoint.txt")==signature(pass_training/"sampler-checkpoint.txt"),
          "The selected player's passing weights changed")
    specialist = read(profile/"features.json")["passing_target_comparison"]["hard_defense_rl"]
    check(specialist["while_trailing"] and specialist["sampler"]==(defense/"sampler-checkpoint.txt").read_text().strip(),
          "The selected player's defensive training differs")
    first = read(imitation/"resumable/training-set.json")
    passes = read(pass_training/"training-data.json")
    training = dict(base=first["model"],adapter_rank=first["rank"],demonstrations=len(first["examples"]),
        first_objective=first["objective"],first_teacher=read(imitation/"demonstration-audit.json")["target"],
        pass_training=passes,pass_teacher=read(pass_training/"design.json")["teacher"],
        defense_when_behind=dict(informative_openings=read(defense/"learning.json")["informative_training_openings"],
            reward=read(defense.parent/"design.json")["reward"]),
        sources=[str(f.relative_to(ROOT)) for f in (imitation/"resumable/training-set.json",
            imitation/"demonstration-audit.json",pass_training/"design.json",pass_training/"training-data.json",
            defense/"learning.json",defense.parent/"design.json")])
    save(dest/"training.json",training)
    own = dest/"players"/("uncovered-shooting-lane" if promote else "established")
    put_profile(profile,own)
    if promote:
        n,v = comparison["matches"],comparison["totals"]["challenger"]
        scope = "fresh Hard matches"
        source = live
    else:
        check(identity(profile)==history["profile"],"The 240-game results are from a different player")
        n,v = history["matches"],history["totals"]
        scope = "held-out Hard matches"
        source = dest/"incumbent-held-out.json"
        if comparison is not None:
            new_games = read(live)["fixtures"]
            old_games = [row for block in history["blocks"] for row in block["games"]]
            games = old_games + [dict(seed=r["seed"],score=r["current"]) for r in new_games]
            sources = [dest/"incumbent-held-out.json",live]
            final = TRIALS/"wing-and-box-fresh-final-v1"
            fresh = final/"confirmation-result.json"
            if fresh.is_file():
                design = read(final/"design.json")
                check(design["incumbent"]==identity(profile),"Different incumbent at the new kickoffs")
                records = read(fresh)["fixtures"]
                seeds = [s for block in design["confirmation"] for s in block]
                check(len(records)==len(seeds)==40 and [r["seed"] for r in records]==seeds,
                      "Incomplete or reordered confirmation")
                for i,r in enumerate(records):
                    folder = final/"confirmation"/f"batch-{i//5+1}"/"current"
                    check(identity(folder)==design["incumbent"],"Different player in the confirmation batch")
                    game = verified_game(folder,r["seed"])
                    check(game["score"]==r["current"],"Full-time score differs from native replay")
                    games.append(dict(seed=r["seed"],score=game["score"]))
                sources.append(fresh)
            n = len(games)
            check(n==len({r["seed"] for r in games}),"Duplicate held-out seed")
            v = score_totals([r["score"] for r in games])
            source = dest/"established-all-held-out.json"
            save(source,dict(matches=n,totals=v,cohorts=[str(p.relative_to(ROOT)) for p in sources]))
    selection = dict(player=str(own.relative_to(ROOT)),identity=identity(own),source=str(source.relative_to(ROOT)),
                     matches=n,scope=scope,totals=v,confirmation="pending" if comparison is None else
                     "passed" if promote else "kept established policy")
    save(dest/"selection.json",selection)
    post = (f"I fine-tuned Inkling 2 Mini to play 11v11 in Google Research Football. It reads text "
            f"and picks one button at a time.\n\nWatch yellow go from #6 to #4 to #10 to #9. Three short passes and a goal."
            f"\n\n{n} {scope}. {v['wins']} wins, {v['clean_wins']} of them without conceding.")
    reply = ("The simulator helped coach the passing. I replayed two options from the same position and compared "
             "goals, turnovers and who received the ball. For the last fine-tune, the model saw 480 labeled "
             "pass choices mixed with 480 examples of earlier football decisions.")
    check(max(len(post),len(reply))<=275,"Draft grew too long for a single post")
    (dest/"x-post.txt").write_text(post+"\n")
    (dest/"x-follow-up.txt").write_text(reply+"\n")
    print(selection["confirmation"],n,v["wins"],v["clean_wins"],flush=True)


if __name__=="__main__":
    main()
