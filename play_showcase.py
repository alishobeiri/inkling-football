"""Play a complete Hard 11v11 match with the frozen showcase policy and verify the replay."""
import argparse

from hard_evals import CACHE, ROOT, check, identity, play_block, read, verified_game


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=690088759,help="Native kickoff seed (default: the highlight match)")
    args = parser.parse_args()
    if not 0<=args.seed<2**31:
        parser.error("Choose a seed from 0 through 2147483647")
    showcase = ROOT/"runs/showcase"
    selected = read(showcase/"selection.json")
    profile = ROOT/selected["player"]
    check(identity(profile)==selected["identity"],"The selected showcase player changed")
    dest = showcase/"replays"/selected["identity"]["features.json"][:12]/str(args.seed)
    play_block(profile,dest,[args.seed],CACHE)
    match = verified_game(dest,args.seed)
    print(f"Full time: Inkling {match['score'][0]} – {match['score'][1]} Hard CPU")
    print(dest/f"match-{args.seed}.json")


if __name__=="__main__":
    main()
