"""Do the public player skill ratings help Inkling choose passes in full matches?"""
import json
from math import cos, pi
import re
import shutil
import sys
from xml.etree import ElementTree

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT
from compare_numeric_pass_roles import qualifies
from compare_pass_roles_in_matches import BASE, OUT as PLAYERS
from compare_regain_first_headings import run
from match_store import save
from sampling_protocol import MENU_SUFFIX
from test_pass_value_by_receiver import OUT as TABLE

OUT = TABLE / "roster-in-context"
SEEDS = {"development": list(range(17725, 17745)), "confirmation": list(range(17745, 17765))}
SKILLS = ("technical_ballcontrol", "technical_shortpass", "technical_shot")


def roster():
    source = ROOT / ".deps/football/third_party/gfootball_engine/src/data"
    slots = re.findall(r"playerData.push_back\(new PlayerData\((\d+)", (source / "teamdata.cpp").read_text())
    profiles = (source / "playerdata.cpp").read_text()
    result = []
    for slot in slots:
        block = re.search(rf"case {slot}:(.*?)break;", profiles, re.S)[1]
        base = float(re.search(r"baseStat = ([\d.]+)", block)[1])
        age = int(re.search(r"age = (\d+)", block)[1])
        string = block.split("profileString =", 1)[1].split(";", 1)[0]
        xml = ElementTree.fromstring("<stats>" + "".join(re.findall(r'"([^"]*)"', string)) + "</stats>")
        # Equivalent to CalculateStat with the normal age curve in src/utils.cpp.
        age_factor = cos(min(1., abs(age-27)/13)*pi/2)
        scale = 2 * base * (.5 + .5 * age_factor) * 1.2
        ratings = [round(100 * min(1., max(.01, scale * float(xml.findtext(k))))) for k in SKILLS]
        result.append(ratings)
    assert len(set(slots)) == len(result) == 11
    return result


def player(mode):
    if mode == "usual":
        return BASE
    places = PLAYERS / "players/roles"
    if mode == "places":
        return places
    assert mode == "roster"
    dest = OUT / "player"
    dest.mkdir(exist_ok=True)
    features = json.loads((places / "features.json").read_text())
    config = features["passing_target_comparison"]
    assert config["show_places"] == "roles" and config["system"].endswith(MENU_SUFFIX)
    ratings = "  ".join(f"#{n} {touch}/{short}/{shoot}" for n,(touch,short,shoot) in enumerate(roster()))
    config["system"] = (config["system"].removesuffix(MENU_SUFFIX) +
        "\nPregame squad ratings out of 100 for first touch / short passing / shooting. "
        "Consider what each receiver can do from that part of the field if the pass reaches them.\n" +
        ratings + MENU_SUFFIX)
    frozen_json(dest / "features.json", features)
    for name in ("sampler-checkpoint.txt", "tactics.txt"):
        if not (dest / name).exists():
            shutil.copyfile(places / name, dest / name)
        assert (places / name).read_bytes() == (dest / name).read_bytes()
    return dest


def design():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT / "design.json", dict(seeds=SEEDS, skills=list(SKILLS), base_ratings=roster(),
        method="On the same twenty unused full medium fixtures compare the incumbent, the existing role-and-place pass menu, and that identical menu with public first-touch, short-passing and shooting ratings from the installed engine roster. Ratings are pregame abilities. Every arm keeps the same checkpoint, legal buttons, model-based shortlist and their order. Require the roster version to improve clean wins or concessions without worse wins, clean wins or goals against, and to retain at least 90 percent of goals scored, against both other arms. Confirm with the same three arms on another twenty unused seeds before official medium qualification."))
    player("roster")


def passes(stage):
    run(stage, ("usual", "places", "roster"), OUT, SEEDS, player)
    result = json.loads((OUT / (stage + ".json")).read_text())
    from compare_hard_archives import first_changes
    changes = first_changes(OUT/stage/"places", OUT/stage/"roster", SEEDS[stage])
    s = result["scores"]
    passed = bool(changes and all(qualifies(s["roster"], s[m]) for m in ("usual","places")))
    save(OUT / (stage + "-roster.json"), dict(passed=passed, changes_from_places=changes))
    return passed


if __name__ == "__main__":
    design()
    if sys.argv[1] == "matches" and passes("development") and passes("confirmation"):
        from qualify_defensive_trials import qualification
        from qualify_inkling import twenty_clean_wins
        path, medium = qualification(OUT / "confirmation/roster", "medium")
        save(OUT / "qualification.json", dict(path=str(path), result=medium))
        if medium["passed"] and twenty_clean_wins(medium["scores"]):
            path, hard = qualification(path, "hard")
            save(OUT / "hard-qualification.json", dict(path=str(path),result=hard))
