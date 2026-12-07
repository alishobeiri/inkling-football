"""Review the timing of kicks against nearby pressure using the development matches."""
import json

from dotenv import load_dotenv
from football_loop import coach
from match_store import load_match, save
from test_circulation import OUT
from branch_guard_receiver import ROOT


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    folder = OUT / "release-clock/coaching"
    folder.mkdir(exist_ok=True)
    development = json.loads((OUT / "development.json").read_text())
    scores = {m: {k: v[k] for k in ("wins", "clean_wins", "goals_for", "goals_against", "actions")}
              for m, v in development.items()}
    instruction = (
        "Write at most 45 words of tactics specifically for the decision AFTER our carrier has slowed "
        "while leading. We have a short pass to a player with an outlet. Wait or pass now are the available "
        "buttons. The native kick has a median five-tick wind-up (about half a second). The new live "
        "warning says a defender may reach us during the wind-up; in development that happened in 5 of "
        "8 warned decisions. Inkling waited every time with the old wording. Waiting can also draw a "
        "challenger out. Use only observations shown. We cannot see the future. "
        "The earlier three full policies had these paired development outcomes: " + json.dumps(scores))
    save(folder / "input.json", dict(request=instruction))
    games = [load_match(OUT / "development/draw" / f"match-{s}.json") for s in (13168, 13170)]
    if not (folder / "fable.txt").exists():
        (folder / "fable.txt").write_text(coach(games, folder, instruction).strip() + "\n")
    for name in ("astra", "fable"):
        print(name, (folder / f"{name}.txt").read_text().strip(), flush=True)
