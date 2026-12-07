"""Compare two training-time football action estimates using the current runners and ball movement."""
from demonstration_scout import scores, weights
from player_context import ACTION_KEYS, KEY_TO_ACTION
from team_motion import observe


def proposals(s, history, features):
    if s["mode"] != "normal" or s["ball"][0] >= .05:
        return None
    cfg = features["soft_defender"]
    original = features["demonstration_scout"]
    f = observe(s,history)
    old = weights(original["path"],original["sha256"])
    # The base adviser uses the first group of measurements in the larger motion description.
    source = {name:f[name] for name in old["fields"].tolist()}
    logits = scores(source, old)
    for key, value in zip(ACTION_KEYS, logits):
        f["usual "+key] = value
    model = weights(cfg["path"],cfg["sha256"])
    learned = scores(f, model)
    baseline = int(logits.argmax())
    other = int(learned.argmax())
    if baseline == other or learned[other] - learned[baseline] < cfg["minimum_gap"]:
        return None
    return ACTION_KEYS[baseline], ACTION_KEYS[other], f


def messages(game, index):
    rows = game["decisions"]
    s = rows[index]["state"]
    pair = proposals(s, rows[max(0,index-4):index], game["features"])
    if pair is None:
        return None
    usual, alternative, f = pair
    owner = ("their carrier" if s["possession"][0]==1 else "a loose ball" if s["possession"][0]==-1
             else "@ on the ball" if s["possession"]==[0,s["active"]] else "our teammate on the ball")
    position = "in our penalty area" if s["ball"][0]<-.69 and abs(s["ball"][1])<.23 else "in our half" if s["ball"][0]<0 else "near halfway"
    distance = "within 3 m" if f["distance from @ to ball"]<=3 else "3 to 8 m" if f["distance from @ to ball"]<=8 else "more than 8 m"
    text = (f"{owner.capitalize()} {position}. Ball {distance} from @. "
            f"@ is {'goal-side' if f['ball ahead of @']>=0 else 'farther from our goal than the ball'}. "
            f"An estimate from past defensive decisions and the movement of nearby players favours {alternative}={KEY_TO_ACTION[alternative].replace('_',' ')}. "
            f"The usual play is {usual}={KEY_TO_ACTION[usual].replace('_',' ')}. Choose the play for this situation.")
    return [{"role":"system","content":game["system_prompt"]},{"role":"user","content":text}]
