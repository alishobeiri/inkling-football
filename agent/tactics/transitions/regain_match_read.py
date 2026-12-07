"""Show Inkling a paired pass/carry menu and optionally its learned final-whistle effects."""
from forward_pass_value import predictions
from regain_pass_or_carry import context, opening


def wording(values):
    gf, ga, win, clean = values
    return (f"Similar hard-match replays estimate the effect of passing instead of carrying through full time: "
            f"{gf:+.2f} goals for, {ga:+.2f} goals against, {win*100:+.0f} percentage points winning, "
            f"{clean*100:+.0f} points winning without conceding.")


def offer(rows, index, original, config):
    if config.get('only_when_not_leading'):
        ours, theirs = rows[index]['state']['score']
        if ours > theirs:
            return
    tag = opening(rows, index, original, config['kick'])
    if tag is None:
        return
    # The one-off test has the same eligibility as the paired final-score data.
    # For the recurring prompt, a separate regain can trigger again after the cooldown.
    cooldown = config.get('cooldown_ticks')
    start = 0 if cooldown is None else max(0, index-cooldown+1)
    if any('regain_match_read' in rows[j] for j in range(index-1,start-1,-1)):
        return
    if delivery:=config.get('delivery_counts'):
        from regain_delivery_read import message
        return message(tag,delivery),tag
    estimate = None
    if head := config.get('head'):
        estimate = wording(predictions(tag['x'], head))
    return context(tag, estimate), tag
