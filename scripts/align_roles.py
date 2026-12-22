"""Check source-role risk on independent real case histories, separately from typed decisions."""

import json
from collections import Counter, defaultdict

import numpy as np

from akasha_model.risk_bound import certificate

GRID = (0.8, 0.9, 0.95, 0.99)


def evaluate(stream, cuts, histories):
    activity_counts = defaultdict(Counter)
    prefix_counts = defaultdict(Counter)
    cohorts = [[], []]
    for events in stream:
        first, last = events[0][0], events[-1][0]
        if cuts[0] <= first and last < cuts[1]:
            for action, context, role in histories(events):
                activity_counts[action][role] += 1
                prefix_counts[action, context][role] += 1
        elif cuts[1] <= first and last < cuts[3]:
            cohorts[0].append(events)
        elif cuts[3] <= first and last < cuts[4]:
            cohorts[1].append(events)

    def predict(group):
        confidence, wrong = [], []
        for events in group:
            preds = []
            for action, context, role in histories(events):
                base = activity_counts[action]
                if len(base) < 2:
                    continue
                counts = prefix_counts[action, context]
                scores = {r: counts[r] + 10 * n / sum(base.values()) for r, n in base.items()}
                selected = max(scores, key=scores.get)
                preds.append((scores[selected] / sum(scores.values()), selected != role))
            # Each eligible case contributes once, including all its ambiguous events.
            if preds:
                confidence.append(min(p for p, _ in preds))
                wrong.append(any(v for _, v in preds))
        return np.array(confidence), np.array(wrong, dtype=bool)

    (cal, errors), (test, misses) = map(predict, cohorts)
    cut, bounds = certificate(cal, errors, GRID, alpha=0.05 / 3)
    take = test >= cut
    return dict(
        risk_cases=len(cal),
        risk_errors=int(errors.sum()),
        test_cases=len(test),
        test_errors=int(misses.sum()),
        threshold=cut,
        accepted=int(take.sum()),
        errors=int((take & misses).sum()),
        bounds=bounds,
    )


if __name__ == "__main__":
    from coadapt_events import cases, histories
    from foresight_data import PAYMENTS
    from foresight_data import ROOT as FORESIGHT
    from scaleup_transfer import DIGEST
    from scaleup_transfer import ROOT as SCALE
    from stream_data import FILES
    from stream_transfer import travel_cuts

    for name, args in [
        ("payments", (FORESIGHT / "payments.xes.gz", PAYMENTS)),
        ("domestic", (SCALE / "domestic.xes.gz", DIGEST)),
        ("travel", FILES["travel"]),
    ]:
        print(
            json.dumps(dict(process=name, **evaluate(cases(*args), travel_cuts(), histories))),
            flush=True,
        )
