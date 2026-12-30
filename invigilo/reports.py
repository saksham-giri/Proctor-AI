"""How serious violations are, and the written summary of an attempt."""

SEVERITY = {'Phone detected': 3, 'Multiple people': 3,
            'No face visible': 2, 'Monitoring interrupted': 2, 'Speech / noise detected': 2}
# anything else, such as looking away, is 1
LEVELS = {1: 'low', 2: 'medium', 3: 'high'}
WEIGHTS = {1: 1, 2: 4, 3: 10}


def severity(kind):
    return LEVELS[SEVERITY.get(kind, 1)]


def attention_score(events):
    """
    Ranks attempts by how much they need a person to look at them. Long violations count
    for up to three times as much as brief ones, and dismissed ones don't count.
    It says nothing about whether the candidate cheated.
    """
    total = 0
    for e in events:
        if e['decision'] != 'dismissed':
            duration = (e['end'] or e['start']) - e['start']
            total += WEIGHTS[SEVERITY.get(e['kind'], 1)] * (1 + min(duration / 15, 2))
    return round(total)


def summarise(attempt, events):
    """A few plain sentences about an attempt, worked out from its events"""
    if not attempt['started_at']:
        return 'The candidate has not started the exam.'
    counted = [e for e in events if e['decision'] != 'dismissed']
    parts = []
    if attempt['ended_at']:
        minutes = max(1, round((attempt['ended_at'] - attempt['started_at']) / 60))
        parts.append(f"The attempt lasted about {minutes} minute{'s' * (minutes != 1)}.")
    if not events:
        parts.append('No violations were flagged.')
    elif not counted:
        parts.append(f'All {len(events)} flagged violations were dismissed on review.')
    else:
        totals = {}
        for e in counted:
            n, seconds = totals.get(e['kind'], (0, 0))
            totals[e['kind']] = (n + 1, seconds + (e['end'] or e['start']) - e['start'])
        ranked = sorted(totals.items(), key=lambda i: (-SEVERITY.get(i[0], 1), -i[1][1]))
        listed = '; '.join(f'{kind.lower()} ({n}x, {seconds:.0f} s in total)'
                           for kind, (n, seconds) in ranked[:4])
        parts.append(f"{len(counted)} potential violation{'s' * (len(counted) != 1)} flagged, "
                     f'most serious first: {listed}.')
        if len(ranked) > 4:
            parts.append(f'{len(ranked) - 4} other kinds were also flagged.')
    undecided = sum(e['decision'] is None for e in events)
    if undecided:
        parts.append(f"{undecided} flag{'s' * (undecided != 1)} still to be reviewed.")
    return ' '.join(parts)
