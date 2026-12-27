"""Token policies that use only the current request."""


def repeated_tail(tokens):
    size = len(tokens)
    if size < 144 or size % 8:
        return 0
    for period in range(1, min(128, size // 6) + 1):
        if tokens[-1] != tokens[-1 - period]:
            continue
        span = max(144, 6 * period)
        if tokens[-span:-period] == tokens[-span + period :]:
            return period
    return 0


def predict(history, depth):
    """Find the most recent continuation of the longest matching suffix."""
    best = 2
    found = None
    for i in range(len(history) - 2, 1, -1):
        if history[i] != history[-1]:
            continue
        size = 1
        while size <= i and size < 12 and history[i - size] == history[-1 - size]:
            size += 1
        if size > best:
            best, found = size, i
            if best == 12:
                break
    if found is None:
        return []
    width = min(depth, 2 if best == 3 else 4 if best < 6 else depth)
    return history[found + 1 : found + 1 + width]


def verify(draft, winners, stop):
    """Include the first correction or bonus token, then roll back unused inputs."""
    if len(winners) != len(draft) + 1:
        raise ValueError("Invalid verification length")
    matched = 0
    for i, token in enumerate(winners):
        if i == len(draft) or token != draft[i]:
            break
        matched += 1
        if token in stop:
            break
    return winners[: i + 1], matched, len(draft) - i
