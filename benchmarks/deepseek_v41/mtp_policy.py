"""Speculative decisions depend only on the verified prefix and draft confidence."""


def commit(candidates, winners, remaining, stop=1):
    if len(winners) != len(candidates) + 1 or remaining < 1:
        raise ValueError("Invalid verification extent")
    accepted = []
    for i, token in enumerate(winners):
        accepted.append(token)
        if (
            token == stop
            or len(accepted) == remaining
            or i >= len(candidates)
            or token != candidates[i]
        ):
            break
    # Every emitted token consumed one verified input, starting with the anchor.
    return accepted


def width(confidences, depth, remaining, threshold):
    size = 0
    reach = 1.0
    for p in confidences[: min(depth, remaining - 1)]:
        if not 0 <= p <= 1:
            raise ValueError("Bad draft confidence")
        reach *= p
        if reach < threshold:
            break
        size += 1
    return size
