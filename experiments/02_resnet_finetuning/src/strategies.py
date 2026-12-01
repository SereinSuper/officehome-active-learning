"""Label-blind batch acquisition on fixed normalized image features."""
import numpy as np


def entropy(probabilities):
    return -(probabilities * np.log(np.clip(probabilities, 1e-12, 1))).sum(axis=1)


def cover(features, candidate_indices, anchors, count, first=None):
    """Greedy farthest-first traversal, maintaining only one distance per candidate."""
    candidates = np.asarray(candidate_indices)
    candidate_features = features[candidates]
    distances = np.full(len(candidates), np.inf, dtype=np.float32)
    if len(anchors):
        for begin in range(0, len(anchors), 128):
            similarities = candidate_features @ features[np.asarray(anchors)[begin:begin+128]].T
            distances = np.minimum(distances, np.maximum(0, 2 - 2 * similarities).min(axis=1))
    selected = []
    available = np.ones(len(candidates), dtype=bool)
    if not len(anchors):
        if first is None:
            center = candidate_features.mean(axis=0)
            position = int(np.argmin(((candidate_features - center) ** 2).sum(axis=1)))
        else:
            position = int(np.flatnonzero(candidates == first)[0])
    for step in range(min(count, len(candidates))):
        if step or len(anchors):
            position = int(np.argmax(np.where(available, distances, -np.inf)))
        value = int(candidates[position])
        selected.append(value)
        available[position] = False
        delta = np.maximum(0, 2 - 2 * candidate_features @ features[value])
        distances = np.minimum(distances, delta)
    return np.array(selected, dtype=np.int64)


def select_batch(method, features, pool, labeled, probabilities, size, rng,
                 exploration_fraction=0.2, exploration_random=False):
    """Only current features/probabilities/queried IDs enter acquisition."""
    if len(pool) < size:
        raise ValueError("Pool too small for the requested batch")
    if method == "random":
        return np.sort(rng.choice(pool, size=size, replace=False))
    scores = entropy(probabilities)
    ranking = np.lexsort((pool, -scores))
    if method == "entropy":
        return pool[ranking[:size]]
    if method == "diversity":
        return cover(features, pool, labeled, size)
    candidate_ids = pool[ranking[:min(5 * size, len(pool))]]
    if method == "combined":
        return cover(features, candidate_ids, labeled, size, first=int(candidate_ids[0]))
    if method != "explore":
        raise ValueError(method)
    explore_count = int(round(size * exploration_fraction))
    exploit_count = size - explore_count
    exploit = cover(features, candidate_ids, labeled, exploit_count, first=int(candidate_ids[0]))
    remaining = pool[~np.isin(pool, exploit)]
    if exploration_random:
        exploration = rng.choice(remaining, size=explore_count, replace=False)
    else:
        anchors = np.concatenate((labeled, exploit))
        exploration = cover(features, remaining, anchors, explore_count)
    return np.concatenate((exploit, exploration))
