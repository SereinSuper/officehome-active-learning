"""Label-restricted reliability scores and conservative soft pseudo-label fitting."""
import sys
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
LEGACY = ROOT / 'experiments/05_lora_active_learning/src'
sys.path.insert(0, str(LEGACY))
from coupled_model import CONFIG, fit as supervised_fit
from adaptive_strategies import js_divergence
from strategies import entropy, cover

RULE = dict(confidence=0.8, class_reliability=0.7, prior_strength=10.0,
            source_smoothing=5.0, pseudo_per_class=64, pseudo_weight=0.25,
            pseudo_batch=32, candidate_multiplier=5)


def reliability(teacher, source_validation, source_truth, queried, queried_truth):
    """Only source validation and already purchased target labels enter this function."""
    classes = teacher.shape[1]
    predictions = teacher.argmax(1)
    correct = predictions[source_validation] == source_truth
    global_accuracy = float(correct.mean())
    counts = np.bincount(predictions[source_validation], minlength=classes)
    hits = np.bincount(predictions[source_validation], weights=correct, minlength=classes)
    prior = (hits + RULE['source_smoothing'] * global_accuracy) / (counts + RULE['source_smoothing'])
    counts = np.bincount(predictions[queried], minlength=classes)
    hits = np.bincount(predictions[queried], weights=(predictions[queried] == queried_truth), minlength=classes)
    return (RULE['prior_strength'] * prior + hits) / (RULE['prior_strength'] + counts)


def evidence(student, teacher, class_reliability):
    student_class = student.argmax(1)
    teacher_class = teacher.argmax(1)
    agreement = student_class == teacher_class
    confidence = np.minimum(student.max(1), teacher.max(1))
    reliability_value = class_reliability[teacher_class]
    quality = agreement * confidence * reliability_value
    eligible = agreement & (confidence >= RULE['confidence']) & (reliability_value >= RULE['class_reliability'])
    uncertainty = entropy(student) / np.log(student.shape[1])
    divergence = js_divergence(student, teacher) / np.log(2)
    query_score = (1 - quality) * (uncertainty + reliability_value * divergence)
    return quality, eligible, query_score


def query(features, pool, labeled, student, teacher, class_reliability, size=65):
    _, _, scores = evidence(student, teacher[pool], class_reliability)
    ranked = np.lexsort((pool, -scores))
    candidates = pool[ranked[:min(len(pool), RULE['candidate_multiplier'] * size)]]
    return cover(features, candidates, labeled, size, first=int(candidates[0]))


def pseudo_set(pool, student, teacher, class_reliability):
    quality, eligible, _ = evidence(student, teacher[pool], class_reliability)
    predicted = teacher[pool].argmax(1)
    positions = []
    for category in range(teacher.shape[1]):
        candidates = np.flatnonzero(eligible & (predicted == category))
        order = np.lexsort((pool[candidates], -quality[candidates]))
        positions.extend(candidates[order[:RULE['pseudo_per_class']]].tolist())
    positions = np.array(positions, dtype=np.int64)
    targets = ((student[positions] + teacher[pool[positions]]) * .5).astype(np.float32)
    return {'ids': pool[positions], 'targets': targets, 'weights': quality[positions].astype(np.float32)}


def fit(tail, tokens, frozen, known_labels, source, labeled, seed, initial, pseudo):
    # With no pseudo examples, dispatch to the exact archived supervised optimizer.
    if pseudo is None or not len(pseudo['ids']):
        return supervised_fit(tail, tokens, frozen, known_labels, source, labeled, seed, initial, 'lora')
    assert np.all(known_labels[np.r_[source, labeled]] >= 0)
    assert not np.intersect1d(pseudo['ids'], np.r_[source, labeled]).size
    assert np.all(known_labels[pseudo['ids']] == -1), 'Pseudo-label truth must be hidden from training'
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    head = nn.Linear(512, 65).cuda()
    head.load_state_dict(initial)
    for name, parameter in tail.named_parameters():
        parameter.requires_grad_(name in ['q_A', 'q_B', 'v_A', 'v_B'])
    groups = [{'params': head.parameters(), 'lr': CONFIG['head_lr']},
              {'params': [p for p in tail.parameters() if p.requires_grad], 'lr': CONFIG['lora_lr']}]
    optimizer = torch.optim.AdamW(groups, weight_decay=CONFIG['weight_decay'])
    supervised_rng = np.random.default_rng(seed)
    pseudo_rng = np.random.default_rng(seed + 909)
    pseudo_classes = pseudo['targets'].argmax(1)
    by_class = [np.flatnonzero(pseudo_classes == category) for category in np.unique(pseudo_classes)]
    rows = []
    torch.cuda.synchronize()
    started = time.perf_counter()
    tail.train()
    head.train()
    for epoch in range(CONFIG['epochs']):
        losses, source_losses, target_losses, pseudo_losses = [], [], [], []
        order = supervised_rng.permutation(source)
        for start in range(0, len(order), CONFIG['batch_per_domain']):
            src = order[start:start + CONFIG['batch_per_domain']]
            tar = supervised_rng.choice(labeled, len(src), replace=True)
            ids = np.r_[src, tar]
            pixels = torch.from_numpy(np.array(tokens[ids], copy=True)).cuda()
            scores = head(tail(pixels))
            truth = torch.as_tensor(known_labels[ids], device='cuda')
            sl = F.cross_entropy(scores[:len(src)], truth[:len(src)])
            tl = F.cross_entropy(scores[len(src):], truth[len(src):])
            selected_classes = pseudo_rng.integers(len(by_class), size=RULE['pseudo_batch'])
            positions = np.array([pseudo_rng.choice(by_class[k]) for k in selected_classes])
            pseudo_tokens = torch.from_numpy(np.array(tokens[pseudo['ids'][positions]], copy=True)).cuda()
            targets = torch.as_tensor(pseudo['targets'][positions], device='cuda')
            weights = torch.as_tensor(pseudo['weights'][positions], device='cuda')
            ul = (-(targets * F.log_softmax(head(tail(pseudo_tokens)), dim=1)).sum(1) * weights).mean()
            loss = .5 * (sl + tl) + RULE['pseudo_weight'] * ul
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group['params']], CONFIG['grad_clip'])
            optimizer.step()
            for values, value in zip([losses, source_losses, target_losses, pseudo_losses], [loss, sl, tl, ul]):
                values.append(float(value.detach()))
        rows.append(dict(epoch=epoch + 1, steps=len(losses), loss=float(np.mean(losses)),
                         source_loss=float(np.mean(source_losses)), target_loss=float(np.mean(target_losses)),
                         pseudo_loss=float(np.mean(pseudo_losses))))
    torch.cuda.synchronize()
    return head.eval(), rows, time.perf_counter() - started
