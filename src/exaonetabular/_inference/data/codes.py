"""Encode class labels for problems that exceed the model's class capacity.

Each code table maps the classes to integer labels from 0 to 9 for each
code word. For each class, the decoder averages the log-probabilities
over the code words that distinguish that class.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from exaonetabular._inference.planning import intsearch as _intsearch

__all__ = [
    "PreparedTable",
    "decode",
    "draw_table",
    "num_code_words",
    "prepare_table",
    "recode",
    "select_candidate",
]

#: Outputs of the head (class capacity ``C``); the last axis of the scores.
_CAPACITY = 10
#: Distinguished classes per code word (symbols ``0 .. 8``).
_WIDTH = _CAPACITY - 1
#: Symbol shared by all pooled classes of a code word.
_POOL = _CAPACITY - 1
_CANDIDATES = 50
_COMPARED_UP_TO = 200
#: Largest pairwise-equality block (elements) built at once by the comparison.
_PAIR_CHUNK = 1 << 27
#: Largest agreement count kept in one byte.
_BYTE_MAX = 255
_LONG = torch.int64


def _count_locally(classes: int) -> int:

    if classes <= _CAPACITY:
        return 1
    digits = 0
    power = 1
    while power < classes:
        power *= 10
        digits += 1
    return max(-(-classes // _WIDTH), 4 * digits)


def num_code_words(classes: int) -> int:
    """Determine the number of code words for the given class count."""
    try:
        return _intsearch.code_word_count(classes)
    except NotImplementedError:
        return _count_locally(classes)


def _check_classes(classes: object) -> int:
    if type(classes) is bool or not isinstance(classes, int):
        raise ValueError(f"classes must be an int, got {type(classes).__name__}")
    if classes < 1:
        raise ValueError(f"classes must be >= 1, got {classes}")
    return int(classes)


def _generate(
    classes: int,
    words: int,
    count: int,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    slots = _WIDTH * words
    rounds = -(-slots // classes)
    key_size = rounds * count * 2 * classes
    noise = torch.rand(
        key_size + count * words * _WIDTH, generator=generator, device=device, dtype=torch.float64
    )
    # Per round two independent uniform key rows: plane 0 chooses the completion
    # of a straddling code word, plane 1 orders the rest of the round.
    keys = noise[:key_size].view(rounds, count, 2, classes)
    order = torch.empty((rounds, count, classes), dtype=torch.int64, device=device)
    sorted_keys = torch.empty((count, classes), dtype=torch.float64, device=device)
    for r in range(rounds):
        ordering = keys[r, :, 1]
        left = (r * classes) % _WIDTH
        if r and left:
            completion = keys[r, :, 0]
            # The leftover classes may not complete their own code word.
            completion.scatter_(1, order[r - 1, :, classes - left :], 2.0)
            head = torch.topk(completion, _WIDTH - left, dim=1, largest=False, sorted=False).indices
            ordering.scatter_(1, head, -1.0)
        torch.sort(ordering, dim=1, out=(sorted_keys, order[r]))
    sequence = order.transpose(0, 1).reshape(count, rounds * classes)
    members = sequence[:, :slots].view(count, words, _WIDTH)
    symbols = noise[key_size:].view(count, words, _WIDTH).argsort(dim=-1)
    tables = torch.full((count, words, classes), _POOL, dtype=torch.int64, device=device)
    tables.scatter_(2, members, symbols)
    return tables


def _worst_agreement(candidates: torch.Tensor) -> torch.Tensor:
    """Find the largest pairwise agreement count for each candidate."""
    count, words, classes = candidates.shape
    step = max(1, min(words, _PAIR_CHUNK // max(1, count * classes * classes)))
    if step >= words and words <= _BYTE_MAX:
        same = candidates.unsqueeze(3) == candidates.unsqueeze(2)
        # Reinterpret (no copy) so that the reduction does not convert the block first.
        agree = same.view(torch.uint8).sum(1, dtype=torch.uint8)
        del same
    else:  # oversized stacks given to select: accumulate over slices of code words
        agree = torch.zeros((count, classes, classes), dtype=torch.int32, device=candidates.device)
        for start in range(0, words, step):
            part = candidates[:, start : start + step]
            agree += (part.unsqueeze(3) == part.unsqueeze(2)).view(torch.uint8).sum(1, dtype=torch.int32)
    agree.diagonal(dim1=1, dim2=2).zero_()
    return agree.amax(dim=(1, 2))


def select_candidate(candidates: torch.Tensor) -> int:
    """Return the index of the best candidate in the stack."""
    if candidates.dim() != 3:
        raise ValueError(f"candidates must have shape (M, T, n), got {tuple(candidates.shape)}")
    # argmin returns the first position among equal values: lowest position wins ties.
    return int(_worst_agreement(candidates).argmin().item())


def draw_table(
    classes: int,
    device: torch.device | str,
    generator: torch.Generator,
) -> torch.Tensor | None:
    """Draw an int64 code table of shape ``(T(n), n)`` on ``device``.

    Drawing advances the supplied generator without reseeding it. For ten
    or fewer classes, return ``None`` and leave the generator unchanged.
    """
    classes = _check_classes(classes)
    if classes <= _CAPACITY:
        return None
    words = num_code_words(classes)
    device = torch.device(device)
    count = _CANDIDATES if classes <= _COMPARED_UP_TO else 1
    tables = _generate(classes, words, count, device, generator)
    if count == 1:
        return tables[0]
    kept = _worst_agreement(tables).argmin()
    return tables.index_select(0, kept.view(1)).squeeze(0)


def _recode_general(
    table: torch.Tensor,
    words: Sequence[int] | torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Encode labels for the requested code-word positions in the given order."""
    if table.is_cuda:
        if isinstance(words, torch.Tensor):
            index = words
        else:
            index = torch.tensor(list(words), dtype=torch.int64, device=table.device)
        rows = table.index_select(0, index)
        if labels.dtype is _LONG:
            return torch.gather(rows, 1, labels.expand(rows.shape[0], -1))
        return rows.index_select(1, labels)
    positions = words.tolist() if isinstance(words, torch.Tensor) else words
    result = torch.empty((len(positions), labels.shape[0]), dtype=table.dtype)
    for j, word in enumerate(positions):
        torch.index_select(table[word], 0, labels, out=result[j])
    return result


def recode(
    table: torch.Tensor,
    words: int | Sequence[int] | torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Encode the labels using one or more code words."""
    kind = type(words)
    # Handle single words and contiguous ranges before the general case.
    if kind is int:
        if table.is_cuda and labels.dtype is _LONG:
            return table[words].take(labels)
        return table[words].index_select(0, labels)
    if kind is range and words.step == 1:
        start = words.start
        if not table.is_cuda:
            return table[start : words.stop].index_select(1, labels)
        if not start:
            rows = table.size(0)
            if words.stop >= rows:  # every code word: the common block
                if labels.dtype is _LONG:
                    return torch.gather(table, 1, labels.expand(rows, -1))
                return table.index_select(1, labels)
        if labels.dtype is _LONG:
            return table[start : words.stop, labels]
        return table[start : words.stop].index_select(1, labels)
    return _recode_general(table, words, labels)


def _class_counts(table: torch.Tensor) -> torch.Tensor:
    """Per class the number of code words in which it is distinguished, as float32 ``(n,)``."""
    return (table != _POOL).sum(0, dtype=torch.float32)


class PreparedTable:
    """Precomputed values for decoding scores with a single code table."""

    __slots__ = ("_counts", "_table")

    def __init__(self, table: torch.Tensor, counts: torch.Tensor) -> None:
        self._table = table
        self._counts = counts

    @property
    def table(self) -> torch.Tensor:
        return self._table

    def __repr__(self) -> str:
        words, classes = self._table.shape
        return f"PreparedTable(code_words={words}, classes={classes}, device={self._table.device})"


def prepare_table(table: torch.Tensor) -> PreparedTable:
    if table.dim() != 2:
        raise ValueError(f"table must have shape (T, n), got {tuple(table.shape)}")
    return PreparedTable(table, _class_counts(table))


def decode(scores: torch.Tensor, table: torch.Tensor | PreparedTable) -> torch.Tensor:
    """Combine code-word scores into float32 mean log-probabilities per class."""
    if type(table) is PreparedTable:
        codes = table._table
        counts = table._counts
    else:
        codes = table
        counts = _class_counts(codes)
    words, rows, _ = scores.shape
    # Promotion happens inside the kernel, before any arithmetic; an explicit
    # dtype keeps it in single precision under an ambient autocast as well.
    logp = torch.log_softmax(scores, dim=-1, dtype=torch.float32)
    # Pooled classes read the pool output: make it contribute nothing.
    logp.select(-1, _POOL).zero_()
    picked = torch.gather(logp, 2, codes.unsqueeze(1).expand(words, rows, codes.shape[1]))
    del logp
    out = picked.sum(0)
    del picked
    return out.div_(counts)
