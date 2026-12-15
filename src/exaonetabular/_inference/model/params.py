"""Model parameters grouped by network stage.

All tensors use single precision on the model's device and retain the
checkpoint layout. Linear weights have shape ``(outputs, inputs)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Protocol

from exaonetabular._inference.common import PrecisionConfig, StageDims

if TYPE_CHECKING:  # pragma: no cover
    import torch

    from exaonetabular._inference.model.attention import Block, ColumnLayer

__all__ = ["CellParameters", "ContextParameters", "PassModel", "TokenParameters"]


class CellParameters(NamedTuple):
    """Parameters of the cell embedding stage."""

    #: ``A`` ``(Nc, E)``: role ``column-scale/tokens``
    column_tokens: torch.Tensor
    #: ``G`` ``(Nr, E)``: role ``row/tokens``
    row_tokens: torch.Tensor
    #: ``Wv`` ``(E, P)``, ``bv`` ``(E,)``: roles ``cell/value/*``
    value_weight: torch.Tensor
    value_bias: torch.Tensor
    #: ``Phi`` ``(P, F)``, ``U`` ``(E, 2F)``: roles ``cell/periodic-numerical/*``
    numeric_frequencies: torch.Tensor
    numeric_weight: torch.Tensor
    #: roles ``cell/periodic-categorical/*``
    categorical_frequencies: torch.Tensor
    categorical_weight: torch.Tensor
    #: ``Wr`` ``(E, 8P)``: role ``cell/rank/weight``
    rank_weight: torch.Tensor
    #: ``Wn`` ``(E, P)``: role ``cell/missing/weight``
    missing_weight: torch.Tensor
    #: Cell label projection: one input per class or one scalar regression input.
    label_weight: torch.Tensor
    label_bias: torch.Tensor


class TokenParameters(NamedTuple):
    """Parameters of the column stage and the row stage."""

    #: per layer: summary-step block, output-step block, learned summary vectors
    column_layers: tuple[ColumnLayer, ...]
    #: per layer: the row block (rotary, gated-log scaling)
    row_blocks: tuple[Block, ...]
    #: ``Wg`` ``(W, H*W)``, ``bg`` ``(W,)``: roles ``column-scale/weight``, ``column-scale/bias``
    scale_weight: torch.Tensor
    scale_bias: torch.Tensor
    #: ``rho`` ``(W,)``: role ``row/final-norm/gain``
    row_gain: torch.Tensor


class ContextParameters(NamedTuple):
    """Parameters of the in-context stage and the output head."""

    blocks: tuple[Block, ...]
    #: role ``context/final-norm/gain``
    final_gain: torch.Tensor
    #: Context label projection: one input per class or one scalar regression input.
    label_weight: torch.Tensor
    label_bias: torch.Tensor
    #: role ``head/norm/gain``
    head_gain: torch.Tensor
    #: roles ``head/hidden-in/weight`` ``(2D, D)``, ``head/hidden-out/weight`` ``(D, 2D)``
    head_hidden_in: torch.Tensor
    head_hidden_out: torch.Tensor
    #: Head output projection: one output per class or per quantile.
    head_output_weight: torch.Tensor
    head_output_bias: torch.Tensor
    dims: StageDims
    device: torch.device


class PassModel(Protocol):
    """Model parameters and settings required by the pass runner."""

    @property
    def device(self) -> torch.device: ...

    @property
    def precision(self) -> PrecisionConfig: ...

    @property
    def dims(self) -> StageDims: ...

    @property
    def cell(self) -> CellParameters: ...

    @property
    def tokens(self) -> TokenParameters: ...

    @property
    def context(self) -> ContextParameters: ...
