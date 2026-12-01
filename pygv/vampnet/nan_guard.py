"""Counted guard against non-finite training batches.

Until W1 (claude/TOOL_READINESS_PLAN.md) the model's forward pass rewrote NaN
classifier outputs to 1e-6.  A model whose encoder had diverged therefore kept
"training" on constant outputs, and its VAMP-2 converged to exactly 1.0 (the
trivial singular function) with exit code 0 - how the PaiNN runs were lost.

Now the forward pass returns what the network produced, and the training loops
ask this guard about every batch:

* a batch whose chi outputs or loss are NaN/inf is skipped (no backward, no
  optimizer step - exactly as a NaN *loss* was already skipped before), counted,
  and announced with a line containing "NaN values detected" (the string
  ``cluster_scripts/unicluster/audit.sh`` greps for);
* ``max_consecutive`` non-finite batches in a row abort training with
  :class:`NonFiniteTrainingError`, which the pipeline does not catch, so the
  CLI exits non-zero.

On a healthy run no batch is ever non-finite, so the guard only reads tensors
it was handed and changes nothing about the optimisation.
"""

import torch

DEFAULT_MAX_CONSECUTIVE_NAN_BATCHES = 3


class NonFiniteTrainingError(RuntimeError):
    """Training produced non-finite outputs/loss in too many consecutive batches."""


def _all_finite(*tensors) -> bool:
    for t in tensors:
        if t is None or not torch.is_tensor(t):
            continue
        if not bool(torch.isfinite(t).all()):
            return False
    return True


class NaNBatchGuard:
    """Count non-finite batches; raise after ``max_consecutive`` in a row.

    Parameters
    ----------
    max_consecutive : int
        Abort threshold. ``None`` or ``<= 0`` disables aborting (counting and
        warnings remain), for callers that deliberately want the old behaviour.
    verbose : bool
        Print a line for every non-finite batch.
    """

    def __init__(self, max_consecutive=DEFAULT_MAX_CONSECUTIVE_NAN_BATCHES, verbose=True):
        self.max_consecutive = max_consecutive
        self.verbose = verbose
        self.total = 0
        self.consecutive = 0
        self._total_at_last_epoch = 0

    def batch_is_finite(self, *tensors, where=""):
        """True if every tensor is finite. Otherwise count it (and maybe raise)."""
        if _all_finite(*tensors):
            self.consecutive = 0
            return True
        self.total += 1
        self.consecutive += 1
        if self.verbose:
            print(f"Warning: NaN values detected (non-finite outputs or loss) {where}; "
                  f"batch skipped ({self.consecutive} consecutive, {self.total} total)")
        if self.max_consecutive and self.max_consecutive > 0 \
                and self.consecutive >= self.max_consecutive:
            raise NonFiniteTrainingError(
                f"Training aborted: non-finite (NaN/inf) outputs or loss in "
                f"{self.consecutive} consecutive batches {where} "
                f"({self.total} non-finite batches in total). The model has "
                f"diverged; its scores would be meaningless (a NaN-masked run "
                f"converges to VAMP-2 = 1.0). Lower the learning rate, enable "
                f"gradient clipping, or check the input features.")
        return False

    def check_epoch_has_steps(self, n_steps, where=""):
        """Raise if an epoch took no optimizer step because every batch was non-finite.

        Covers loaders shorter than ``max_consecutive``: without it, an epoch of
        only skipped batches would report a train score of 0.0 and carry on.
        """
        skipped = self.total - self._total_at_last_epoch
        self._total_at_last_epoch = self.total
        if n_steps == 0 and skipped > 0:
            raise NonFiniteTrainingError(
                f"Training aborted: all {skipped} batches {where} had non-finite "
                f"(NaN/inf) outputs or loss; no optimizer step was taken.")

    def check_epoch_score(self, score, where=""):
        """Raise if an epoch-level validation score is non-finite.

        Model selection compares scores with ``>``/``<``; a NaN never compares
        true, so a NaN validation score would silently leave the model unsaved
        or keep a stale best model.
        """
        try:
            value = float(score)
        except (TypeError, ValueError):
            return
        if value != value or value in (float('inf'), float('-inf')):
            raise NonFiniteTrainingError(
                f"Training aborted: non-finite validation score ({value}) {where}.")
