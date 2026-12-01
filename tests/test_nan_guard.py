"""
W1 (fail loudly): the NaN -> 1e-6 masking in the forward pass is gone.

Before, VAMPNet.forward / RevVAMPNet.forward rewrote NaN classifier outputs to
1e-6.  A diverged model then trained on constant outputs and converged to
VAMP-2 = 1.0 with exit code 0 (the PaiNN runs).  Now:

  * forward returns the NaN (it is not hidden);
  * fit() skips and counts non-finite batches and raises NonFiniteTrainingError
    after 3 in a row (default), which the pipeline does not catch;
  * isolated non-finite batches are tolerated, counted in history['nan_batches'];
  * on finite data the guard is passive - training is bit-identical with the
    guard disabled.

All of these fail on the pre-W1 code (no nan_guard module, forward masked).
"""

import math

import pytest
import torch
from torch_geometric.loader import DataLoader

from tests.test_training import SyntheticTimeLaggedDataset
from tests.test_warm_start import _make_vampnet, _make_rev_vampnet, _random_graph_batch


def _loader(n_samples=48, batch_size=8):
    torch.manual_seed(0)
    ds = SyntheticTimeLaggedDataset(n_samples=n_samples, num_nodes=6, node_dim=8, edge_dim=4)
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


def _inject_nan(model, bad_batches):
    """Poison the classifier output of selected TRAINING batches.

    Injected at the classifier (a forward hook), i.e. upstream of where the old
    code applied nan_to_num - so on the old code these batches were silently
    masked, exactly like a diverged encoder.  fit() calls the classifier twice
    per batch (t0, t1); evaluation runs in eval mode and is left alone.
    """
    bad = set(bad_batches)
    calls = {'n': 0}

    def hook(module, inputs, output):
        if not module.training:
            return output
        batch = calls['n'] // 2
        calls['n'] += 1
        return output * float('nan') if batch in bad else output

    model.classifier_module.register_forward_hook(hook)
    return model


def _fit(model, **kw):
    kw.setdefault('n_epochs', 1)
    return model.fit(train_loader=_loader(), test_loader=None, device='cpu',
                     save_dir=None, verbose=False, plot_scores=False, **kw)


# ---------------------------------------------------------------------------
# forward no longer masks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("make", [_make_vampnet, _make_rev_vampnet])
def test_forward_returns_nan_instead_of_masking_it(make):
    model = make(n_classes=3)
    model.eval()
    model.classifier_module.register_forward_hook(lambda m, i, o: o * float('nan'))
    probs, _ = model(_random_graph_batch())
    assert torch.isnan(probs).all(), (
        "forward() rewrote NaN outputs (old behaviour: nan_to_num(nan=1e-6)), "
        "which hides a diverged model")


# ---------------------------------------------------------------------------
# counted guard in VAMPNet.fit
# ---------------------------------------------------------------------------

def test_three_consecutive_nan_batches_abort_training():
    from pygv.vampnet.nan_guard import NonFiniteTrainingError

    model = _make_vampnet(n_classes=3)
    _inject_nan(model, {1, 2, 3})
    with pytest.raises(NonFiniteTrainingError, match="3 consecutive"):
        _fit(model)


def test_all_nan_run_cannot_finish_as_vamp2_one():
    """The PaiNN failure mode: every batch NaN.  Must raise, not return a score."""
    from pygv.vampnet.nan_guard import NonFiniteTrainingError

    model = _make_vampnet(n_classes=3)
    _inject_nan(model, range(10_000))
    with pytest.raises(NonFiniteTrainingError):
        _fit(model, n_epochs=3)


def test_isolated_nan_batches_are_skipped_and_counted():
    model = _make_vampnet(n_classes=3)
    _inject_nan(model, {0, 1, 3})  # never 3 in a row
    history = _fit(model)
    assert history['nan_batches'] == 3
    assert all(math.isfinite(s) for s in history['train_scores'])


def test_epoch_of_only_nan_batches_aborts_even_below_threshold():
    """Loader shorter than the threshold: an epoch with zero optimizer steps."""
    from pygv.vampnet.nan_guard import NonFiniteTrainingError

    model = _make_vampnet(n_classes=3)
    _inject_nan(model, {0, 1})
    with pytest.raises(NonFiniteTrainingError, match="no optimizer step"):
        model.fit(train_loader=_loader(n_samples=16, batch_size=8), test_loader=None,
                  n_epochs=1, device='cpu', save_dir=None, verbose=False,
                  plot_scores=False)


def test_nan_guard_message_keeps_the_audit_grep_string(capsys):
    """cluster_scripts/unicluster/audit.sh greps logs for 'NaN values detected'."""
    model = _make_vampnet(n_classes=3)
    _inject_nan(model, {0})
    _fit(model)
    assert 'NaN values detected' in capsys.readouterr().out


def test_guard_is_passive_on_healthy_training():
    """Same seed, guard on vs off: identical history and weights."""
    def run(max_nan):
        torch.manual_seed(123)
        model = _make_vampnet(n_classes=3)
        torch.manual_seed(7)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        hist = model.fit(train_loader=_loader(), test_loader=_loader(n_samples=16),
                         optimizer=opt, n_epochs=2, device='cpu', save_dir=None,
                         verbose=False, plot_scores=False,
                         max_consecutive_nan_batches=max_nan)
        return hist, {k: v.clone() for k, v in model.state_dict().items()}

    h_on, w_on = run(3)
    h_off, w_off = run(None)
    assert h_on['nan_batches'] == 0
    assert h_on['train_scores'] == h_off['train_scores']
    assert h_on['epoch_val_scores'] == h_off['epoch_val_scores']
    for k in w_on:
        assert torch.equal(w_on[k], w_off[k]), k


def test_non_finite_validation_score_aborts():
    from pygv.vampnet.nan_guard import NonFiniteTrainingError

    model = _make_vampnet(n_classes=3)
    model.evaluate = lambda loader, device=None: {
        'concat': float('nan'), 'perbatch_mean': float('nan'), 'perbatch_std': 0.0}
    with pytest.raises(NonFiniteTrainingError, match="validation"):
        model.fit(train_loader=_loader(), test_loader=_loader(n_samples=16),
                  n_epochs=1, device='cpu', save_dir=None, verbose=False,
                  plot_scores=False)


# ---------------------------------------------------------------------------
# RevVAMPNet.fit has the same guard
# ---------------------------------------------------------------------------

def test_rev_vampnet_fit_aborts_on_consecutive_nan_batches():
    from pygv.vampnet.nan_guard import NonFiniteTrainingError

    model = _make_rev_vampnet(n_classes=3)
    _inject_nan(model, range(10_000))
    with pytest.raises(NonFiniteTrainingError):
        _fit(model)


# ---------------------------------------------------------------------------
# the guard itself
# ---------------------------------------------------------------------------

def test_guard_counts_resets_and_raises():
    from pygv.vampnet.nan_guard import NaNBatchGuard, NonFiniteTrainingError

    g = NaNBatchGuard(max_consecutive=3, verbose=False)
    ok, bad = torch.ones(2), torch.tensor([1.0, float('nan')])
    assert not g.batch_is_finite(bad)
    assert not g.batch_is_finite(torch.tensor(float('inf')))
    assert g.batch_is_finite(ok)          # resets the run
    assert (g.total, g.consecutive) == (2, 0)
    g.batch_is_finite(bad)
    g.batch_is_finite(bad)
    with pytest.raises(NonFiniteTrainingError):
        g.batch_is_finite(bad)
    assert g.total == 5
