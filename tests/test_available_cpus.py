"""available_cpus(): SLURM allocation wins; otherwise affinity, capped."""

import os

import pytest

from pygv.utils import pipe_utils
from pygv.utils.pipe_utils import available_cpus, UNMANAGED_CPU_CAP


def test_slurm_allocation_is_used_verbatim(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "24")
    assert available_cpus() == 24


def test_unmanaged_host_is_capped(monkeypatch):
    """A 72-core login node must not get 72 DataLoader workers."""
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.setattr(pipe_utils.os, "sched_getaffinity", lambda pid: set(range(72)),
                        raising=False)
    assert available_cpus() == UNMANAGED_CPU_CAP


def test_unmanaged_host_respects_affinity(monkeypatch):
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.setattr(pipe_utils.os, "sched_getaffinity", lambda pid: {0, 1},
                        raising=False)
    assert available_cpus() == 2
