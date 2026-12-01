"""Tiny synthetic MD data for tests that need real files but no real data.

Writes a Calpha-only PDB and DCD trajectories of a short chain that hops between
two conformations (straight and kinked) as a two-state Markov chain, with
thermal-ish noise. Small enough to build in milliseconds and to train on in
seconds on CPU, structured enough that a 2-state VAMPNet has something to find.

DCD carries no usable time stamps through mdtraj, so callers pass the frame
spacing explicitly (``timestep`` in the dataset / pipeline config).
"""

import os

import numpy as np


def _conformations(n_res, bond=0.38):
    """Two Calpha geometries (nm): a gently curved chain and a strongly kinked one."""
    idx = np.arange(n_res)
    straight = np.stack([idx * bond, 0.05 * np.sin(idx), np.zeros(n_res)], axis=1)
    kinked = straight.copy()
    half = n_res // 2
    # Fold the second half back over the first: a large, unmistakable change
    # in the pairwise distances the graph is built from.
    angle = np.deg2rad(150.0)
    rot = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                    [np.sin(angle), np.cos(angle), 0.0],
                    [0.0, 0.0, 1.0]])
    pivot = straight[half]
    kinked[half:] = (straight[half:] - pivot) @ rot.T + pivot
    return straight.astype(np.float32), kinked.astype(np.float32)


def write_two_state_system(directory, n_files=2, n_frames=150, n_res=8,
                           p_stay=0.97, noise=0.02, seed=0, prefix="traj"):
    """Write ``topology.pdb`` and ``{prefix}_NNN.dcd`` files into ``directory``.

    Returns ``(topology_path, [trajectory paths], state_sequences)``.
    """
    import mdtraj as md

    os.makedirs(directory, exist_ok=True)
    rng = np.random.default_rng(seed)

    top = md.Topology()
    chain = top.add_chain()
    for _ in range(n_res):
        res = top.add_residue("ALA", chain)
        top.add_atom("CA", md.element.carbon, res)
    for i in range(n_res - 1):
        top.add_bond(top.atom(i), top.atom(i + 1))

    confs = _conformations(n_res)
    top_path = os.path.join(directory, "topology.pdb")
    md.Trajectory(confs[0][None], top).save_pdb(top_path)

    paths, sequences = [], []
    for f in range(n_files):
        s = int(rng.integers(2))
        seq = []
        for _ in range(n_frames):
            seq.append(s)
            if rng.random() > p_stay:
                s = 1 - s
        seq = np.array(seq)
        xyz = np.stack([confs[k] for k in seq])
        xyz = xyz + noise * rng.standard_normal(xyz.shape).astype(np.float32)
        path = os.path.join(directory, f"{prefix}_{f:03d}.dcd")
        md.Trajectory(xyz, top).save_dcd(path)
        paths.append(path)
        sequences.append(seq)
    return top_path, paths, sequences
