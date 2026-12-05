#!/usr/bin/env python
"""Is Villin's slowest learned process folding? (experiments/kinetics_validation.md §2)

Our 10-seed Villin t₂ (1.28 µs) is 1.88 ± 0.33× the two-state folding relaxation
time from Lindorff-Larsen 2011 (0.68 µs). This checks which learned process, if
any, is folding, by comparing it frame by frame with the Cα RMSD to the native
structure (PDB 2F4K).

Steps:
  rmsd     Cα RMSD of every frame to 2F4K (residues matched by number; the two
           norleucines are HETATM in the PDB). Writes rmsd_nm.npy and a histogram.
  analyse  (1) RMSD-only two-state kinetics with a dual cutoff (core sets: a
           transition counts only when the frame goes all the way from one core
           to the other), giving τ_f, τ_u and τ_relax on our frames, to compare
           with the literature.
           (2) For each seed: the Koopman estimate on its saved full-frame χ
           (pygv.utils.ck.estimate_koopman_op, as the reported ITS), eigenfunctions
           ψ_i(t) = χ(t)·v_i, their ITS, and the correlation of each ψ_i with
           RMSD and with the folded indicator. Also the mean RMSD and folded
           fraction per state.

Usage:
  villin_t2_check.py rmsd    --traj_dir D --top T --native 2F4K.pdb --out OUT
  villin_t2_check.py analyse --out OUT --fold A --unfold B SEED_DIR [...]
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

DT_NS = 0.2


def native_ca(pdb_path, resids):
    xyz = {}
    for line in open(pdb_path):
        if line.startswith(('ATOM', 'HETATM')) and line[12:16].strip() == 'CA':
            if line[16] not in (' ', 'A'):
                continue
            r = int(line[22:26])
            xyz.setdefault(r, [float(line[30:38]), float(line[38:46]), float(line[46:54])])
    missing = [r for r in resids if r not in xyz]
    if missing:
        raise SystemExit(f'native PDB lacks CA for residues {missing}')
    return np.array([xyz[r] for r in resids]) / 10.0  # Å -> nm


def cmd_rmsd(a):
    import mdtraj as md
    top = md.load_topology(a.top)
    ca = top.select('name CA')
    resids = [top.atom(i).residue.resSeq for i in ca]
    files = sorted(glob.glob(str(Path(a.traj_dir) / '*.dcd')))
    ref_xyz = native_ca(a.native, resids)
    ref = md.Trajectory(ref_xyz[None], top.subset(ca))
    out = []
    for f in files:
        t = md.load(f, top=a.top, atom_indices=ca)
        out.append(md.rmsd(t, ref))
        print(f, t.n_frames, flush=True)
    r = np.concatenate(out)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.save(Path(a.out) / 'rmsd_nm.npy', r)
    h, e = np.histogram(r, bins=60, range=(0, 1.2))
    print(f'{len(r)} frames, {len(ca)} CA, residues {resids[0]}-{resids[-1]}')
    for c, n in zip(0.5 * (e[1:] + e[:-1]), h):
        print(f'{c:.3f} {n:8d} ' + '#' * int(60 * n / h.max()))


def core_set_kinetics(r, fold, unfold):
    """Dual-cutoff two-state assignment: state persists until the other core is reached."""
    s = np.full(len(r), -1, dtype=np.int8)
    s[r <= fold] = 1
    s[r >= unfold] = 0
    first = np.flatnonzero(s >= 0)[0]
    # forward-fill (vectorised)
    idx = np.where(s >= 0, np.arange(len(s)), 0)
    np.maximum.accumulate(idx, out=idx)
    s = s[idx]
    s[:first] = s[first]
    change = np.flatnonzero(np.diff(s)) + 1
    bounds = np.concatenate([[0], change, [len(s)]])
    dwell = {0: [], 1: []}
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        if b0 == 0 or b1 == len(s):
            continue  # drop censored first/last dwell
        dwell[int(s[b0])].append((b1 - b0) * DT_NS / 1000)
    tf, tu = np.mean(dwell[0]), np.mean(dwell[1])
    return s, dict(n_fold=len(dwell[0]), n_unfold=len(dwell[1]), tau_f_us=tf, tau_u_us=tu,
                   tau_relax_us=tf * tu / (tf + tu), frac_folded=float(s.mean()))


def cmd_analyse(a):
    from pygv.utils.ck import estimate_koopman_op
    out = Path(a.out)
    r = np.load(out / 'rmsd_nm.npy')
    s, kin = core_set_kinetics(r, a.fold, a.unfold)
    print('RMSD core-set kinetics:', json.dumps(kin))
    res = dict(cutoffs_nm=[a.fold, a.unfold], rmsd_kinetics=kin, seeds={})
    for sd in a.seed_dirs:
        npz = sorted(Path(sd).glob('*/analysis_fullframe/*/kinetics_probs.npz'))[0]
        chi = np.load(npz)['probs'].astype(np.float64)
        assert len(chi) == len(r), (len(chi), len(r))
        st = chi.argmax(1)
        per_state = [dict(pop=float(chi[:, k].mean()),
                          mean_rmsd_nm=float(np.average(r, weights=chi[:, k])),
                          frac_folded=float(np.average(s, weights=chi[:, k])))
                     for k in range(chi.shape[1])]
        procs = {}
        for lag_ns in a.lags:
            lag = int(round(lag_ns / DT_NS))
            K = estimate_koopman_op(chi, lag)
            lam, V = np.linalg.eig(K)
            lam, V = np.real(lam), np.real(V)
            order = np.argsort(-np.abs(lam))
            rows = []
            for i in order[1:]:
                psi = chi @ V[:, i]
                its = -lag_ns / np.log(abs(lam[i])) / 1000 if 0 < abs(lam[i]) < 1 else float('nan')
                rows.append(dict(lambda_=float(lam[i]), its_us=its,
                                 corr_rmsd=float(np.corrcoef(psi, r)[0, 1]),
                                 corr_folded=float(np.corrcoef(psi, s)[0, 1])))
            procs[str(lag_ns)] = rows
        res['seeds'][str(sd)] = dict(states=per_state, processes=procs)
        p = procs[str(a.lags[-1])]
        print(Path(sd).name, ' | '.join(f"ITS {x['its_us']:.2f}us corrRMSD {x['corr_rmsd']:+.2f} corrFold {x['corr_folded']:+.2f}" for x in p))
        print('   states', ' '.join(f"[pop {x['pop']:.3f} rmsd {x['mean_rmsd_nm']:.2f} fold {x['frac_folded']:.2f}]" for x in per_state))
    (out / 'villin_t2_check.json').write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('rmsd')
    p.add_argument('--traj_dir', required=True)
    p.add_argument('--top', required=True)
    p.add_argument('--native', required=True)
    p.add_argument('--out', required=True)
    q = sub.add_parser('analyse')
    q.add_argument('seed_dirs', nargs='+')
    q.add_argument('--out', required=True)
    q.add_argument('--fold', type=float, required=True, help='folded core: RMSD <= this (nm)')
    q.add_argument('--unfold', type=float, required=True, help='unfolded core: RMSD >= this (nm)')
    q.add_argument('--lags', type=float, nargs='+', default=[20.0, 100.0])
    a = ap.parse_args()
    cmd_rmsd(a) if a.cmd == 'rmsd' else cmd_analyse(a)


if __name__ == '__main__':
    main()
