"""Where the data-bound integration tests find real trajectories.

The integration tests used to hardcode machine-specific paths (``/mnt/hdd/...``,
``/home/<user>/...``), so on any other machine they either skipped for an
unexplained reason or looked in a stranger's home directory. They now read one
root directory from the ``PYGV_TEST_DATA`` environment variable and skip with a
reason that says what to set when it is missing.

Expected layout under ``$PYGV_TEST_DATA`` (the layout of the dev-machine dataset
tree, so pointing the variable at it is all that is needed)::

    ab42/trajectories/red/topol.pdb
    ab42/trajectories/red/r1/traj0000.xtc ...
    NTL9/DESRES-Trajectory_NTL9-0-c-alpha/NTL9-0-c-alpha/NTL9.pdb
    NTL9/DESRES-Trajectory_NTL9-0-c-alpha/NTL9-0-c-alpha/NTL9-0-c-alpha-000.dcd ...

The self-contained end-to-end test (``tests/test_pipeline_e2e_synthetic.py``)
does not need any of this.
"""

import os
from typing import Optional, Tuple

ENV_VAR = "PYGV_TEST_DATA"

AB42_TRAJ_REL = os.path.join("ab42", "trajectories", "red", "r1")
AB42_TOP_REL = os.path.join("ab42", "trajectories", "red", "topol.pdb")
NTL9_DIR_REL = os.path.join("NTL9", "DESRES-Trajectory_NTL9-0-c-alpha", "NTL9-0-c-alpha")
NTL9_TRAJ_REL = NTL9_DIR_REL
NTL9_TOP_REL = os.path.join(NTL9_DIR_REL, "NTL9.pdb")


def data_root() -> Optional[str]:
    """The ``PYGV_TEST_DATA`` directory, or None when unset/empty."""
    root = os.environ.get(ENV_VAR, "").strip()
    return root or None


def dataset(traj_rel: str, top_rel: str, name: str) -> Tuple[str, str, bool, str]:
    """Resolve one dataset under the data root.

    Returns ``(traj_dir, topology, available, skip_reason)``. Paths are empty
    strings when the variable is unset, so nothing ever points at a guessed
    location.
    """
    root = data_root()
    if root is None:
        return "", "", False, (
            f"{ENV_VAR} is not set: these tests need real {name} trajectories. "
            f"Set {ENV_VAR} to a directory containing {traj_rel}/ and {top_rel} "
            f"(see tests/data_paths.py)."
        )
    traj_dir = os.path.join(root, traj_rel)
    top = os.path.join(root, top_rel)
    missing = [p for p, ok in ((traj_dir, os.path.isdir(traj_dir)), (top, os.path.isfile(top)))
               if not ok]
    if missing:
        return traj_dir, top, False, (
            f"{ENV_VAR}={root} does not contain the {name} data: missing "
            + ", ".join(missing)
        )
    return traj_dir, top, True, ""
