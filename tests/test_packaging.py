"""
Packaging contract (W2 in claude/TOOL_READINESS_PLAN.md).

Before pyproject.toml, setup.py declared neither torch nor torch_geometric,
requirements.txt disagreed with it, and ``python -m pygv`` did not exist.
These tests pin what a ``pip install .`` must deliver:

* every third-party module pygv imports at module level is a declared
  dependency, and every optional one (umap, pymol, networkx, torch_scatter)
  is both guarded by ``except ImportError`` and either declared as an extra
  or deliberately left out;
* no dependency on the torch_scatter family (the pure-torch fallback covers
  every call site);
* the ``pygvamp`` console script and ``python -m pygv`` both reach
  ``master_pipeline.main``;
* the HTML report templates ship as package data.

With PYGV_REQUIRE_INSTALLED=1 (set by CI) one more test asserts that the pygv
under test is the installed wheel, not the source checkout, so a packaging
mistake cannot hide behind the repo being on sys.path.
"""
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = pytest.importorskip("tomli")

import pygv

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "pygv"
PYPROJECT = REPO / "pyproject.toml"

# import name -> distribution name, where they differ
IMPORT_TO_DIST = {
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
    "umap": "umap-learn",
    "mpl_toolkits": "matplotlib",
    "pymol": "pymol-open-source-whl",
}

# Optional at runtime: must be imported under `except ImportError`.
# Value: the extra that provides it, or None when deliberately undeclared.
OPTIONAL_IMPORTS = {
    "umap": "umap",
    "pymol": "pymol",
    # visualizer.export_graph only; tells the user to pip install it
    "networkx": None,
    # compiled PyG extension; pure-torch fallback in pygv.utils.alternative_torch_scatter
    "torch_scatter": None,
}

SCATTER_FAMILY = {"torch_scatter", "torch_sparse", "torch_cluster",
                  "torch_spline_conv", "pyg_lib"}


def _norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _req_name(req):
    return _norm(re.split(r"[\s<>=!~;\[]", req.strip(), maxsplit=1)[0])


@pytest.fixture(scope="module")
def project():
    if not PYPROJECT.exists():
        pytest.fail("pyproject.toml missing: pygv has no PEP 621 metadata")
    with open(PYPROJECT, "rb") as f:
        return tomllib.load(f)["project"]


def _guarded(node, parents):
    """True if `node` sits in the body of a try whose handlers catch ImportError."""
    child = node
    for p in reversed(parents):
        if isinstance(p, ast.Try) and child in p.body:
            for h in p.handlers:
                names = []
                if h.type is None:
                    return True
                if isinstance(h.type, ast.Tuple):
                    names = [getattr(e, "id", "") for e in h.type.elts]
                else:
                    names = [getattr(h.type, "id", "")]
                if {"ImportError", "ModuleNotFoundError", "Exception"} & set(names):
                    return True
        child = p
    return False


def _third_party_imports():
    """{top-level module: [(file, lineno, guarded)]} for non-stdlib, non-pygv imports."""
    found = {}
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        def visit(node, parents):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module]
            for m in mods:
                top = m.split(".")[0]
                if top == "pygv" or top in sys.stdlib_module_names:
                    continue
                found.setdefault(top, []).append(
                    (str(path.relative_to(REPO)), node.lineno, _guarded(node, parents)))
            for child in ast.iter_child_nodes(node):
                visit(child, parents + [node])

        visit(tree, [])
    return found


def test_core_dependencies_declared(project):
    deps = {_req_name(r) for r in project["dependencies"]}
    for core in ("torch", "torch-geometric", "numpy", "matplotlib", "mdtraj"):
        assert core in deps, f"{core} not in [project].dependencies"


def test_every_import_is_declared(project):
    deps = {_req_name(r) for r in project["dependencies"]}
    extras = {name: {_req_name(r) for r in reqs}
              for name, reqs in project.get("optional-dependencies", {}).items()}
    problems = []
    for mod, sites in sorted(_third_party_imports().items()):
        dist = _norm(IMPORT_TO_DIST.get(mod, mod))
        if mod in OPTIONAL_IMPORTS:
            bare = [f"{f}:{n}" for f, n, g in sites if not g]
            if bare:
                problems.append(f"optional '{mod}' imported without ImportError guard at {bare}")
            extra = OPTIONAL_IMPORTS[mod]
            if extra is not None and dist not in extras.get(extra, set()):
                problems.append(f"optional '{mod}' should be in extra [{extra}]")
            if dist in deps:
                problems.append(f"optional '{mod}' must not be a core dependency")
        elif dist not in deps:
            problems.append(f"'{mod}' imported at {sites[0][0]}:{sites[0][1]} "
                            f"but '{dist}' is not a declared dependency")
    assert not problems, "\n".join(problems)


def test_no_torch_scatter_family_dependency(project):
    all_reqs = list(project["dependencies"])
    for reqs in project.get("optional-dependencies", {}).values():
        all_reqs += reqs
    declared = {_req_name(r) for r in all_reqs}
    assert not declared & {_norm(n) for n in SCATTER_FAMILY}
    for mod, sites in _third_party_imports().items():
        if mod in SCATTER_FAMILY:
            bare = [f"{f}:{n}" for f, n, g in sites if not g]
            assert not bare, f"unguarded {mod} import at {bare}"


def test_console_script_target(project):
    assert project["scripts"]["pygvamp"] == "pygv.pipe.master_pipeline:main"
    from pygv.pipe.master_pipeline import main
    assert callable(main)


def test_python_dash_m_pygv_help(tmp_path):
    # Run outside the repo so only the pygv this process imports is visible.
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(pygv.__file__).resolve().parent.parent)]
        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    proc = subprocess.run([sys.executable, "-m", "pygv", "--help"], cwd=tmp_path,
                          env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "--traj_dir" in proc.stdout


def test_report_templates_are_package_data():
    with open(PYPROJECT, "rb") as f:
        pkg_data = tomllib.load(f)["tool"]["setuptools"]["package-data"]["pygv.visualization"]
    tdir = SRC / "visualization"
    shipped = set()
    for pattern in pkg_data:
        shipped |= {p.relative_to(tdir) for p in tdir.glob(pattern)}
    present = {p.relative_to(tdir) for p in (tdir / "templates").rglob("*") if p.is_file()}
    assert present and present <= shipped, f"not shipped: {sorted(map(str, present - shipped))}"
    # and from wherever pygv is imported (the wheel, in CI)
    installed = Path(pygv.__file__).resolve().parent / "visualization" / "templates"
    assert (installed / "index.html").is_file()


@pytest.mark.skipif(os.environ.get("PYGV_REQUIRE_INSTALLED") != "1",
                    reason="only enforced in CI (PYGV_REQUIRE_INSTALLED=1)")
def test_pygv_under_test_is_installed_copy():
    here = Path(pygv.__file__).resolve()
    assert REPO not in here.parents, (
        f"pygv imported from the source tree ({here}); CI must test the installed wheel")
