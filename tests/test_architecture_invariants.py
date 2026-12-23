"""Permanent full-repo architecture invariant guards for qten.

Enforces:
- **Zero top-level runtime import cycles** across ALL leaf modules in ``src/qten/``.
- **Strict Core DAG** across ALL leaf modules in ``src/qten/`` once the explicitly
  documented compatibility façade edges and pre-existing Bilbao point-group table
  edges are classified separately (no cycle is ever silently hidden).
- Specific structural boundaries:
  - ``phys.spin`` / ``pointgroups.elements`` is strictly acyclic.
  - ``qten.wannier/*`` (8 leaf modules) is strictly acyclic; no leaf imports ``qten.wannier`` root.
  - ``qten.wannier.stencil`` has zero dependency on ``qten.pointgroups``.
  - ``qten.linalg`` (including ``__init__.py``) has zero dependency on ``qten.wannier``.
  - ``finite.py`` has zero reverse dependencies on magnetic/action/corep/wyckoff/residuals.
  - ``residuals.py`` never uses duck-typed ``hasattr(..., 'bind')``.
- Top-level acyclic API ``magnetic_little_group(action, k_index)`` matches ``action.little_group``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import qten
import qten.pointgroups as pg_pkg


def _qten_src_dir() -> Path:
    return Path(qten.__file__).resolve().parent


def _resolve_import_targets(mod_name: str, node: ast.AST) -> list[str]:
    targets: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            targets.append(alias.name)
    elif isinstance(node, ast.ImportFrom):
        level = node.level
        module = node.module or ""
        if level == 0:
            if module:
                targets.append(module)
                for alias in node.names:
                    targets.append(f"{module}.{alias.name}")
        else:
            base_parts = mod_name.split(".")[:-1]
            up = level - 1
            if up > len(base_parts):
                return []
            prefix = base_parts[: len(base_parts) - up]
            if module:
                full = ".".join([*prefix, module]) if prefix else module
                targets.append(full)
                for alias in node.names:
                    targets.append(f"{full}.{alias.name}")
            else:
                for alias in node.names:
                    full = ".".join([*prefix, alias.name]) if prefix else alias.name
                    targets.append(full)
    return targets


def _is_type_checking_if(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _tarjan_sccs(adj: dict[str, set[str]]) -> list[list[str]]:
    index = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    idx_map: dict[str, int] = {}
    low_map: dict[str, int] = {}
    sccs: list[list[str]] = []

    def strong(v: str) -> None:
        nonlocal index
        idx_map[v] = low_map[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(adj.get(v, ())):
            if w not in idx_map:
                strong(w)
                low_map[v] = min(low_map[v], low_map[w])
            elif w in on_stack:
                low_map[v] = min(low_map[v], idx_map[w])
        if low_map[v] == idx_map[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for v in sorted(adj):
        if v not in idx_map:
            strong(v)
    return sccs


def _build_qten_import_graph(*, include_inline: bool) -> dict[str, set[str]]:
    pkg_dir = _qten_src_dir()
    mod_map: dict[str, Path] = {}
    for py_file in sorted(pkg_dir.rglob("*.py")):
        if py_file.name == "__init__.py":
            continue
        rel = py_file.relative_to(pkg_dir).with_suffix("")
        mod_map[".".join(["qten", *rel.parts])] = py_file
    leaf_mods = set(mod_map)
    adj: dict[str, set[str]] = {m: set() for m in leaf_mods}

    def _visit_module(mod_name: str, stmts: list[ast.stmt], in_fn: bool) -> None:
        for st in stmts:
            if _is_type_checking_if(st):
                continue
            if isinstance(st, (ast.Import, ast.ImportFrom)):
                if not in_fn or include_inline:
                    for raw in _resolve_import_targets(mod_name, st):
                        cand = raw
                        while cand:
                            if cand in leaf_mods and cand != mod_name:
                                adj[mod_name].add(cand)
                                break
                            if "." not in cand:
                                break
                            cand = cand.rsplit(".", 1)[0]
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if include_inline:
                    _visit_module(mod_name, st.body, True)
            elif isinstance(st, ast.ClassDef):
                _visit_module(mod_name, st.body, in_fn)
            else:
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(st, attr, None)
                    if isinstance(sub, list):
                        _visit_module(mod_name, sub, in_fn)
                handlers = getattr(st, "handlers", None)
                if isinstance(handlers, list):
                    for h in handlers:
                        _visit_module(mod_name, h.body, in_fn)

    for mod_name, py_file in sorted(mod_map.items()):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        _visit_module(mod_name, tree.body, False)
    return adj


def _imported_pointgroup_modules(
    py_file: Path, *, include_type_checking: bool = False
) -> list[tuple[int, str, str]]:
    """Return ``(lineno, module_name, enclosing_qualname)`` for relative imports inside pointgroups."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: list[tuple[int, str, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: list[str] = []

        def visit_If(self, node: ast.If) -> None:
            if not include_type_checking:
                test = node.test
                if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
                    return
            self.generic_visit(node)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            if node.level == 1 and node.module:
                found.append(
                    (node.lineno, node.module, ".".join(self.scope) or "<module>")
                )

    _Visitor().visit(tree)
    return found


def test_full_qten_top_level_imports_have_zero_cycles() -> None:
    """Top-level runtime imports across ALL qten leaf modules must form a strict DAG."""
    top_sccs = _tarjan_sccs(_build_qten_import_graph(include_inline=False))
    assert top_sccs == [], f"Top-level import cycles in qten: {top_sccs}"


def test_full_qten_core_dag_separates_explicit_compatibility_facades() -> None:
    """Classify runtime cycles transparently: core DAG must have 0 cycles outside explicit shims.

    Explicitly tracked non-DAG runtime edges (never hidden):
    1. Public object-method compatibility façades (acyclic top-level alternatives exist:
       ``bind_symmetry`` and ``magnetic_little_group``):
       - ``qten.pointgroups.magnetic -> qten.pointgroups.action``
         (``PlacedMagneticPointGroup.bind``)
       - ``qten.pointgroups.magnetic_spacegroup -> qten.pointgroups.action``
         (``MagneticSpaceGroup.bind``)
       - ``qten.pointgroups.action -> qten.pointgroups.corep``
         (``BoundMagneticAction.little_group``)
    2. Pre-existing Bilbao point-group character/registry lookup table coupling:
       - ``qten.pointgroups.finite -> qten.pointgroups._characters``
       - ``qten.pointgroups.finite -> qten.pointgroups._registry``
    """
    full_adj = _build_qten_import_graph(include_inline=True)

    # Verify eliminated cycles stay gone in the full runtime graph
    full_sccs = _tarjan_sccs(full_adj)
    for comp in full_sccs:
        assert "qten.phys.spin" not in comp, f"spin/elements cycle reappeared: {comp}"
        assert not any(m.startswith("qten.wannier.") for m in comp), (
            f"qten.wannier subpackage cycle reappeared: {comp}"
        )
        assert "qten.linalg.symmetry" not in comp, (
            f"linalg.symmetry cycle reappeared: {comp}"
        )

    # Remove ONLY the explicitly classified compatibility/legacy edges and assert 0 SCCs remain
    explicit_non_core_edges = {
        ("qten.pointgroups.magnetic", "qten.pointgroups.action"),
        ("qten.pointgroups.magnetic_spacegroup", "qten.pointgroups.action"),
        ("qten.pointgroups.action", "qten.pointgroups.corep"),
        ("qten.pointgroups.finite", "qten.pointgroups._characters"),
        ("qten.pointgroups.finite", "qten.pointgroups._registry"),
    }
    core_adj: dict[str, set[str]] = {
        src: {dst for dst in dsts if (src, dst) not in explicit_non_core_edges}
        for src, dsts in full_adj.items()
    }
    core_sccs = _tarjan_sccs(core_adj)
    assert core_sccs == [], (
        f"Unexpected core runtime import cycles in qten: {core_sccs}"
    )


def test_finite_pointgroup_has_zero_reverse_dependencies() -> None:
    """Layer 0 (finite.py) must never import magnetic, spacegroup-magnetic, action, corep, or residuals."""
    pg_dir = Path(pg_pkg.__file__).resolve().parent
    imports = _imported_pointgroup_modules(
        pg_dir / "finite.py", include_type_checking=True
    )
    forbidden = {
        "magnetic",
        "magnetic_spacegroup",
        "action",
        "corep",
        "wyckoff",
        "msg_catalog",
        "residuals",
    }
    offenders = [(ln, mod, sc) for ln, mod, sc in imports if mod in forbidden]
    assert offenders == [], f"Reverse dependencies found in finite.py: {offenders}"


def test_magnetic_pointgroup_has_zero_circular_dependency_with_spacegroup() -> None:
    """Layer 1 (magnetic.py) must not import magnetic_spacegroup, corep, wyckoff, or residuals."""
    pg_dir = Path(pg_pkg.__file__).resolve().parent
    imports = _imported_pointgroup_modules(
        pg_dir / "magnetic.py", include_type_checking=True
    )
    forbidden = {"magnetic_spacegroup", "corep", "wyckoff", "msg_catalog", "residuals"}
    offenders = [(ln, mod, sc) for ln, mod, sc in imports if mod in forbidden]
    assert offenders == [], f"Forbidden imports in magnetic.py: {offenders}"

    runtime_action = [
        (ln, mod, sc)
        for ln, mod, sc in _imported_pointgroup_modules(
            pg_dir / "magnetic.py", include_type_checking=False
        )
        if mod == "action"
    ]
    assert all(
        sc == "PlacedMagneticPointGroup.bind" for _ln, _mod, sc in runtime_action
    ), f"Unexpected action imports in magnetic.py: {runtime_action}"


def test_magnetic_spacegroup_layer_boundaries() -> None:
    """Layer 2 (magnetic_spacegroup.py) depends downward on finite/magnetic, never on corep/wyckoff."""
    pg_dir = Path(pg_pkg.__file__).resolve().parent
    imports = _imported_pointgroup_modules(
        pg_dir / "magnetic_spacegroup.py", include_type_checking=True
    )
    forbidden = {"corep", "wyckoff", "msg_catalog", "residuals"}
    offenders = [(ln, mod, sc) for ln, mod, sc in imports if mod in forbidden]
    assert offenders == [], f"Forbidden imports in magnetic_spacegroup.py: {offenders}"

    runtime_action = [
        (ln, mod, sc)
        for ln, mod, sc in _imported_pointgroup_modules(
            pg_dir / "magnetic_spacegroup.py", include_type_checking=False
        )
        if mod == "action"
    ]
    assert all(sc == "MagneticSpaceGroup.bind" for _ln, _mod, sc in runtime_action), (
        f"Unexpected action imports in magnetic_spacegroup.py: {runtime_action}"
    )


def test_action_layer_top_level_dag_and_residuals_no_bind_hasattr() -> None:
    """Layer 3 (action.py) has zero unexpected inline imports; residuals uses bind_symmetry."""
    pg_dir = Path(pg_pkg.__file__).resolve().parent
    action_runtime = _imported_pointgroup_modules(
        pg_dir / "action.py", include_type_checking=False
    )
    inline_non_corep = [
        (ln, mod, sc)
        for ln, mod, sc in action_runtime
        if sc != "<module>"
        and not (mod == "corep" and sc == "BoundMagneticAction.little_group")
    ]
    assert inline_non_corep == [], (
        f"Unexpected inline imports in action.py: {inline_non_corep}"
    )

    residuals_src = (pg_dir / "residuals.py").read_text(encoding="utf-8")
    tree = ast.parse(residuals_src, filename="residuals.py")
    hasattr_bind = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "hasattr"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "bind"
    ]
    assert hasattr_bind == [], (
        f"Duck-typed hasattr(..., 'bind') found in residuals.py: {hasattr_bind}"
    )


def test_top_level_magnetic_little_group_matches_facade() -> None:
    """Acyclic top-level magnetic_little_group(action, k) matches action.little_group(k)."""
    import sympy as sy

    from qten.geometries import Lattice, Offset
    from qten.pointgroups import bind_symmetry, magnetic_little_group, pointgroup
    from qten.symbolics import HilbertSpace, U1Basis, brillouin_zone

    lat = Lattice(
        basis=sy.ImmutableDenseMatrix.eye(2),
        shape=(4, 4),
        unit_cell={"a": sy.ImmutableDenseMatrix([0, 0])},
    )
    bz = brillouin_zone(lat.dual)
    orb = HilbertSpace.new([U1Basis.new(Offset(sy.ImmutableDenseMatrix([0, 0]), lat))])
    grp = pointgroup("C2", plane="xy", spin="trivial")
    action = bind_symmetry(
        grp, bz, orb, fixpoint=Offset(sy.ImmutableDenseMatrix([0, 0]), lat)
    )

    lg_top = magnetic_little_group(action, 0)
    lg_method = action.little_group(0)
    assert lg_top.order == lg_method.order
    assert lg_top.unitary_group_indices == lg_method.unitary_group_indices
    assert lg_top.antiunitary_group_indices == lg_method.antiunitary_group_indices


def test_wannier_subpackage_dag_and_layer_boundaries() -> None:
    """Enforce qten.wannier/ subpackage boundaries and zero linalg -> wannier coupling."""
    src_dir = _qten_src_dir()
    wannier_dir = src_dir / "wannier"
    linalg_dir = src_dir / "linalg"
    assert wannier_dir.is_dir(), "qten.wannier must be a subpackage directory"
    assert not (src_dir / "wannier.py").exists(), (
        "Legacy flat qten/wannier.py must not exist"
    )
    assert not (src_dir / "_stencil.py").exists(), (
        "Legacy qten/_stencil.py must not exist"
    )
    assert not (src_dir / "_disentangle.py").exists(), (
        "Legacy qten/_disentangle.py must not exist"
    )

    expected_leaves = {
        "stencil",
        "_constraints",
        "_preconditioner",
        "_objective",
        "spread",
        "localization",
        "disentangle",
        "symmetric",
    }
    actual_leaves = {
        p.stem for p in wannier_dir.glob("*.py") if p.name != "__init__.py"
    }
    assert expected_leaves.issubset(actual_leaves), (
        f"Missing expected wannier leaf modules: {expected_leaves - actual_leaves}"
    )

    # 1. No leaf module in qten/wannier/ may import the package root qten.wannier
    root_offenders: list[tuple[str, int, str]] = []
    for py_file in sorted(wannier_dir.glob("*.py")):
        if py_file.name == "__init__.py":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "qten.wannier":
                        root_offenders.append((py_file.name, node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module == "qten.wannier":
                    root_offenders.append(
                        (py_file.name, node.lineno, "from qten.wannier")
                    )
                elif node.level == 1 and node.module is None:
                    root_offenders.append(
                        (py_file.name, node.lineno, "from . import ...")
                    )
    assert root_offenders == [], (
        f"Leaf modules inside qten/wannier/ must not import package root: {root_offenders}"
    )

    # 2. qten/wannier/stencil.py must have ZERO dependency on qten.pointgroups (even TYPE_CHECKING)
    stencil_tree = ast.parse(
        (wannier_dir / "stencil.py").read_text(encoding="utf-8"),
        filename="stencil.py",
    )
    pg_offenders: list[tuple[int, str]] = []
    for node in ast.walk(stencil_tree):
        for target in _resolve_import_targets("qten.wannier.stencil", node):
            if target == "qten.pointgroups" or target.startswith("qten.pointgroups."):
                pg_offenders.append((getattr(node, "lineno", 0), target))
    assert pg_offenders == [], (
        f"qten.wannier.stencil must not import pointgroups: {pg_offenders}"
    )

    # 3. qten/linalg/ (including __init__.py) must have ZERO dependency on qten.wannier
    linalg_offenders: list[tuple[str, int, str]] = []
    for py_file in sorted(linalg_dir.rglob("*.py")):
        rel = py_file.relative_to(src_dir).with_suffix("")
        mod_name = ".".join(["qten", *rel.parts])
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            for target in _resolve_import_targets(mod_name, node):
                if target == "qten.wannier" or target.startswith("qten.wannier."):
                    linalg_offenders.append(
                        (py_file.name, getattr(node, "lineno", 0), target)
                    )
    assert linalg_offenders == [], (
        f"qten.linalg must not import qten.wannier: {linalg_offenders}"
    )
