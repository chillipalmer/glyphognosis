"""Ground truth must not reach the solver side."""

import ast
import json
from pathlib import Path

import glyphognosis

PKG = Path(glyphognosis.__file__).parent
SOLVER_SIDE = [PKG / "decipher", PKG / "stats", PKG / "hypotheses", PKG / "experiments" / "solver_phase.py"]


def _imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            names.add((node.module or "") + "|" + ",".join(a.name for a in node.names))
        elif isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
    return names


def test_solver_side_never_imports_evaluator_or_generator_truth():
    files = [p for s in SOLVER_SIDE for p in ([s] if s.is_file() else s.rglob("*.py"))]
    assert files
    for f in files:
        for imp in _imports(f):
            assert "evaluator" not in imp, f"{f} imports {imp}"
            assert "runner" not in imp, f"{f} imports {imp}"
            assert "synth" not in imp, f"{f} imports {imp}"


def test_solver_input_contains_no_truth(tmp_path):
    from glyphognosis.experiments.runner import ExperimentConfig, run_experiment

    rec = run_experiment(ExperimentConfig(seed=0, n_inscriptions=80, n_reference_texts=300, restarts=2,
                                          iters=500, null_runs=1), tmp_path)
    truth = json.loads((tmp_path / "evaluator" / "truth.json").read_text())
    solver_files = {p.name for p in (tmp_path / "solver_input").iterdir()}
    assert solver_files == {"dev.json", "val.json", "reference_text.json", "params.json"}
    blob = " ".join(p.read_text() for p in (tmp_path / "solver_input").iterdir() if p.name != "reference_text.json")
    # original sign ids (S###) and inscription ids (SYN####) must not appear
    for orig in truth["key"]["sign_map"]:
        assert f'"{orig}"' not in blob
    for orig in truth["key"]["inscription_map"]:
        assert orig not in blob
    assert "sign_values" not in blob and "language_config" not in blob
    # reference text is units only, no sign ids
    ref = json.loads((tmp_path / "solver_input" / "reference_text.json").read_text())
    assert not any(u.startswith("G") and u[1:].isdigit() for t in ref for w in t for u in w)
    # test split untouched by solver
    assert not (tmp_path / "solver_input" / "test.json").exists()
