from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

ACTIVE_DIRS = [
    REPO_ROOT / "apps" / "backend",
    REPO_ROOT / "tools" / "kokos_model_code_checkpoint",
]


def _iter_active_py_files():
    for d in ACTIVE_DIRS:
        if not d.is_dir():
            continue
        for p in d.rglob("*.py"):
            if "__pycache__" in p.parts or "venv" in p.parts or ".venv" in p.parts:
                continue
            yield p


def test_no_unsafe_weights_only_false():
    offenders = []
    for path in _iter_active_py_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        if "weights_only=False" in text:
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, f"Found unsafe torch.load(..., weights_only=False) in: {offenders}"


def test_no_raw_pickle_or_unsafe_yaml_load():
    bad_patterns = ("pickle.load(", "pickle.loads(", "yaml.load(")
    offenders = []
    for path in _iter_active_py_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        for pat in bad_patterns:
            if pat in text:
                offenders.append(f"{path.relative_to(REPO_ROOT)}: {pat}")
    assert not offenders, f"Found unsafe deserialization calls: {offenders}"
