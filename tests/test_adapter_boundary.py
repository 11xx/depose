"""Model identifiers and family decisions belong to their adapter or catalog."""
import ast
import tomllib

import pytest

from support import REPOSITORY

PACKAGE = REPOSITORY / "src" / "ai_transcribe"
# These functions implement the native side of the installed worker protocol.
# The whole local package forms part of the installed runtime digest.
WORKER_CONTRACTS = {
    "families.py": {"compute_types", None},
    "worker.py": {"_versions", "run_worker"},
    "transformer_worker.py": {"language_code", "parse_request", "load_backend", "validate_pcm", "run_worker", "main"},
    "launch.py": {"launch_worker"},
    "models.py": {"_required"},
    "runtime.py": {"load_lock"},
    "snapshot.py": {"verify_snapshot", "borrow_snapshot"},
    "admission.py": {"admit_gpu"},
    "failures.py": {"load_problem"},
}
# A selector's public domain and a worker entry point's default are declarations.
OPERATOR_CHOICES = {"request.py": "REGION_ENGINES"}
FAMILY_COORDINATES = {"DEFAULT_ENGINE", "LANGUAGE_PROBE", "ALIGNMENT_ENGINE", "ALIGNER_MODEL",
                      "MAI_DIARIZATION_MODELS", "MODEL_PINS", "ENGINES"}


def catalog_names():
    data = tomllib.loads((PACKAGE / "catalog" / "catalog.toml").read_text())
    models = {row["model"] for key in ("local", "cloud") for row in data[key]}
    models.update(row["engine"] for row in data["local"] if "engine" in row)
    models.update(("faster-whisper", "qwen3-align"))
    return models


class Decisions(ast.NodeVisitor):
    def __init__(self, path, models):
        self.models = models
        self.families = {model.partition("/")[0] for model in models if "/" in model}
        self.worker_contracts = WORKER_CONTRACTS.get(path.name, ()) if path.parent == PACKAGE / "local" else ()
        self.operator_choice = OPERATOR_CHOICES.get(path.name) if path.parent == PACKAGE else None
        names = models | {model.partition("/")[2] for model in models}
        self.prefixes = {name[:i] for name in names for i, char in enumerate(name, 1) if char in "-/"}
        self.scope = None
        self.aliases = set()
        self.issues = set()

    def issue(self, node):
        self.issues.add((node.lineno, ast.unparse(node)))

    def visit_ImportFrom(self, node):
        if node.module and (node.module.startswith(("adapters", "catalog")) or node.module == "families"):
            self.aliases.update(alias.asname or alias.name for alias in node.names if alias.name in FAMILY_COORDINATES)

    def visit_Assign(self, node):
        if self.operator_choice and any(isinstance(t, ast.Name) and t.id == self.operator_choice
                                        for t in node.targets):
            return
        if self.coordinate(node.value):
            self.aliases.update(t.id for t in node.targets if isinstance(t, ast.Name))
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        prior, self.scope = self.scope, node.name
        for statement in node.body:
            self.visit(statement)
        self.scope = prior

    visit_AsyncFunctionDef = visit_FunctionDef

    def coordinate(self, node):
        return (isinstance(node, ast.Name) and node.id in self.aliases
                or isinstance(node, ast.Attribute) and node.attr in FAMILY_COORDINATES)

    def literal(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = self.literal(node.left), self.literal(node.right)
            if left is not None and right is not None:
                return left + right
        return None

    def model_literal(self, node):
        # Route selectors can name a model after the backend or runtime profile.
        value = self.literal(node)
        if value is not None and any(part in self.models for part in value.split(":")):
            self.issue(node)

    visit_Constant = model_literal

    def visit_BinOp(self, node):
        self.model_literal(node)
        self.generic_visit(node)

    def decision(self, node):
        for operand in ast.walk(node):
            if self.coordinate(operand):
                self.issue(operand)
            token = self.literal(operand)
            if token in self.families or token in self.prefixes:
                self.issue(operand)
        self.generic_visit(node)

    visit_Compare = decision
    visit_Match = decision

    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"startswith", "endswith", "match", "fullmatch"}:
            self.decision(node)
        elif not (isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"):
            self.generic_visit(node)

    def visit(self, node):
        if self.scope in self.worker_contracts:
            if self.scope is not None or not isinstance(node, (ast.Module, ast.FunctionDef)):
                return
        super().visit(node)


def violations(path, source, models):
    if path.relative_to(PACKAGE).parts[0] in {"adapters", "catalog"}:
        return set()
    check = Decisions(path, models)
    check.visit(ast.parse(source))
    return check.issues


def test_no_model_dispatch_outside_provider_owners():
    models = catalog_names()
    findings = [(path.relative_to(PACKAGE), line, expression)
                for path in PACKAGE.rglob("*.py")
                for line, expression in sorted(violations(path, path.read_text(), models))]
    assert not findings, findings


@pytest.mark.parametrize("source", [
    'if requested == "microsoft/mai-transcribe-2": pass',
    'if route.model.startswith("elevenlabs/"): pass',
    'if route.model.startswith("gpt-"): pass',
    'if route.model == "gpt-" + "transcribe": pass',
    'from .adapters.local import DEFAULT_ENGINE as family\nname = family\nif route.engine == name: pass',
])
def test_structural_guard_rejects_provider_decisions(source):
    assert violations(PACKAGE / "surface.py", source, catalog_names())
    assert not violations(PACKAGE / "adapters" / "openrouter.py", source, catalog_names())
