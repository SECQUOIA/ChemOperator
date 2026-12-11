"""Export the PhysicsNeMo PDE definitions used by reactor datasets.

The exporter reads the generator source with :mod:`ast` rather than
instantiating the PDEs.  This matters for PDEs whose coefficients are supplied
per simulation case: the exported equations retain those parameter names
instead of showing values from an arbitrary example case.

Run from anywhere with::

    python paper/export_nemo_pdes.py

By default this writes ``paper/Eqs/physicsnemo_pdes.txt`` and a LaTeX companion
at ``paper/Eqs/physicsnemo_pdes.tex``.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from collections.abc import Iterable

from sympy import Function, Symbol, exp, latex, sympify

ROOT = Path(__file__).resolve().parents[1]
# Each problem's ``dataset_generator.py`` sits in the ``experiments`` package.
GENERATORS = ROOT / "experiments" / "src" / "experiments"
DEFAULT_OUTPUT = Path(__file__).with_name("Eqs") / "physicsnemo_pdes.txt"
DEFAULT_LATEX_OUTPUT = DEFAULT_OUTPUT.with_suffix(".tex")


def _is_pde_class(node: ast.ClassDef, pde_aliases: set[str]) -> bool:
    """Return whether *node* directly derives from an imported PDE class."""
    return any(
        isinstance(base, ast.Name) and base.id in pde_aliases
        for base in node.bases
    )


def _pde_aliases(module: ast.Module) -> set[str]:
    """Find local names imported for ``physicsnemo.sym.eq.pde.PDE``."""
    aliases: set[str] = set()
    for node in module.body:
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.module != "physicsnemo.sym.eq.pde":
            continue
        for imported in node.names:
            if imported.name == "PDE":
                aliases.add(imported.asname or imported.name)
    return aliases


def _constructor(pde: ast.ClassDef) -> ast.FunctionDef | ast.AsyncFunctionDef:
    for node in pde.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "__init__"
        ):
            return node
    raise ValueError(f"PhysicsNeMo PDE {pde.name} has no __init__ method")


def _equation_assignment(
    constructor: ast.FunctionDef | ast.AsyncFunctionDef,
) -> ast.Assign | ast.AnnAssign:
    for node in ast.walk(constructor):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
            and target.attr == "equations"
            for target in targets
        ):
            return node
    raise ValueError("PDE constructor does not assign self.equations")


def _format_signature(constructor: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Render an ``__init__`` signature without its conventional ``self``."""
    arguments = ast.arguments(
        posonlyargs=list(constructor.args.posonlyargs),
        args=list(constructor.args.args),
        vararg=constructor.args.vararg,
        kwonlyargs=list(constructor.args.kwonlyargs),
        kw_defaults=list(constructor.args.kw_defaults),
        kwarg=constructor.args.kwarg,
        defaults=list(constructor.args.defaults),
    )
    positional = arguments.posonlyargs + arguments.args
    if positional and positional[0].arg == "self":
        if arguments.posonlyargs:
            arguments.posonlyargs = arguments.posonlyargs[1:]
        else:
            arguments.args = arguments.args[1:]
    stub = ast.FunctionDef(
        name="__init__",
        args=arguments,
        body=[ast.Pass()],
        decorator_list=[],
        returns=None,
        type_comment=None,
    )
    first_line = ast.unparse(ast.fix_missing_locations(stub)).splitlines()[0]
    return first_line.removeprefix("def __init__").removesuffix(":")


def _definitions_before(
    constructor: ast.FunctionDef | ast.AsyncFunctionDef,
    equations: ast.Assign | ast.AnnAssign,
) -> list[str]:
    """Return local symbolic definitions leading up to ``self.equations``."""
    definitions: list[str] = []
    for node in constructor.body:
        if node is equations:
            break
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
            for target in targets
        ):
            continue
        definitions.append(ast.unparse(node))
    return definitions


def _format_pde(path: Path, pde: ast.ClassDef) -> str:
    constructor = _constructor(pde)
    assignment = _equation_assignment(constructor)
    value = assignment.value
    if not isinstance(value, ast.Dict):
        raise ValueError(f"{path}:{pde.lineno}: self.equations must be a dict literal")

    lines = [
        f"PDE: {pde.name}",
        f"Source: {path.relative_to(ROOT)}:{pde.lineno}",
        f"Constructor parameters: {_format_signature(constructor)}",
    ]
    definitions = _definitions_before(constructor, assignment)
    if definitions:
        lines.extend(["", "Definitions:"])
        lines.extend(f"  {definition}" for definition in definitions)

    lines.extend(["", "Equations (residual = 0):"])
    for key, expression in zip(value.keys, value.values, strict=True):
        if key is None:
            raise ValueError(
                f"{path}:{value.lineno}: dictionary unpacking is unsupported"
            )
        try:
            name = ast.literal_eval(key)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"{path}:{key.lineno}: equation names must be string literals"
            ) from exc
        if not isinstance(name, str):
            raise ValueError(f"{path}:{key.lineno}: equation name is not a string")
        lines.append(f"  {name} = {ast.unparse(expression)} = 0")
    return "\n".join(lines)


def discover_pdes(generator_root: Path = GENERATORS) -> list[tuple[Path, ast.ClassDef]]:
    """Discover PDE subclasses in every reactor ``dataset_generator.py``."""
    discovered: list[tuple[Path, ast.ClassDef]] = []
    for path in sorted(generator_root.glob("*/dataset_generator.py")):
        module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        aliases = _pde_aliases(module)
        if not aliases:
            continue
        discovered.extend(
            (path, node)
            for node in module.body
            if isinstance(node, ast.ClassDef) and _is_pde_class(node, aliases)
        )
    return discovered


def render(pdes: Iterable[tuple[Path, ast.ClassDef]]) -> str:
    """Render all discovered equations as one deterministic text document."""
    sections = [_format_pde(path, pde) for path, pde in pdes]
    if not sections:
        raise ValueError(f"No PhysicsNeMo PDE classes found below {GENERATORS}")
    heading = "PhysicsNeMo PDEs used by chem_operator reactor datasets\n"
    return heading + "=" * len(heading.rstrip()) + "\n\n" + "\n\n".join(sections) + "\n"


def _sympy_expression(node: ast.AST, local_symbols: dict[str, object]) -> object:
    """Convert the source-expression subset used by PDEs into SymPy objects."""
    if isinstance(node, ast.Name):
        return local_symbols.get(node.id, Symbol(node.id))
    if isinstance(node, ast.Constant):
        return sympify(node.value)
    if isinstance(node, ast.Attribute):
        return Symbol(ast.unparse(node).replace(".", "_"))
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return -_sympy_expression(node.operand, local_symbols)
        if isinstance(node.op, ast.UAdd):
            return _sympy_expression(node.operand, local_symbols)
    if isinstance(node, ast.BinOp):
        left = _sympy_expression(node.left, local_symbols)
        right = _sympy_expression(node.right, local_symbols)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left**right
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "Symbol":
            return Symbol(ast.literal_eval(node.args[0]))
        if (
            isinstance(node.func, ast.Call)
            and isinstance(node.func.func, ast.Name)
            and node.func.func.id == "Function"
        ):
            function = Function(ast.literal_eval(node.func.args[0]))
            return function(
                *(
                    _sympy_expression(argument, local_symbols)
                    for argument in node.args
                )
            )
        if isinstance(node.func, ast.Name) and node.func.id == "Number":
            return _sympy_expression(node.args[0], local_symbols)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "diff":
            dependent = _sympy_expression(node.func.value, local_symbols)
            arguments = tuple(
                _sympy_expression(argument, local_symbols)
                for argument in node.args
            )
            return dependent.diff(*arguments)
        if isinstance(node.func, ast.Name) and node.func.id == "exp":
            return exp(_sympy_expression(node.args[0], local_symbols))
    raise ValueError(
        "Unsupported expression in SymPy conversion: "
        f"{ast.dump(node, include_attributes=False)}"
    )


def _bind_symbolic_target(
    target: ast.AST,
    value: object,
    local_symbols: dict[str, object],
) -> None:
    """Bind simple or tuple assignment targets in a constructor symbol table."""
    if isinstance(target, ast.Name):
        local_symbols[target.id] = value
        return
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, tuple):
        for child, child_value in zip(target.elts, value, strict=True):
            _bind_symbolic_target(child, child_value, local_symbols)


def _constructor_symbols(
    constructor: ast.FunctionDef | ast.AsyncFunctionDef,
    equations: ast.Assign | ast.AnnAssign,
) -> dict[str, object]:
    """Resolve coordinate and field declarations needed by SymPy derivatives."""
    local_symbols: dict[str, object] = {}
    for node in constructor.body:
        if node is equations:
            break
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value_node = node.value
        is_declaration = (
            isinstance(value_node, ast.Call)
            and (
                isinstance(value_node.func, ast.Name)
                and value_node.func.id == "Symbol"
                or isinstance(value_node.func, ast.Call)
                and isinstance(value_node.func.func, ast.Name)
                and value_node.func.func.id == "Function"
            )
        ) or (
            isinstance(value_node, ast.Tuple)
            and all(
                isinstance(item, ast.Call)
                and isinstance(item.func, ast.Name)
                and item.func.id == "Symbol"
                for item in value_node.elts
            )
        )
        if not is_declaration:
            continue
        if isinstance(value_node, ast.Tuple):
            value = tuple(
                _sympy_expression(item, local_symbols)
                for item in value_node.elts
            )
        else:
            value = _sympy_expression(value_node, local_symbols)
        for target in targets:
            _bind_symbolic_target(target, value, local_symbols)
    return local_symbols


def _symbol_names_for_latex(expression: object) -> dict[Symbol, str]:
    """Keep multiword source identifiers intact in SymPy's LaTeX output."""
    def display_name(name: str) -> str:
        if len(name) == 1:
            return name
        if name.startswith("q") and name[1:].isdigit():
            return rf"q_{{{name[1:]}}}"
        return rf"\mathrm{{{name.replace('_', r'\_')}}}"

    return {
        symbol: display_name(symbol.name)
        for symbol in expression.free_symbols
    }


def render_latex(pdes: Iterable[tuple[Path, ast.ClassDef]]) -> str:
    """Render all discovered residual equations as a LaTeX fragment."""
    sections: list[str] = [
        "% Generated by paper/export_nemo_pdes.py; do not edit by hand.",
    ]
    count = 0
    for path, pde in pdes:
        constructor = _constructor(pde)
        assignment = _equation_assignment(constructor)
        if not isinstance(assignment.value, ast.Dict):
            raise ValueError(
                f"{path}:{pde.lineno}: self.equations must be a dict literal"
            )
        sections.extend(
            [
                "",
                f"% {path.relative_to(ROOT)}:{pde.lineno}",
                rf"\subsection*{{{pde.name}}}",
                r"\begin{align}",
            ]
        )
        local_symbols = _constructor_symbols(constructor, assignment)
        equations: list[str] = []
        for key, expression in zip(
            assignment.value.keys, assignment.value.values, strict=True
        ):
            if key is None or not isinstance(ast.literal_eval(key), str):
                raise ValueError(f"{path}:{key.lineno}: invalid equation name")
            name = ast.literal_eval(key)
            label = name.replace("_", r"\_")
            symbolic_expression = _sympy_expression(expression, local_symbols)
            rendered_expression = latex(
                symbolic_expression,
                symbol_names=_symbol_names_for_latex(symbolic_expression),
            )
            equations.append(
                rf"  \mathcal{{R}}_{{\mathrm{{{label}}}}} &="
                f" {rendered_expression} = 0"
            )
            count += 1
        sections.append((r" \\" + "\n").join(equations))
        sections.append(r"\end{align}")
    if count == 0:
        raise ValueError(f"No PhysicsNeMo equations found below {GENERATORS}")
    return "\n".join(sections) + "\n"


def export(
    output: Path = DEFAULT_OUTPUT,
    latex_output: Path = DEFAULT_LATEX_OUTPUT,
) -> tuple[Path, Path]:
    """Discover and write text and LaTeX reactor PhysicsNeMo equations."""
    pdes = discover_pdes()
    output = Path(output)
    latex_output = Path(latex_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    latex_output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(pdes), encoding="utf-8")
    latex_output.write_text(render_latex(pdes), encoding="utf-8")
    return output, latex_output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"destination text file (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--latex-output",
        type=Path,
        default=DEFAULT_LATEX_OUTPUT,
        help=f"destination LaTeX file (default: {DEFAULT_LATEX_OUTPUT})",
    )
    args = parser.parse_args()
    pdes = discover_pdes()
    output = Path(args.output)
    latex_output = Path(args.latex_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    latex_output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(pdes), encoding="utf-8")
    latex_output.write_text(render_latex(pdes), encoding="utf-8")
    print(
        f"Exported {len(pdes)} PhysicsNeMo PDE classes to {output} "
        f"and {latex_output}"
    )


if __name__ == "__main__":
    main()
