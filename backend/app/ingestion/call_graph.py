"""
Extracts function CALLS from an AST (as opposed to parser.py, which
extracts function DEFINITIONS). This is the data we need to build the
caller -> callee graph in Postgres for deterministic "where is X used"
/ "what does X call" queries.

Tree-sitter node names differ per language:
  Python:      call            with identifier or attribute child
  JS/TS:       call_expression with identifier or member_expression child

For `obj.method()` style calls we extract just "method" (the rightmost
identifier) since we don't do full type resolution — this is a known
simplification: a call graph by name match, not by resolved type. Good
enough for "who calls function named X" which is the common real question.
"""
from dataclasses import dataclass
from pathlib import Path

from app.ingestion.parser import _EXT_TO_LANGUAGE, _get_node_name
from tree_sitter import Parser

# call-expression node type per language
_CALL_NODE_TYPE = {
    ".py": "call",
    ".js": "call_expression",
    ".jsx": "call_expression",
    ".ts": "call_expression",
    ".tsx": "call_expression",
}

# the enclosing-scope node types we track as "caller" context
_SCOPE_NODE_TYPES = {
    ".py": {"function_definition", "class_definition"},
    ".js": {"function_declaration", "method_definition", "class_declaration"},
    ".jsx": {"function_declaration", "method_definition", "class_declaration"},
    ".ts": {"function_declaration", "method_definition", "class_declaration"},
    ".tsx": {"function_declaration", "method_definition", "class_declaration"},
}


@dataclass
class CallEdge:
    file_path: str
    caller: str          # name of the enclosing function ("<module>" if top-level)
    callee: str            # name of the function being called
    line: int               # line where the call happens


def _extract_callee_name(call_node, source_bytes: bytes) -> str | None:
    """
    Given a `call`/`call_expression` node, find the name being called.
    Handles both `foo()` (identifier) and `obj.foo()` (attribute/member
    expression) — for the latter we return just "foo".
    """
    first_child = call_node.children[0] if call_node.children else None
    if first_child is None:
        return None

    if first_child.type == "identifier":
        return source_bytes[first_child.start_byte:first_child.end_byte].decode("utf-8")

    if first_child.type in ("attribute", "member_expression"):
        # last identifier child is the actual method name: obj.foo -> foo
        identifiers = [
            c for c in first_child.children
            if c.type in ("identifier", "property_identifier")
        ]
        if identifiers:
            last = identifiers[-1]
            return source_bytes[last.start_byte:last.end_byte].decode("utf-8")

    return None


def extract_calls(repo_path: str, rel_file_path: str) -> list[CallEdge]:
    """
    Parses one file and returns every function call found, annotated
    with which enclosing function/method it was called FROM (the caller).
    Top-level calls (outside any function) use caller="<module>".
    """
    ext = Path(rel_file_path).suffix
    language = _EXT_TO_LANGUAGE.get(ext)
    if language is None:
        return []

    full_path = Path(repo_path) / rel_file_path
    try:
        source_bytes = full_path.read_bytes()
    except OSError:
        return []

    parser = Parser(language)
    tree = parser.parse(source_bytes)

    call_type = _CALL_NODE_TYPE[ext]
    scope_types = _SCOPE_NODE_TYPES[ext]
    edges: list[CallEdge] = []

    def walk(node, current_caller: str):
        # if entering a new function/method scope, update the "current caller"
        # for everything nested inside it
        next_caller = current_caller
        if node.type in scope_types and node.type not in ("class_definition", "class_declaration"):
            name = _get_node_name(node, source_bytes)
            if name:
                next_caller = name

        if node.type == call_type:
            callee = _extract_callee_name(node, source_bytes)
            if callee:
                edges.append(CallEdge(
                    file_path=rel_file_path,
                    caller=current_caller,
                    callee=callee,
                    line=node.start_point[0] + 1,
                ))

        for child in node.children:
            walk(child, next_caller)

    walk(tree.root_node, current_caller="<module>")
    return edges
