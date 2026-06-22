"""
Parses a source file with Tree-sitter and extracts function/method/class
level chunks. Each chunk = one retrievable unit later embedded in Qdrant.

Why chunk by function instead of fixed line counts?
Fixed-size chunks cut functions in half and lose semantic meaning.
Function-level chunks keep each chunk coherent and let us cite
"function X, lines 10-25" precisely in answers.
"""
from dataclasses import dataclass
from pathlib import Path

import tree_sitter_javascript as tsjs
import tree_sitter_python as tspython
import tree_sitter_typescript as tsts
from tree_sitter import Language, Parser

# --- one Parser per language, built once and reused ---
_PY_LANGUAGE = Language(tspython.language())
_JS_LANGUAGE = Language(tsjs.language())
_TS_LANGUAGE = Language(tsts.language_typescript())
_TSX_LANGUAGE = Language(tsts.language_tsx())

_EXT_TO_LANGUAGE = {
    ".py": _PY_LANGUAGE,
    ".js": _JS_LANGUAGE,
    ".jsx": _JS_LANGUAGE,
    ".ts": _TS_LANGUAGE,
    ".tsx": _TSX_LANGUAGE,
}

# Tree-sitter node types that count as a "chunk" worth indexing,
# per language. We deliberately keep this small (functions + classes).
_CHUNK_NODE_TYPES = {
    ".py": {"function_definition", "class_definition"},
    ".js": {"function_declaration", "method_definition", "class_declaration"},
    ".jsx": {"function_declaration", "method_definition", "class_declaration"},
    ".ts": {"function_declaration", "method_definition", "class_declaration"},
    ".tsx": {"function_declaration", "method_definition", "class_declaration"},
}


@dataclass
class CodeChunk:
    file_path: str          # relative path, e.g. "src/flask/app.py"
    name: str                # function/class name, e.g. "create_app"
    node_type: str           # "function_definition", "class_declaration", etc.
    start_line: int          # 1-indexed
    end_line: int
    code: str                 # the actual source text of this chunk


def _get_node_name(node, source_bytes: bytes) -> str | None:
    """Find the identifier child node (the function/class name)."""
    for child in node.children:
        if child.type in ("identifier", "property_identifier", "type_identifier"):
            return source_bytes[child.start_byte:child.end_byte].decode("utf-8")
    return None


def parse_file(repo_path: str, rel_file_path: str) -> list[CodeChunk]:
    """
    Parses one file and returns a list of CodeChunks (functions/classes found).
    Returns [] for unsupported extensions or files that fail to parse.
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

    wanted_types = _CHUNK_NODE_TYPES[ext]
    chunks: list[CodeChunk] = []

    def walk(node):
        if node.type in wanted_types:
            name = _get_node_name(node, source_bytes) or "<anonymous>"
            code = source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
            chunks.append(CodeChunk(
                file_path=rel_file_path,
                name=name,
                node_type=node.type,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                code=code,
            ))
            # Don't recurse into a function we already captured as a chunk,
            # EXCEPT classes — we still want methods inside classes found too.
            if node.type not in ("class_definition", "class_declaration"):
                return

        for child in node.children:
            walk(child)

    walk(tree.root_node)
    return chunks
