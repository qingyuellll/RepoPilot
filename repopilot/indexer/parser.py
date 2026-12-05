"""Python 解析器：tree-sitter 优先，正则兜底。

为什么必须兜底：tree-sitter 的 wheel 在某些 Python/平台组合上装不上，
而"索引建不起来"会让整个项目在第一步就死。降级后精度下降但链路不断。
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .models import ParsedFile, Symbol, short_id

FUNC_RE = re.compile(r"^(\s*)(?:async\s+)?def\s+(\w+)\s*\(", re.M)
CLASS_RE = re.compile(r"^(\s*)class\s+(\w+)", re.M)
CALL_RE = re.compile(r"(?<![\w.])([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)*)\s*\(")
IMPORT_RE = re.compile(r"^\s*(?:from\s+([\w\.]+)\s+import|import\s+([\w\.]+))", re.M)
SKIP_CALLS = {
    "if", "for", "while", "return", "print", "len", "str", "int", "float", "dict",
    "list", "set", "tuple", "range", "super", "isinstance", "getattr", "setattr",
    "open", "sorted", "enumerate", "zip", "map", "filter", "any", "all", "sum",
    "min", "max", "abs", "round", "type", "hasattr", "format", "join", "append",
}

_parser = None
_parser_ready = False


def _get_parser():
    global _parser, _parser_ready
    if _parser_ready:
        return _parser
    _parser_ready = True
    try:
        import tree_sitter_python as tsp
        from tree_sitter import Language, Parser

        lang = Language(tsp.language())
        try:
            _parser = Parser(lang)          # tree-sitter >= 0.22
        except TypeError:                    # 旧版 API
            _parser = Parser()
            _parser.set_language(lang)
    except Exception:                        # noqa: BLE001
        _parser = None
    return _parser


def parser_backend() -> str:
    return "tree-sitter" if _get_parser() is not None else "regex"


def _first_line(text: str, limit: int = 160) -> str:
    line = text.splitlines()[0].strip() if text.splitlines() else ""
    return line[:limit]


def _docstring_from_lines(lines: list[str], start_idx: int, indent: str) -> str:
    for i in range(start_idx, min(start_idx + 3, len(lines))):
        s = lines[i].strip()
        if not s:
            continue
        if s.startswith(('"""', "'''")):
            body = s.lstrip('"\'').rstrip('"\'')
            if body:
                return body[:300]
            for j in range(i + 1, min(i + 4, len(lines))):
                if lines[j].strip():
                    return lines[j].strip().strip('"\'').rstrip('"\'')[:300]
        return ""
    return ""


def _parse_treesitter(parser, text: str, rel: str) -> ParsedFile:
    src = text.encode("utf-8")
    tree = parser.parse(src)
    root = tree.root_node
    lines = text.splitlines()

    def seg(node) -> str:
        return src[node.start_byte:node.end_byte].decode("utf-8", "replace")

    pf = ParsedFile(path=rel, sha1="", lang="python", text=text)
    stack: list[tuple[object, Symbol | None]] = []

    def visit(node, parent_sym: Symbol | None) -> None:
        ntype = node.type
        if ntype == "decorated_definition":
            for ch in node.children:
                if ch.type in ("function_definition", "class_definition"):
                    visit(ch, parent_sym)
            return
        if ntype in ("function_definition", "class_definition"):
            name_node = node.child_by_field_name("name")
            name = seg(name_node) if name_node else "anonymous"
            start = node.start_point[0] + 1
            end = node.end_point[0] + 1
            kind = "class" if ntype == "class_definition" else ("method" if parent_sym and parent_sym.kind == "class" else "function")
            qual = f"{parent_sym.name}.{name}" if parent_sym and parent_sym.kind == "class" else name
            node_text = seg(node)
            sym = Symbol(
                id=short_id(rel, qual, str(start)),
                file=rel, name=name, qualname=qual, kind=kind,
                start=start, end=end,
                signature=_first_line(node_text),
                docstring=_docstring_from_lines(lines, start, ""),
                parent=parent_sym.id if parent_sym and parent_sym.kind == "class" else None,
            )
            pf.symbols.append(sym)
            if ntype == "class_definition":
                supers = node.child_by_field_name("superclasses")
                if supers is not None:
                    for m in re.finditer(r"[A-Za-z_][\w\.]*", seg(supers)):
                        base = m.group(0).split(".")[-1]
                        if base and base not in ("object", "ABC", "Protocol"):
                            pf.inherits.append((qual, base))
            for ch in node.children:
                visit(ch, sym)
            return
        if ntype == "import_statement" or ntype == "import_from_statement":
            imp_seg = seg(node)
            for m in IMPORT_RE.finditer(imp_seg):
                mod = m.group(1) or m.group(2)
                if mod:
                    pf.imports.append((rel, mod.split(".")[0]))
        if ntype == "call":
            fn = node.child_by_field_name("function")
            if fn is not None:
                raw = seg(fn)
                callee = raw.split(".")[-1]
                if callee and callee not in SKIP_CALLS and not callee.startswith("_"):
                    caller = parent_sym.qualname if parent_sym else "<module>"
                    pf.calls.append((caller, callee))
        for ch in node.children:
            visit(ch, parent_sym)

    visit(root, None)
    return pf


def _parse_regex(text: str, rel: str) -> ParsedFile:
    lines = text.splitlines()
    pf = ParsedFile(path=rel, sha1="", lang="python", text=text)
    marks: list[tuple[int, str, str, int]] = []  # (line_no, kind, name, indent)
    for i, line in enumerate(lines, start=1):
        m = CLASS_RE.match(line)
        if m:
            marks.append((i, "class", m.group(2), len(m.group(1))))
            continue
        m = FUNC_RE.match(line)
        if m:
            marks.append((i, "function", m.group(2), len(m.group(1))))

    for idx, (ln, kind, name, indent) in enumerate(marks):
        end = len(lines)
        for j, line in enumerate(lines[ln:], start=ln + 1):
            if not line.strip():
                continue
            cur_indent = len(line) - len(line.lstrip())
            if cur_indent <= indent:
                end = j - 1
                break
        parent = None
        for k in range(idx - 1, -1, -1):
            pln, pkind, pname, pindent = marks[k]
            if pkind == "class" and pindent < indent and pln <= ln:
                parent = short_id(rel, pname, str(pln))
                qual = f"{pname}.{name}" if kind == "function" else name
                kind_final = "method" if kind == "function" else kind
                break
        else:
            qual = name
            kind_final = kind
        body = "\n".join(lines[ln - 1:end])
        pf.symbols.append(Symbol(
            id=short_id(rel, qual, str(ln)), file=rel, name=name, qualname=qual,
            kind=kind_final, start=ln, end=end,
            signature=_first_line(body),
            docstring=_docstring_from_lines(lines, ln, ""),
            parent=parent,
        ))

    for ln, kind, name, indent in marks:
        if kind != "class":
            continue
        m2 = re.search(r"class\s+\w+\s*\(([^)]*)\)", lines[ln - 1])
        if m2:
            for b in re.findall(r"[A-Za-z_][\w\.]*", m2.group(1)):
                base = b.split(".")[-1]
                if base not in ("object", "ABC", "Protocol"):
                    pf.inherits.append((name, base))

    for m in IMPORT_RE.finditer(text):
        mod = m.group(1) or m.group(2)
        if mod:
            pf.imports.append((rel, mod.split(".")[0]))

    seen: set[tuple[str, str]] = set()
    for m in CALL_RE.finditer(text):
        callee = m.group(1).split(".")[-1]
        if callee in SKIP_CALLS or callee.startswith("_"):
            continue
        line_no = text[: m.start()].count("\n") + 1
        caller = "<module>"
        for sym in sorted(pf.symbols, key=lambda s: s.start):
            if sym.start <= line_no <= sym.end:
                caller = sym.qualname
        if (caller, callee) not in seen:
            seen.add((caller, callee))
            pf.calls.append((caller, callee))
    return pf


def is_test_file(rel: str, text: str) -> bool:
    p = rel.lower()
    if "/test" in f"/{p}" or p.startswith("test_") or p.endswith("_test.py") or p.endswith("conftest.py"):
        return True
    return "def test_" in text


def parse_file(path: Path, root: Path) -> ParsedFile | None:
    if path.suffix != ".py":
        return None
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="replace")
    except OSError:
        return None
    rel = path.relative_to(root).as_posix()
    sha = hashlib.sha1(raw).hexdigest()
    parser = _get_parser()
    pf = _parse_treesitter(parser, text, rel) if parser is not None else _parse_regex(text, rel)
    pf.sha1 = sha
    pf.is_test = is_test_file(rel, text)
    return pf
