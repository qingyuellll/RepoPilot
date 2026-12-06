"""多语言符号解析：tree-sitter 优先，正则兜底。

支持 Python / Java / C / Go。语言登记在 `repopilot/languages.py`；
这里只负责把源码变成 `ParsedFile`（符号、导入、调用、继承、测试标记）。

tree-sitter 的语法包是可选依赖：缺少某个语法包时该语言自动走正则解析。
两条路径输出同一种 `ParsedFile`，索引器、检索器与上下文打包不需要感知后端。
"""
from __future__ import annotations

import ast
import bisect
import hashlib
import importlib
import io
import re
import tokenize
from pathlib import Path

from ..languages import LANGUAGES, language_for_path
from .models import ParsedFile, Symbol, short_id

# 解析行为变化时递增，索引版本随之变化并触发全量重建。
PARSER_VERSION = 4

SKIP_CALLS = {
    "if", "for", "while", "switch", "catch", "return", "sizeof", "typeof", "alignof",
    "print", "printf", "println", "sprintf", "snprintf", "fprintf", "scanf",
    "len", "str", "int", "float", "dict", "list", "set", "tuple", "range",
    "super", "isinstance", "getattr", "setattr", "open", "sorted", "enumerate",
    "zip", "map", "filter", "any", "all", "sum", "min", "max", "abs", "round",
    "type", "hasattr", "format", "join", "append", "make", "new", "panic",
    "recover", "delete", "close", "copy", "strings", "context",
}

_PY_FUNC_RE = re.compile(r"^(\s*)(?:async\s+)?def\s+(\w+)\s*\(", re.M)
_PY_CLASS_RE = re.compile(r"^(\s*)class\s+(\w+)", re.M)
_PY_CALL_RE = re.compile(r"(?<![\w.])([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)*)\s*\(")
_PY_IMPORT_RE = re.compile(r"^\s*(?:from\s+([\w\.]+)\s+import|import\s+([\w\.]+))", re.M)

_JAVA_TYPE_RE = re.compile(
    r"^\s*(?:(?:public|protected|private|abstract|final|static|sealed|"
    r"non-sealed|strictfp)\s+)*(class|interface|enum|record)\s+(\w+)", re.M)
_JAVA_IMPORT_RE = re.compile(r"^\s*import\s+(?:static\s+)?([\w.*]+)\s*;", re.M)
_JAVA_METHOD_RE = re.compile(
    r"^\s*(?:(?:public|protected|private|static|final|abstract|synchronized|"
    r"native|default|strictfp)\s+)*(?:<[^>]+>\s+)?[\w<>\[\],.?&\s]+?\s+(\w+)\s*"
    r"\([^;{}]*\)\s*(?:throws\s+[^{]+)?\{", re.M)
_JAVA_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")

_C_FUNC_RE = re.compile(
    r"^(?!#)(?:[A-Za-z_][\w\s\*]*?)\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{", re.M)
_C_TYPE_RE = re.compile(r"^\s*(?:typedef\s+)?(struct|union|enum)\s+(\w+)\s*\{", re.M)
_C_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.M)
_C_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")

_GO_FUNC_RE = re.compile(r"^func\s+(\w+)\s*\(", re.M)
_GO_METHOD_RE = re.compile(r"^func\s*\(\s*\w+\s+\*?(\w+)\s*\)\s*(\w+)\s*\(", re.M)
_GO_TYPE_RE = re.compile(r"^type\s+(\w+)\s+(struct|interface)\s*\{", re.M)
_GO_IMPORT_SPEC_RE = re.compile(r'"([^"\n]+)"', re.M)
_GO_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")

_TS_PARSERS: dict[str, object | None] = {}
_TS_TRIED: set[str] = set()


# ---------------------------------------------------------------- tree-sitter 装载
def _ts_parser(lang: str):
    """按语言装载 tree-sitter 解析器；语法包缺失时返回 None。"""
    if lang in _TS_TRIED:
        return _TS_PARSERS.get(lang)
    _TS_TRIED.add(lang)
    parser = None
    spec = LANGUAGES.get(lang)
    if spec and spec.tree_sitter_module:
        try:
            module = importlib.import_module(spec.tree_sitter_module)
            from tree_sitter import Language, Parser

            language = Language(module.language())
            try:
                parser = Parser(language)          # tree-sitter >= 0.22
            except TypeError:                      # 旧版 API
                parser = Parser()
                parser.set_language(language)
        except Exception:                          # noqa: BLE001 - 语法包缺失即降级
            parser = None
    _TS_PARSERS[lang] = parser
    return parser


def parser_backend(lang: str = "python") -> str:
    return "tree-sitter" if _ts_parser(lang) is not None else "regex"


def parser_backends() -> dict[str, str]:
    return {name: parser_backend(name) for name in LANGUAGES}


# ---------------------------------------------------------------- 通用小工具
def _first_line(text: str, limit: int = 200) -> str:
    lines = text.splitlines()
    return lines[0].strip()[:limit] if lines else ""


def _signature_line(text: str, name: str, limit: int = 200) -> str:
    """签名行：跳过注解行，取真正含「名字 + 左括号」的那一行。"""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("@"):
            continue
        if name in stripped and "(" in stripped:
            return stripped[:limit]
    return _first_line(text, limit)


def _leading_comment(lines: list[str], start_line: int, markers: tuple[str, ...],
                     max_lines: int = 20) -> str:
    """取声明上方紧邻的注释块，作为符号说明。start_line 为 1-based。"""
    collected: list[str] = []
    index = start_line - 2
    while index >= 0 and len(collected) < max_lines:
        raw = lines[index]
        stripped = raw.strip()
        if not stripped:
            break
        if not (stripped.startswith(markers) or stripped.startswith("*")):
            break
        collected.append(stripped)
        index -= 1
    if not collected:
        return ""
    body: list[str] = []
    for line in reversed(collected):
        for marker in ("/**", "/*", "///", "//", "#", "*", "*/"):
            if line.startswith(marker):
                line = line[len(marker):].strip()
                break
        if line and line not in ("*/",):
            body.append(line)
    return " ".join(body)[:300]


def _py_docstring(lines: list[str], start_idx: int) -> str:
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


def _mask_python_noncode(text: str) -> str:
    """把 Python 字符串/注释替换成等长空白，行号与列号保持不变。"""
    lines = text.splitlines(keepends=True)
    if not lines:
        return text
    buf = [list(line) for line in lines]
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        for tok in tokens:
            if tok.type not in (tokenize.STRING, tokenize.COMMENT):
                continue
            (sr, sc), (er, ec) = tok.start, tok.end
            for row in range(sr, er + 1):
                if row - 1 >= len(buf):
                    break
                line = buf[row - 1]
                start = sc if row == sr else 0
                end = ec if row == er else len(line)
                for col in range(start, min(end, len(line))):
                    if line[col] not in "\r\n":
                        line[col] = " "
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return text
    return "".join("".join(line) for line in buf)


def _mask_clike(text: str, lang: str) -> str:
    """把 C 系语言的注释与字符串掩码成等长空白，保持行号列号不变。"""
    spec = LANGUAGES[lang]
    out = list(text)
    n = len(text)
    i = 0
    line_marker = spec.line_comment
    block = spec.block_comment
    quotes = spec.string_quotes
    while i < n:
        ch = text[i]
        if line_marker and text.startswith(line_marker, i):
            end = text.find("\n", i)
            end = n if end < 0 else end
            for k in range(i, end):
                if out[k] not in "\r\n":
                    out[k] = " "
            i = end
            continue
        if block and text.startswith(block[0], i):
            end = text.find(block[1], i + len(block[0]))
            end = n if end < 0 else end + len(block[1])
            for k in range(i, end):
                if out[k] not in "\r\n":
                    out[k] = " "
            i = end
            continue
        if lang == "java" and text.startswith('"""', i):
            end = text.find('"""', i + 3)
            end = n if end < 0 else end + 3
            for k in range(i, end):
                if out[k] not in "\r\n":
                    out[k] = " "
            i = end
            continue
        if any(text.startswith(q, i) for q in quotes if len(q) > 1):
            quote = next(q for q in quotes if len(q) > 1 and text.startswith(q, i))
            end = text.find(quote, i + len(quote))
            end = n if end < 0 else end + len(quote)
            for k in range(i, end):
                if out[k] not in "\r\n":
                    out[k] = " "
            i = end
            continue
        if ch in ('"', "'", "`") and (ch != "`" or spec.backtick_strings):
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == ch:
                    j += 1
                    break
                if text[j] == "\n" and ch != "`":
                    break
                j += 1
            for k in range(i, min(j, n)):
                if out[k] not in "\r\n":
                    out[k] = " "
            i = j
            continue
        i += 1
    return "".join(out)


def _scan_braced_end(code_lines: list[str], start_line: int) -> int:
    """从声明起始行按花括号配平找到结束行；未闭合时返回文件末尾。"""
    depth = 0
    opened = False
    for line_no in range(start_line, len(code_lines) + 1):
        line = code_lines[line_no - 1]
        depth += line.count("{") - line.count("}")
        if "{" in line:
            opened = True
        if opened and depth <= 0:
            return line_no
    return len(code_lines)


def _py_end_after_signature(code_lines: list[str], lines: list[str],
                            line_no: int, indent: int) -> int:
    depth = 0
    cursor = line_no
    while cursor <= len(lines):
        line = code_lines[cursor - 1] if cursor - 1 < len(code_lines) else ""
        depth += sum(line.count(ch) for ch in "([{")
        depth -= sum(line.count(ch) for ch in ")]}")
        if depth <= 0:
            break
        cursor += 1
    body_start = cursor + 1
    for row in range(body_start, len(lines) + 1):
        line = lines[row - 1]
        if not line.strip():
            continue
        if len(line) - len(line.lstrip()) <= indent:
            return row - 1
    return len(lines)


def _py_ast_ends(text: str) -> dict[tuple[str, int], int]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return {}
    spans: dict[tuple[str, int], int] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            end = getattr(node, "end_lineno", None)
            if end:
                spans[(node.name, node.lineno)] = int(end)
    return spans


def _owner_map(pf: ParsedFile, lines: list[str], callable_kinds: set[str]) -> list[str | None]:
    """按行预计算最内层可调用符号，用于给调用语句归属。"""
    owner: list[str | None] = [None] * (len(lines) + 2)
    for sym in sorted((s for s in pf.symbols if s.kind in callable_kinds),
                      key=lambda s: s.end - s.start):
        for ln in range(max(1, sym.start), min(sym.end, len(lines)) + 1):
            if owner[ln] is None:
                owner[ln] = sym.qualname
    return owner


# ---------------------------------------------------------------- Python
def _parse_python_ts(parser, text: str, rel: str) -> ParsedFile:
    src = text.encode("utf-8")
    tree = parser.parse(src)
    lines = text.splitlines()

    def seg(node) -> str:
        return src[node.start_byte:node.end_byte].decode("utf-8", "replace")

    pf = ParsedFile(path=rel, sha1="", lang="python", text=text)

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
            kind = "class" if ntype == "class_definition" else (
                "method" if parent_sym and parent_sym.kind == "class" else "function")
            qual = f"{parent_sym.name}.{name}" if parent_sym and parent_sym.kind == "class" else name
            node_text = seg(node)
            sym = Symbol(
                id=short_id(rel, qual, str(start)),
                file=rel, name=name, qualname=qual, kind=kind,
                start=start, end=end,
                signature=_first_line(node_text),
                docstring=_py_docstring(lines, start),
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
        if ntype in ("import_statement", "import_from_statement"):
            for m in _PY_IMPORT_RE.finditer(seg(node)):
                module = m.group(1) or m.group(2)
                if module:
                    pf.imports.append((rel, module))
        if ntype == "call":
            fn = node.child_by_field_name("function")
            if fn is not None:
                callee = seg(fn).split(".")[-1]
                if callee and callee not in SKIP_CALLS and not callee.startswith("_"):
                    caller = parent_sym.qualname if parent_sym else "<module>"
                    pf.calls.append((caller, callee))
        for ch in node.children:
            visit(ch, parent_sym)

    visit(tree.root_node, None)
    return pf


def _parse_python_regex(text: str, rel: str) -> ParsedFile:
    lines = text.splitlines()
    code = _mask_python_noncode(text)
    code_lines = code.splitlines()
    pf = ParsedFile(path=rel, sha1="", lang="python", text=text)
    marks: list[tuple[int, str, str, int]] = []
    for i, line in enumerate(code_lines, start=1):
        m = _PY_CLASS_RE.match(line)
        if m:
            marks.append((i, "class", m.group(2), len(m.group(1))))
            continue
        m = _PY_FUNC_RE.match(line)
        if m:
            marks.append((i, "function", m.group(2), len(m.group(1))))

    ast_ends = _py_ast_ends(text)
    for idx, (ln, kind, name, indent) in enumerate(marks):
        end = ast_ends.get((name, ln))
        if end is None:
            end = _py_end_after_signature(code_lines, lines, ln, indent)
        end = max(ln, min(end, len(lines)))
        parent = None
        qual = name
        kind_final = kind
        for k in range(idx - 1, -1, -1):
            pln, pkind, pname, pindent = marks[k]
            if pkind == "class" and pindent < indent and pln <= ln:
                parent = short_id(rel, pname, str(pln))
                qual = f"{pname}.{name}" if kind == "function" else name
                kind_final = "method" if kind == "function" else kind
                break
        body = "\n".join(lines[ln - 1:end])
        pf.symbols.append(Symbol(
            id=short_id(rel, qual, str(ln)), file=rel, name=name, qualname=qual,
            kind=kind_final, start=ln, end=end,
            signature=_first_line(body),
            docstring=_py_docstring(lines, ln),
            parent=parent,
        ))

    for ln, kind, name, _indent in marks:
        if kind != "class":
            continue
        m2 = re.search(r"class\s+\w+\s*\(([^)]*)\)", code_lines[ln - 1])
        if m2:
            for base in re.findall(r"[A-Za-z_][\w\.]*", m2.group(1)):
                base = base.split(".")[-1]
                if base not in ("object", "ABC", "Protocol"):
                    pf.inherits.append((name, base))

    for m in _PY_IMPORT_RE.finditer(code):
        module = m.group(1) or m.group(2)
        if module:
            pf.imports.append((rel, module))

    owner = _owner_map(pf, lines, {"function", "method"})
    newlines = [i for i, ch in enumerate(code) if ch == "\n"]
    seen: set[tuple[str, str]] = set()
    for m in _PY_CALL_RE.finditer(code):
        callee = m.group(1).split(".")[-1]
        if callee in SKIP_CALLS or callee.startswith("_"):
            continue
        line_start = code.rfind("\n", 0, m.start()) + 1
        if re.search(r"\b(?:def|class)\s+$", code[line_start:m.start()]):
            continue
        line_no = bisect.bisect_right(newlines, m.start()) + 1
        caller = owner[line_no] if line_no < len(owner) else None
        caller = caller or "<module>"
        if (caller, callee) not in seen:
            seen.add((caller, callee))
            pf.calls.append((caller, callee))
    return pf


# ---------------------------------------------------------------- Java
_JAVA_TYPE_KINDS = {
    "class_declaration": "class",
    "interface_declaration": "interface",
    "enum_declaration": "enum",
    "record_declaration": "record",
    "annotation_type_declaration": "annotation",
}


def _java_bases(node, src) -> list[str]:
    bases: list[str] = []
    for field in ("superclass", "interfaces"):
        child = node.child_by_field_name(field)
        if child is None:
            continue
        text = src[child.start_byte:child.end_byte].decode("utf-8", "replace")
        for match in re.finditer(r"[A-Za-z_][\w\.]*", text):
            name = match.group(0).split(".")[-1]
            if name and name not in ("Object", "extends", "implements"):
                bases.append(name)
    return bases


def _parse_java_ts(parser, text: str, rel: str) -> ParsedFile:
    src = text.encode("utf-8")
    tree = parser.parse(src)
    lines = text.splitlines()
    pf = ParsedFile(path=rel, sha1="", lang="java", text=text)

    def seg(node) -> str:
        return src[node.start_byte:node.end_byte].decode("utf-8", "replace")

    def add_type(node, enclosing: Symbol | None) -> Symbol:
        name_node = node.child_by_field_name("name")
        name = seg(name_node) if name_node else "anonymous"
        start = node.start_point[0] + 1
        end = node.end_point[0] + 1
        qual = f"{enclosing.qualname}.{name}" if enclosing else name
        sym = Symbol(
            id=short_id(rel, qual, str(start)), file=rel, name=name, qualname=qual,
            kind=_JAVA_TYPE_KINDS.get(node.type, "class"), start=start, end=end,
            signature=_signature_line(seg(node), name),
            docstring=_leading_comment(lines, start, ("/**", "/*", "//", "*")),
            parent=enclosing.id if enclosing else None,
        )
        pf.symbols.append(sym)
        for base in _java_bases(node, src):
            pf.inherits.append((qual, base))
        return sym

    def visit(node, class_sym: Symbol | None, owner: str) -> None:
        ntype = node.type
        if ntype in _JAVA_TYPE_KINDS:
            sym = add_type(node, class_sym)
            body = node.child_by_field_name("body")
            if body is not None:
                for ch in body.children:
                    visit(ch, sym, sym.qualname)
            return
        if ntype in ("method_declaration", "constructor_declaration"):
            name_node = node.child_by_field_name("name")
            name = seg(name_node) if name_node else "anonymous"
            start = node.start_point[0] + 1
            end = node.end_point[0] + 1
            qual = f"{class_sym.qualname}.{name}" if class_sym else name
            sym = Symbol(
                id=short_id(rel, qual, str(start)), file=rel, name=name, qualname=qual,
                kind="constructor" if ntype == "constructor_declaration" else "method",
                start=start, end=end,
                signature=_signature_line(seg(node), name),
                docstring=_leading_comment(lines, start, ("/**", "/*", "//", "*")),
                parent=class_sym.id if class_sym else None,
            )
            pf.symbols.append(sym)
            body = node.child_by_field_name("body")
            if body is not None:
                for ch in body.children:
                    visit(ch, class_sym, sym.qualname)
            return
        if ntype == "method_invocation":
            name_node = node.child_by_field_name("name")
            callee = seg(name_node) if name_node else ""
            if callee and callee not in SKIP_CALLS and not callee.startswith("_"):
                pf.calls.append((owner, callee))
        elif ntype == "object_creation_expression":
            type_node = node.child_by_field_name("type")
            if type_node is not None:
                callee = seg(type_node).split(".")[-1].split("<")[0].strip()
                if callee and callee not in SKIP_CALLS:
                    pf.calls.append((owner, callee))
        elif ntype == "import_declaration":
            raw = seg(node).strip()
            raw = re.sub(r"^import\s+", "", raw)
            raw = re.sub(r"^static\s+", "", raw)
            raw = raw.rstrip(";").strip()
            if raw:
                pf.imports.append((rel, raw))
        for ch in node.children:
            visit(ch, class_sym, owner)

    visit(tree.root_node, None, "<module>")
    return pf


def _parse_java_regex(text: str, rel: str) -> ParsedFile:
    lines = text.splitlines()
    code = _mask_clike(text, "java")
    code_lines = code.splitlines()
    pf = ParsedFile(path=rel, sha1="", lang="java", text=text)
    marks: list[tuple[int, str, str, int]] = []
    for i, line in enumerate(code_lines, start=1):
        m = _JAVA_TYPE_RE.match(line)
        if m:
            marks.append((i, m.group(1), m.group(2), len(line) - len(line.lstrip())))
    types = {(ln, name) for ln, _kind, name, _indent in marks}

    for m in _JAVA_METHOD_RE.finditer(code):
        name = m.group(1)
        if name in {"if", "for", "while", "switch", "catch", "try", "synchronized",
                    "new", "return", "assert", "throw"}:
            continue
        line_no = code.count("\n", 0, m.start()) + 1
        if (line_no, name) in types:
            continue
        line_indent = len(code_lines[line_no - 1]) - len(code_lines[line_no - 1].lstrip())
        marks.append((line_no, "method", name, line_indent))

    marks = [m for m in marks if not (
        m[1] == "method" and m[2] in {"if", "for", "while", "switch", "catch"})]
    marks.sort(key=lambda x: x[0])

    for ln, kind, name, indent in marks:
        end = _scan_braced_end(code_lines, ln)
        end = max(ln, min(end, len(lines)))
        parent = None
        qual = name
        kind_final = kind
        for k in range(len(marks) - 1, -1, -1):
            pln, pkind, pname, pindent = marks[k]
            if pln >= ln:
                continue
            if pkind not in ("class", "interface", "enum", "record"):
                continue
            parent_end = _scan_braced_end(code_lines, pln)
            if pln < ln <= parent_end and pindent < indent:
                parent = short_id(rel, pname, str(pln))
                qual = f"{pname}.{name}" if kind == "method" else name
                break
        if kind == "method" and parent is None:
            kind_final = "function"
        pf.symbols.append(Symbol(
            id=short_id(rel, qual, str(ln)), file=rel, name=name, qualname=qual,
            kind=kind_final, start=ln, end=end,
            signature=_signature_line("\n".join(lines[ln - 1:ln + 3]), name),
            docstring=_leading_comment(lines, ln, ("/**", "/*", "//", "*")),
            parent=parent,
        ))

    for m in _JAVA_IMPORT_RE.finditer(code):
        pf.imports.append((rel, m.group(1)))

    owner = _owner_map(pf, lines, {"method", "constructor", "function"})
    newlines = [i for i, ch in enumerate(code) if ch == "\n"]
    seen: set[tuple[str, str]] = set()
    for m in _JAVA_CALL_RE.finditer(code):
        callee = m.group(1)
        if callee in SKIP_CALLS or callee.startswith("_"):
            continue
        line_start = code.rfind("\n", 0, m.start()) + 1
        prefix = code[line_start:m.start()]
        if re.search(r"\b(?:class|interface|enum|record|new|return)\s+$", prefix):
            continue
        raw_line = code_lines[code.count("\n", 0, m.start())]
        if raw_line.rstrip().endswith("{") and re.match(
                r"^\s*(?:(?:public|protected|private|static|final|abstract|synchronized|"
                r"native|default)\s+)*[\w<>\[\],.?&\s]+?\s+" + re.escape(callee) + r"\s*\(",
                raw_line):
            continue
        line_no = bisect.bisect_right(newlines, m.start()) + 1
        caller = owner[line_no] if line_no < len(owner) else None
        caller = caller or "<module>"
        if (caller, callee) not in seen:
            seen.add((caller, callee))
            pf.calls.append((caller, callee))
    return pf


# ---------------------------------------------------------------- C
def _c_declarator_name(node, src) -> str:
    if node.type in ("identifier", "type_identifier", "field_identifier"):
        return src[node.start_byte:node.end_byte].decode("utf-8", "replace")
    child = node.child_by_field_name("declarator")
    if child is not None:
        return _c_declarator_name(child, src)
    for ch in node.children:
        if ch.type in ("function_declarator", "pointer_declarator", "array_declarator",
                       "parenthesized_declarator"):
            found = _c_declarator_name(ch, src)
            if found:
                return found
    return ""


def _parse_c_ts(parser, text: str, rel: str) -> ParsedFile:
    src = text.encode("utf-8")
    tree = parser.parse(src)
    lines = text.splitlines()
    pf = ParsedFile(path=rel, sha1="", lang="c", text=text)

    def seg(node) -> str:
        return src[node.start_byte:node.end_byte].decode("utf-8", "replace")

    def visit(node, class_sym: Symbol | None, owner: str) -> None:
        ntype = node.type
        if ntype == "preproc_include":
            path_node = node.child_by_field_name("path")
            if path_node is not None:
                include = seg(path_node).strip().strip("<>\"")
                if include:
                    pf.imports.append((rel, include))
        elif ntype == "function_definition":
            declarator = node.child_by_field_name("declarator")
            name = _c_declarator_name(declarator, src) if declarator is not None else ""
            if name:
                start = node.start_point[0] + 1
                end = node.end_point[0] + 1
                sym = Symbol(
                    id=short_id(rel, name, str(start)), file=rel, name=name, qualname=name,
                    kind="function", start=start, end=end,
                    signature=_signature_line(seg(node), name),
                    docstring=_leading_comment(lines, start, ("/**", "/*", "//", "*")),
                    parent=None,
                )
                pf.symbols.append(sym)
                body = node.child_by_field_name("body")
                if body is not None:
                    for ch in body.children:
                        visit(ch, None, name)
                return
        elif ntype in ("struct_specifier", "union_specifier", "enum_specifier"):
            body = node.child_by_field_name("body")
            name_node = node.child_by_field_name("name")
            if body is not None and name_node is not None:
                name = seg(name_node)
                start = node.start_point[0] + 1
                end = node.end_point[0] + 1
                sym = Symbol(
                    id=short_id(rel, name, str(start)), file=rel, name=name, qualname=name,
                    kind=ntype.replace("_specifier", ""), start=start, end=end,
                    signature=f"{ntype.replace('_specifier', '')} {name}",
                    docstring=_leading_comment(lines, start, ("/**", "/*", "//", "*")),
                    parent=class_sym.id if class_sym else None,
                )
                pf.symbols.append(sym)
                return
        elif ntype == "call_expression":
            fn = node.child_by_field_name("function")
            if fn is not None:
                raw = seg(fn)
                callee = raw.split(".")[-1].strip()
                if callee and callee not in SKIP_CALLS and callee.isidentifier():
                    pf.calls.append((owner, callee))
        for ch in node.children:
            visit(ch, class_sym, owner)

    visit(tree.root_node, None, "<module>")
    return pf


def _parse_c_regex(text: str, rel: str) -> ParsedFile:
    lines = text.splitlines()
    code = _mask_clike(text, "c")
    code_lines = code.splitlines()
    pf = ParsedFile(path=rel, sha1="", lang="c", text=text)
    marks: list[tuple[int, str, str]] = []
    for m in _C_TYPE_RE.finditer(code):
        line_no = code.count("\n", 0, m.start()) + 1
        marks.append((line_no, m.group(1), m.group(2)))
    type_lines = {ln for ln, _kind, _name in marks}
    for m in _C_FUNC_RE.finditer(code):
        name = m.group(1)
        if name in {"if", "for", "while", "switch", "return", "sizeof"}:
            continue
        line_no = code.count("\n", 0, m.start()) + 1
        if line_no in type_lines:
            continue
        marks.append((line_no, "function", name))
    marks.sort(key=lambda x: x[0])

    for ln, kind, name in marks:
        end = _scan_braced_end(code_lines, ln)
        end = max(ln, min(end, len(lines)))
        pf.symbols.append(Symbol(
            id=short_id(rel, name, str(ln)), file=rel, name=name, qualname=name,
            kind=kind, start=ln, end=end,
            signature=_signature_line("\n".join(lines[ln - 1:ln + 2]), name),
            docstring=_leading_comment(lines, ln, ("/**", "/*", "//", "*")),
            parent=None,
        ))

    for m in _C_INCLUDE_RE.finditer(code):
        pf.imports.append((rel, m.group(1)))

    owner = _owner_map(pf, lines, {"function"})
    newlines = [i for i, ch in enumerate(code) if ch == "\n"]
    seen: set[tuple[str, str]] = set()
    for m in _C_CALL_RE.finditer(code):
        callee = m.group(1)
        if callee in SKIP_CALLS or callee.startswith("_"):
            continue
        line_start = code.rfind("\n", 0, m.start()) + 1
        prefix = code[line_start:m.start()]
        if re.search(r"\b(?:struct|union|enum|return|sizeof)\s+$", prefix):
            continue
        raw_line = code_lines[code.count("\n", 0, m.start())]
        if raw_line.rstrip().endswith("{") and re.match(
                r"^\s*(?:static\s+|inline\s+|extern\s+)*[A-Za-z_][\w\s\*]*?\b"
                + re.escape(callee) + r"\s*\(", raw_line):
            continue
        line_no = bisect.bisect_right(newlines, m.start()) + 1
        caller = owner[line_no] if line_no < len(owner) else None
        caller = caller or "<module>"
        if (caller, callee) not in seen:
            seen.add((caller, callee))
            pf.calls.append((caller, callee))
    return pf


# ---------------------------------------------------------------- Go
def _go_receiver_type(node, src) -> str:
    receiver = node.child_by_field_name("receiver")
    if receiver is None:
        return ""
    found = ""

    def walk(n) -> None:
        nonlocal found
        if n.type == "type_identifier" and not found:
            found = src[n.start_byte:n.end_byte].decode("utf-8", "replace")
        for ch in n.children:
            walk(ch)

    walk(receiver)
    return found


def _parse_go_ts(parser, text: str, rel: str) -> ParsedFile:
    src = text.encode("utf-8")
    tree = parser.parse(src)
    lines = text.splitlines()
    pf = ParsedFile(path=rel, sha1="", lang="go", text=text)
    pending_methods: list[tuple[Symbol, str]] = []

    def seg(node) -> str:
        return src[node.start_byte:node.end_byte].decode("utf-8", "replace")

    def add_symbol(node, name: str, kind: str, parent: Symbol | None,
                   qual: str | None = None) -> Symbol:
        start = node.start_point[0] + 1
        end = node.end_point[0] + 1
        qualname = qual or name
        sym = Symbol(
            id=short_id(rel, qualname, str(start)), file=rel, name=name, qualname=qualname,
            kind=kind, start=start, end=end,
            signature=_signature_line(seg(node), name),
            docstring=_leading_comment(lines, start, ("//", "/*", "*")),
            parent=parent.id if parent else None,
        )
        pf.symbols.append(sym)
        return sym

    def visit(node, type_sym: Symbol | None, owner: str) -> None:
        ntype = node.type
        if ntype == "function_declaration":
            name_node = node.child_by_field_name("name")
            name = seg(name_node) if name_node else ""
            if name:
                sym = add_symbol(node, name, "function", None)
                body = node.child_by_field_name("body")
                if body is not None:
                    for ch in body.children:
                        visit(ch, None, sym.qualname)
                return
        elif ntype == "method_declaration":
            name_node = node.child_by_field_name("name")
            name = seg(name_node) if name_node else ""
            receiver = _go_receiver_type(node, src)
            if name:
                qual = f"{receiver}.{name}" if receiver else name
                sym = add_symbol(node, name, "method", None, qual)
                pending_methods.append((sym, receiver))
                body = node.child_by_field_name("body")
                if body is not None:
                    for ch in body.children:
                        visit(ch, None, sym.qualname)
                return
        elif ntype == "type_spec":
            name_node = node.child_by_field_name("name")
            type_node = node.child_by_field_name("type")
            name = seg(name_node) if name_node else ""
            kind = "type"
            if type_node is not None and type_node.type == "struct_type":
                kind = "struct"
            elif type_node is not None and type_node.type == "interface_type":
                kind = "interface"
            if name:
                sym = add_symbol(node, name, kind, None)
                if type_node is not None:
                    for ch in type_node.children:
                        visit(ch, sym, sym.qualname)
                return
        elif ntype == "method_elem":
            name_node = node.child_by_field_name("name")
            name = seg(name_node) if name_node else ""
            if name and type_sym is not None:
                add_symbol(node, name, "method", type_sym, f"{type_sym.qualname}.{name}")
                return
        elif ntype == "import_spec":
            path_node = node.child_by_field_name("path")
            if path_node is not None:
                module = seg(path_node).strip().strip('"`')
                if module:
                    pf.imports.append((rel, module))
        elif ntype == "call_expression":
            fn = node.child_by_field_name("function")
            if fn is not None:
                callee = seg(fn).split(".")[-1]
                if callee and callee not in SKIP_CALLS and callee.isidentifier():
                    pf.calls.append((owner, callee))
        for ch in node.children:
            visit(ch, type_sym, owner)

    visit(tree.root_node, None, "<module>")
    by_type = {s.name: s for s in pf.symbols if s.kind in ("struct", "interface", "type")}
    for sym, receiver in pending_methods:
        parent = by_type.get(receiver)
        if parent is not None:
            sym.parent = parent.id
    return pf


def _parse_go_regex(text: str, rel: str) -> ParsedFile:
    lines = text.splitlines()
    code = _mask_clike(text, "go")
    code_lines = code.splitlines()
    pf = ParsedFile(path=rel, sha1="", lang="go", text=text)
    marks: list[tuple[int, str, str, str]] = []
    for m in _GO_TYPE_RE.finditer(code):
        marks.append((code.count("\n", 0, m.start()) + 1, m.group(2), m.group(1), m.group(1)))
    for m in _GO_METHOD_RE.finditer(code):
        receiver, name = m.group(1), m.group(2)
        marks.append((code.count("\n", 0, m.start()) + 1, "method", name, receiver))
    for m in _GO_FUNC_RE.finditer(code):
        marks.append((code.count("\n", 0, m.start()) + 1, "function", m.group(1), ""))
    unique: dict[int, tuple[int, str, str, str]] = {}
    for row in marks:
        unique.setdefault(row[0], row)
    marks = sorted(unique.values(), key=lambda x: x[0])

    for ln, kind, name, receiver in marks:
        end = _scan_braced_end(code_lines, ln)
        end = max(ln, min(end, len(lines)))
        qual = f"{receiver}.{name}" if kind == "method" else name
        pf.symbols.append(Symbol(
            id=short_id(rel, qual, str(ln)), file=rel, name=name, qualname=qual,
            kind=kind, start=ln, end=end,
            signature=_signature_line("\n".join(lines[ln - 1:ln + 2]), name),
            docstring=_leading_comment(lines, ln, ("//", "/*", "*")),
            parent=None,
        ))
    by_type = {s.name: s for s in pf.symbols if s.kind in ("struct", "interface")}
    for sym in pf.symbols:
        if sym.kind == "method" and "." in sym.qualname:
            parent = by_type.get(sym.qualname.split(".")[0])
            if parent is not None:
                sym.parent = parent.id

    for m in _GO_IMPORT_SPEC_RE.finditer(code):
        pf.imports.append((rel, m.group(1)))

    owner = _owner_map(pf, lines, {"function", "method"})
    newlines = [i for i, ch in enumerate(code) if ch == "\n"]
    seen: set[tuple[str, str]] = set()
    for m in _GO_CALL_RE.finditer(code):
        callee = m.group(1)
        if callee in SKIP_CALLS:
            continue
        line_start = code.rfind("\n", 0, m.start()) + 1
        prefix = code[line_start:m.start()]
        if re.search(r"\bfunc\s*(?:\([^)]*\)\s*)?$", prefix):
            continue
        raw_line = code_lines[code.count("\n", 0, m.start())]
        if re.match(r"^\s*func\s", raw_line) and raw_line.rstrip().endswith("{"):
            continue
        line_no = bisect.bisect_right(newlines, m.start()) + 1
        caller = owner[line_no] if line_no < len(owner) else None
        caller = caller or "<module>"
        if (caller, callee) not in seen:
            seen.add((caller, callee))
            pf.calls.append((caller, callee))
    return pf


# ---------------------------------------------------------------- 分派
_TS_IMPL = {
    "python": _parse_python_ts,
    "java": _parse_java_ts,
    "c": _parse_c_ts,
    "go": _parse_go_ts,
}
_REGEX_IMPL = {
    "python": _parse_python_regex,
    "java": _parse_java_regex,
    "c": _parse_c_regex,
    "go": _parse_go_regex,
}


def parse_text(lang: str, text: str, rel: str) -> ParsedFile:
    """按语言解析一段源码。tree-sitter 不可用时自动走正则实现。"""
    if lang not in _REGEX_IMPL:
        raise ValueError(f"没有 {lang} 的解析器")
    parser = _ts_parser(lang)
    impl = _TS_IMPL[lang] if parser is not None else _REGEX_IMPL[lang]
    return impl(parser, text, rel) if parser is not None else impl(text, rel)


def parse_file(path: Path, root: Path) -> ParsedFile | None:
    lang = language_for_path(path)
    if lang is None:
        return None
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="replace")
    except OSError:
        return None
    rel = path.relative_to(root).as_posix()
    pf = parse_text(lang, text, rel)
    pf.sha1 = hashlib.sha1(raw).hexdigest()
    from ..languages import is_test_file

    pf.is_test = is_test_file(rel, text, lang)
    pf.lang = lang
    return pf
