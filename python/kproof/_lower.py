from __future__ import annotations

import ast
import concurrent.futures
from contextlib import contextmanager
import copy
import ctypes
import hashlib
import html
import inspect
import json
import math
import operator
import os
import platform
import re
import secrets
import struct
import sys
import sysconfig
import textwrap
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from ._ffi import (
    KproofError,
    VerificationError,
    f32,
    f64,
    is_x86_64,
    len_t,
    mut_f32,
    mut_f64,
    mut_u32,
    mut_u8,
    ro_f32,
    u32,
    u8,
)
from ._kernel import FallbackKernel


def _ast_ann_base_name(node: ast.expr) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id in ("kproof", "kp", "np", "numpy"):
            return f"{node.value.id}.{node.attr}"
    return None


def _ast_ann_to_helper_ty(ann: Optional[ast.expr], *, default_ty: str) -> str:
    if ann is None:
        return default_ty
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        s = ann.value.strip()
        if s in ("f32", "f64", "u32", "u8"):
            return s
        if s == "float":
            return default_ty
        if s == "int":
            return "u32"
    base = _ast_ann_base_name(ann)
    if base in ("f64", "kproof.f64", "kp.f64", "np.float64", "numpy.float64"):
        return "f64"
    if base in ("f32", "kproof.f32", "kp.f32", "np.float32", "numpy.float32"):
        return "f32"
    if base == "float":
        return default_ty
    if base in ("u32", "kproof.u32", "kp.u32", "np.uint32", "numpy.uint32", "int"):
        return "u32"
    if base in ("u8", "kproof.u8", "kp.u8", "np.uint8", "numpy.uint8"):
        return "u8"
    raise KproofError(
        f"Unsupported scalar type annotation `{ast.dump(ann)}` on helper function (expected `float`, `f32`, `f64`, `u32`, or `u8`)"
    )

def _eval_annotation(ann: Any, ns: Dict[str, Any]) -> Any:
    if ann is None:
        return None
    if isinstance(ann, str):
        s = ann.strip()
        m_direct = re.match(
            r"^(?:mut\s+)?(?:f32|u32|f64|u8)\[\s*([A-Za-z_][A-Za-z0-9_]*)(?:\s*,\s*([A-Za-z_][A-Za-z0-9_]*))?\s*\]$",
            s,
        )
        if m_direct:
            return s
        if s in ("len", "f32", "f64", "float", "int", "kproof.len_t"):
            return s
        # Safe AST parse for `kproof.f32['n']`, `kproof.f64['n']`, `kproof.u8['n']`, `kproof.f32['h', 'w']`, etc. (zero `eval()`!)
        try:
            node = ast.parse(s, mode="eval").body
            if isinstance(node, ast.Subscript):
                attr = node.value.attr if isinstance(node.value, ast.Attribute) else (node.value.id if isinstance(node.value, ast.Name) else "")
                mapping = {
                    "f32": "f32",
                    "ro_f32": "f32",
                    "mut_f32": "mut f32",
                    "u32": "u32",
                    "mut_u32": "mut u32",
                    "f64": "f64",
                    "mut_f64": "mut f64",
                    "u8": "u8",
                    "mut_u8": "mut u8",
                }
                if attr in mapping:
                    if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str) and node.slice.value.isidentifier():
                        return f"{mapping[attr]}[{node.slice.value}]"
                    if (
                        isinstance(node.slice, ast.Tuple)
                        and len(node.slice.elts) == 2
                        and all(
                            isinstance(e, ast.Constant) and isinstance(e.value, str) and e.value.isidentifier()
                            for e in node.slice.elts
                        )
                    ):
                        return f"{mapping[attr]}[{node.slice.elts[0].value},{node.slice.elts[1].value}]"
        except Exception:
            pass
        return s
    return ann


def _annotation_to_kproof_param(pname: str, ann: Any, *, is_f64_kernel: bool = False) -> str:
    if isinstance(ann, str):
        s = ann.strip()
        # Strict full-string match prevents `.kp` DSL injection via string annotations (`B6` / Claude `L6`).
        m_arr = re.fullmatch(
            r"(mut\s+)?(f32|u32|f64|u8)\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]",
            s,
            flags=re.ASCII,
        )
        if m_arr:
            mut_kw = "mut " if m_arr.group(1) else ""
            return f"{pname}: {mut_kw}{m_arr.group(2)}[{m_arr.group(3)}]"
        if s in ("len", "int", "kproof.len_t"):
            return f"{pname}: len"
        if s in ("f64", "kproof.f64", "np.float64", "numpy.float64"):
            return f"{pname}: f64"
        if s in ("f32", "kproof.f32", "np.float32", "numpy.float32", "float"):
            return f"{pname}: {'f64' if is_f64_kernel and s == 'float' else 'f32'}"
        raise KproofError(f"Unsupported parameter annotation {ann!r} on parameter '{pname}'")
    if ann is len_t or ann is int or ann is len:
        return f"{pname}: len"
    if ann is np.float64 or ann is f64:
        return f"{pname}: f64"
    if ann is float or ann is np.float32 or ann is f32:
        return f"{pname}: {'f64' if is_f64_kernel and ann is float else 'f32'}"
    raise KproofError(
        f"Parameter '{pname}' needs an `kproof` type annotation "
        f"(e.g. `kproof.f32['n']`, `kproof.f64['n']`, `kproof.u8['n']`, `kproof.u32['n']`, `int`, or `float`), got {ann!r}"
    )


class _PyToKproofLowerer:
    def __init__(
        self,
        fn: Callable[..., Any],
        max_bytes: int = 16384,
        max_elems: Optional[int] = None,
        fast_math: bool = True,
        streaming: bool = False,
    ):
        self.fn = fn
        self.max_bytes = max_bytes
        self.max_elems = max_elems
        self.fast_math = fast_math
        self.streaming = streaming

    def lower(self) -> str:
        try:
            raw_src = textwrap.dedent(inspect.getsource(self.fn))
        except OSError as exc:
            raise KproofError(
                "@kproof.kernel could not read Python source via `inspect.getsource()` "
                "(common in interactive REPL, `python -c`, or `exec(...)`) — "
                "fix: define the function in a `.py` file / Jupyter cell, or pass `.kp` DSL text directly to `kproof.compile_kproof(...)`."
            ) from exc
        tree = ast.parse(raw_src)
        fdef = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
        if fdef is None:
            raise KproofError("@kproof.kernel must decorate a Python `def` function")

        sig = inspect.signature(self.fn)
        ns = dict(getattr(self.fn, "__globals__", {}))
        if self.fn.__closure__ and self.fn.__code__.co_freevars:
            for vn, cell in zip(self.fn.__code__.co_freevars, self.fn.__closure__):
                try:
                    ns[vn] = cell.cell_contents
                except ValueError:
                    pass

        parsed_anns: List[Tuple[str, Any]] = []
        for pname, p in sig.parameters.items():
            if p.default is not inspect.Parameter.empty:
                raise KproofError(
                    f"@kproof.kernel parameter `{pname}` cannot have a default value (defaults are not supported in verified kernels)"
                )
            if p.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
                raise KproofError(
                    f"@kproof.kernel parameter `{pname}` cannot be keyword-only or variadic (*args/**kwargs)"
                )
            ann = _eval_annotation(p.annotation if p.annotation is not inspect.Parameter.empty else None, ns)
            parsed_anns.append((pname, ann))
        ret_ann = _eval_annotation(
            sig.return_annotation if sig.return_annotation is not inspect.Signature.empty else None,
            ns,
        )
        _f64_scalar_anns = ("f64", "kproof.f64", "np.float64", "numpy.float64", np.float64, f64)
        is_f64_kernel = (
            any(
                (isinstance(a, str) and (a.startswith("f64[") or a.startswith("mut f64[")))
                or a in _f64_scalar_anns
                for _, a in parsed_anns
            )
            or ret_ann in _f64_scalar_anns
        )
        self._is_f64_kernel = is_f64_kernel
        param_decls: List[str] = [
            _annotation_to_kproof_param(pname, ann, is_f64_kernel=is_f64_kernel)
            for pname, ann in parsed_anns
        ]
        # Auto-synthesize missing `len` parameter referenced by array annotations (e.g. `for i in range(len(x)):`)
        declared_names = {pname for pname, _ in parsed_anns}
        array_len_map: Dict[str, str] = {}
        u32_arrays: set = set()
        for decl in param_decls:
            m_arr = re.match(r"^\s*(\w+)\s*:\s*(?:mut\s+)?(f32|u32|f64|u8)\s*\[\s*(\w+)\s*\]\s*$", decl)
            if m_arr:
                aname, ety, lnm = m_arr.group(1), m_arr.group(2), m_arr.group(3)
                array_len_map[aname] = lnm
                if ety == "u32":
                    u32_arrays.add(aname)
        self._ns = ns
        self._array_len_map = array_len_map
        self._u32_arrays = u32_arrays
        self._u32_locals: set = set()
        for ln_name in dict.fromkeys(array_len_map.values()):
            if ln_name not in declared_names:
                param_decls.append(f"{ln_name}: len")
                declared_names.add(ln_name)
        self._param_names = set(declared_names)
        self._local_names: set = set()

        if self.max_elems is not None:
            cap = int(self.max_elems)
            param_decls = [
                re.sub(r":\s*len\s*$", f": len(0..={cap})", d) for d in param_decls
            ]

        if ret_ann in _f64_scalar_anns or (
            is_f64_kernel and ret_ann in (float, "float")
        ):
            ret_str = " -> f64"
        elif ret_ann in (float, "float", "f32", "kproof.f32", "np.float32", np.float32, f32):
            ret_str = " -> f32"
        elif ret_ann in (int, "int", "u64", np.uint64):
            ret_str = " -> u64"
        else:
            ret_str = ""

        lines: List[str] = [
            f"max_bytes {self.max_bytes}",
        ]
        if not self.fast_math:
            lines.append("fp exact")
        if self.streaming:
            lines.append("streaming")
        body = list(fdef.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            body = body[1:]
        nested_helpers: List[ast.FunctionDef] = []
        main_body: List[ast.stmt] = []
        for st in body:
            if isinstance(st, ast.FunctionDef):
                nested_helpers.append(st)
            else:
                main_body.append(st)
        default_scalar_ty = "f64" if is_f64_kernel else "f32"
        for hdef in nested_helpers:
            h_params: List[str] = []
            h_u32_locs: set = set()
            h_pnames: set = set()
            for a in hdef.args.args:
                hty = _ast_ann_to_helper_ty(a.annotation, default_ty=default_scalar_ty)
                h_params.append(f"{a.arg}: {hty}")
                h_pnames.add(a.arg)
                if hty == "u32":
                    h_u32_locs.add(a.arg)
            h_ret = _ast_ann_to_helper_ty(hdef.returns, default_ty=default_scalar_ty)
            lines.append(f"fn {hdef.name}({', '.join(h_params)}) -> {h_ret} {{")
            prev_u32 = self._u32_locals
            prev_const = getattr(self, "_in_const_loop", False)
            prev_locals = self._local_names
            prev_params = self._param_names
            self._u32_locals = h_u32_locs
            self._in_const_loop = False
            self._param_names = set(h_pnames)
            self._local_names = set(h_pnames)
            h_body = list(hdef.body)
            if h_body and isinstance(h_body[0], ast.Expr) and isinstance(h_body[0].value, ast.Constant) and isinstance(h_body[0].value.value, str):
                h_body = h_body[1:]
            try:
                self._emit_block(h_body, lines, indent="    ", defined=set(h_pnames))
            finally:
                self._u32_locals = prev_u32
                self._in_const_loop = prev_const
                self._local_names = prev_locals
                self._param_names = prev_params
            lines.append("}")

        lines.append(f"kernel {fdef.name}({', '.join(param_decls)}){ret_str} {{")
        self._in_const_loop = False
        self._emit_block(main_body, lines, indent="    ", defined=set(), is_void_top_level=(ret_str == ""))
        lines.append("}")
        return "\n".join(lines) + "\n"

    def _collect_mutated(self, stmts: Sequence[ast.stmt]) -> set:
        counts: Dict[str, int] = {}
        in_loop_assigns: set = set()

        def walk(node_list: Sequence[ast.stmt], inside_loop: bool) -> None:
            for st in node_list:
                if isinstance(st, ast.Assign):
                    if len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                        nm = st.targets[0].id
                        counts[nm] = counts.get(nm, 0) + 1
                        if inside_loop:
                            in_loop_assigns.add(nm)
                elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                    nm = st.target.id
                    counts[nm] = counts.get(nm, 0) + 2
                    if inside_loop:
                        in_loop_assigns.add(nm)
                elif isinstance(st, ast.For):
                    walk(st.body, True)
                elif isinstance(st, ast.If):
                    walk(st.body, True)
                    walk(st.orelse, True)

        walk(stmts, False)
        return {nm for nm, c in counts.items() if c > 1} | in_loop_assigns

    def _expr_is_u32_ast(self, node: ast.expr) -> bool:
        u32_arrs = getattr(self, "_u32_arrays", set())
        u32_locs = getattr(self, "_u32_locals", set())
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            return node.value.id in u32_arrs
        if isinstance(node, ast.Name):
            return node.id in u32_locs
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)):
                return True
            if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
                return self._expr_is_u32_ast(node.left) or self._expr_is_u32_ast(node.right)
            return False
        if isinstance(node, ast.IfExp):
            return self._expr_is_u32_ast(node.body) or self._expr_is_u32_ast(node.orelse)
        if isinstance(node, ast.Call):
            cname = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            )
            if cname in (
                "to_u32", "to_i32", "to_u8", "bitcast_u32",
                "u32_add", "u32_sub", "u32_mul", "u32_and", "u32_or", "u32_xor", "u32_shl", "u32_shr",
            ):
                return True
            if cname == "select" and len(node.args) == 3:
                return self._expr_is_u32_ast(node.args[1]) or self._expr_is_u32_ast(node.args[2])
            if cname in ("min", "max") and node.args:
                return any(self._expr_is_u32_ast(a) for a in node.args)
        return False

    def _charge_emit_bytes(self, n: int) -> None:
        cur = getattr(self, "_emitted_bytes", 0) + n
        if cur > 262_144:
            raise KproofError(
                "Lowered `.kp` source size exceeded 256 KiB safety limit (expression/AST too large)"
            )
        self._emitted_bytes = cur

    def _hoist_temp(self, expr_str: str, prefix: str) -> Optional[str]:
        ctx = getattr(self, "_hoist_ctx", None)
        if ctx is None:
            return None
        out_lines, indent = ctx
        uid = getattr(self, "_hoist_uid", 0) + 1
        self._hoist_uid = uid
        tmp = f"__kp_{prefix}_{uid}"
        stmt_line = f"{indent}let {tmp} = {expr_str}"
        self._charge_emit_bytes(len(stmt_line) + 1)
        out_lines.append(stmt_line)
        return tmp

    def _emit_block(
        self,
        stmts: Sequence[ast.stmt],
        out: List[str],
        indent: str,
        defined: set,
        *,
        is_void_top_level: bool = False,
    ) -> None:
        prev_hoist = getattr(self, "_hoist_ctx", None)
        self._hoist_ctx = (out, indent)
        try:
            self._emit_block_inner(stmts, out, indent, defined, is_void_top_level=is_void_top_level)
        finally:
            self._hoist_ctx = prev_hoist

    def _emit_block_inner(
        self,
        stmts: Sequence[ast.stmt],
        out: List[str],
        indent: str,
        defined: set,
        *,
        is_void_top_level: bool = False,
    ) -> None:
        mutated = self._collect_mutated(stmts)
        local_defined = set(defined)
        self._local_names = getattr(self, "_local_names", set()) | local_defined
        u32_arrs = getattr(self, "_u32_arrays", set())
        u32_locs = getattr(self, "_u32_locals", None)
        if u32_locs is None:
            u32_locs = set()
            self._u32_locals = u32_locs

        for st_idx, st in enumerate(stmts):
            if isinstance(st, ast.Assign):
                if len(st.targets) != 1:
                    raise KproofError("Multiple assignment targets are not supported in `@kproof.kernel`")
                tgt = st.targets[0]
                is_u32_tgt = (
                    (isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and tgt.value.id in u32_arrs)
                    or (isinstance(tgt, ast.Name) and (tgt.id in u32_locs or self._expr_is_u32_ast(st.value)))
                )
                rhs = self._emit_expr(st.value, u32_ctx=is_u32_tgt)
                if isinstance(tgt, ast.Name):
                    nm = tgt.id
                    if is_u32_tgt:
                        u32_locs.add(nm)
                    if nm not in local_defined:
                        kw = "let mut" if nm in mutated else "let"
                        out.append(f"{indent}{kw} {nm} = {rhs}")
                        local_defined.add(nm)
                        self._local_names.add(nm)
                    else:
                        out.append(f"{indent}{nm} = {rhs}")
                elif isinstance(tgt, ast.Subscript):
                    arr_s = self._emit_subscript(tgt)
                    out.append(f"{indent}{arr_s} = {rhs}")
                else:
                    raise KproofError(f"Unsupported assignment target in `@kproof.kernel`: {ast.dump(tgt)}")
            elif isinstance(st, ast.AugAssign):
                op_s = self._binop_str(st.op)
                is_bitwise_aug = isinstance(st.op, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift))
                is_u32_aug = (
                    (isinstance(st.target, ast.Subscript) and isinstance(st.target.value, ast.Name) and st.target.value.id in u32_arrs)
                    or (isinstance(st.target, ast.Name) and st.target.id in u32_locs)
                    or is_bitwise_aug
                )
                if isinstance(st.op, (ast.LShift, ast.RShift)) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, int) and not isinstance(st.value.value, bool):
                    rhs = str(int(st.value.value))
                else:
                    rhs = self._emit_expr(st.value, u32_ctx=is_u32_aug)
                if isinstance(st.target, ast.Name):
                    if is_bitwise_aug:
                        out.append(f"{indent}{st.target.id} = ({st.target.id} {op_s} {rhs})")
                    else:
                        out.append(f"{indent}{st.target.id} {op_s}= {rhs}")
                elif isinstance(st.target, ast.Subscript):
                    # Masked scatter-add sugar: `hist[idx[i] & mask] += val` -> `scatter_add_masked(hist, idx[i], val[, C])`!
                    sl = st.target.slice
                    if (
                        isinstance(st.op, ast.Add)
                        and isinstance(st.target.value, ast.Name)
                        and isinstance(sl, ast.BinOp)
                        and isinstance(sl.op, ast.BitAnd)
                        and (isinstance(sl.left, ast.Subscript) or isinstance(sl.right, ast.Subscript))
                    ):
                        idx_s, cmask = self._resolve_masked_index(st.target.value.id, sl)
                        if cmask is None:
                            out.append(f"{indent}scatter_add_masked({st.target.value.id}, {idx_s}, {rhs})")
                        else:
                            out.append(f"{indent}scatter_add_masked({st.target.value.id}, {idx_s}, {rhs}, {cmask})")
                    elif is_bitwise_aug:
                        sub_s = self._emit_subscript(st.target)
                        out.append(f"{indent}{sub_s} = ({sub_s} {op_s} {rhs})")
                    else:
                        out.append(f"{indent}{self._emit_subscript(st.target)} {op_s}= {rhs}")
                else:
                    raise KproofError("Unsupported augmented assignment target")
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                call = st.value
                if call.keywords:
                    raise KproofError(
                        f"line {getattr(st, 'lineno', '?')}: keyword arguments are not supported in `@kproof.kernel` calls"
                    )
                cname = (
                    call.func.id
                    if isinstance(call.func, ast.Name)
                    else (call.func.attr if isinstance(call.func, ast.Attribute) else "")
                )
                if (
                    cname == "scatter_add_masked"
                    and len(call.args) in (3, 4)
                    and isinstance(call.args[0], ast.Name)
                    and isinstance(call.args[1], ast.Subscript)
                ):
                    arr_nm = call.args[0].id
                    idx_s = self._emit_subscript(call.args[1])
                    val_s = self._emit_expr(call.args[2])
                    if len(call.args) == 4:
                        m_s = self._emit_expr(call.args[3])
                        out.append(f"{indent}scatter_add_masked({arr_nm}, {idx_s}, {val_s}, {m_s})")
                    else:
                        out.append(f"{indent}scatter_add_masked({arr_nm}, {idx_s}, {val_s})")
                elif cname == "append":
                    raise KproofError(
                        f"line {getattr(st, 'lineno', '?')}: dynamic list `.append(...)` is not allowed in `@kproof.kernel` — "
                        f"fix: preallocate an output array `out: kproof.mut_f32['n']` or use stream compaction `if cond: out.emit(val)`"
                    )
                elif cname == "emit":
                    raise KproofError(
                        f"line {getattr(st, 'lineno', '?')}: `out.emit(val)` must be the sole statement inside an "
                        f"`if cond:` block inside the `for` loop (no sibling statements such as `count += 1`), "
                        f"and the emitted element count is returned automatically — omit manual counters and `return`",
                        owner="author",
                    )
                elif cname == "print":
                    raise KproofError(
                        f"line {getattr(st, 'lineno', '?')}: `print(...)` / I/O is forbidden inside native verified `@kproof.kernel` code — "
                        f"fix: write intermediate values to a `mut` output array (or return a scalar) and print in Python"
                    )
                else:
                    raise KproofError(
                        f"line {getattr(st, 'lineno', '?')}: unsupported statement call `{cname}(...)` in `@kproof.kernel`"
                    )
            elif isinstance(st, ast.While):
                raise KproofError(
                    f"line {getattr(st, 'lineno', '?')}: `while` loops are not allowed in `@kproof.kernel` because `kproof-verify` "
                    f"must formally prove loop termination — fix: rewrite as a bounded `for i in range(n):` loop"
                )
            elif isinstance(st, ast.Break):
                if getattr(self, "_in_const_loop", False):
                    out.append(f"{indent}break")
                else:
                    raise KproofError(
                        f"line {getattr(st, 'lineno', '?')}: `break` is only supported inside bounded constant "
                        f"`for step in range(K):` (`1 <= K <= 32`) loops — for dynamic `range(n)` loops, "
                        f"use branchless masking (`a if cond else b` or `select(cond, a, b)`)"
                    )
            elif isinstance(st, ast.Continue):
                raise KproofError(
                    f"line {getattr(st, 'lineno', '?')}: `continue` is not supported inside SIMD `@kproof.kernel` loops — "
                    f"fix: wrap the conditional body in `if cond:` or use branchless `select(cond, a, b)`"
                )
            elif isinstance(st, ast.For):
                if st.orelse:
                    raise KproofError(
                        f"line {getattr(st, 'lineno', '?')}: `for ... else:` is not supported in `@kproof.kernel`"
                    )
                if not isinstance(st.target, ast.Name):
                    raise KproofError("`for` loop target must be a single variable name")
                var = st.target.id
                self._local_names.add(var)
                is_const_bound = False
                if (
                    isinstance(st.iter, ast.Call)
                    and isinstance(st.iter.func, ast.Name)
                    and st.iter.func.id == "range"
                    and len(st.iter.args) == 1
                    and not st.iter.keywords
                ):
                    arg0 = st.iter.args[0]
                    if isinstance(arg0, ast.Name):
                        bound_s = arg0.id
                    elif (
                        isinstance(arg0, ast.Call)
                        and isinstance(arg0.func, ast.Name)
                        and arg0.func.id == "len"
                        and len(arg0.args) == 1
                        and not arg0.keywords
                        and isinstance(arg0.args[0], ast.Name)
                        and arg0.args[0].id in getattr(self, "_array_len_map", {})
                    ):
                        bound_s = self._array_len_map[arg0.args[0].id]
                    elif (
                        isinstance(arg0, ast.Constant)
                        and isinstance(arg0.value, int)
                        and not isinstance(arg0.value, bool)
                        and int(arg0.value) >= 0
                    ):
                        bound_s = str(int(arg0.value))
                        is_const_bound = True
                    elif (
                        isinstance(arg0, ast.BinOp)
                        and isinstance(arg0.op, ast.Sub)
                        and isinstance(arg0.right, ast.Constant)
                        and isinstance(arg0.right.value, int)
                        and not isinstance(arg0.right.value, bool)
                        and int(arg0.right.value) >= 0
                    ):
                        if isinstance(arg0.left, ast.Name):
                            bound_s = f"({arg0.left.id} - {int(arg0.right.value)})"
                        elif (
                            isinstance(arg0.left, ast.Call)
                            and isinstance(arg0.left.func, ast.Name)
                            and arg0.left.func.id == "len"
                            and len(arg0.left.args) == 1
                            and not arg0.left.keywords
                            and isinstance(arg0.left.args[0], ast.Name)
                            and arg0.left.args[0].id in getattr(self, "_array_len_map", {})
                        ):
                            ln_nm = self._array_len_map[arg0.left.args[0].id]
                            bound_s = f"({ln_nm} - {int(arg0.right.value)})"
                        else:
                            raise KproofError("`range(...)` bound must be `n`, `len(x)`, `(n - K)`, `(len(x) - K)`, or a constant integer `C`")
                    else:
                        raise KproofError("`range(...)` bound must be `n`, `len(x)`, `(n - K)`, `(len(x) - K)`, or a constant integer `C`")
                else:
                    raise KproofError("`for` loop must have the form `for i in range(n):`")
                out.append(f"{indent}for {var} in 0..{bound_s} {{")
                prev_const = getattr(self, "_in_const_loop", False)
                self._in_const_loop = is_const_bound
                try:
                    self._emit_block(st.body, out, indent + "    ", local_defined)
                finally:
                    self._in_const_loop = prev_const
                out.append(f"{indent}}}")
            elif isinstance(st, ast.If):
                # 1. Stream compaction special case: `if cond: out.emit(val)` or `if cond: emit(out, val)`
                is_emit = (
                    not st.orelse
                    and len(st.body) == 1
                    and isinstance(st.body[0], ast.Expr)
                    and isinstance(st.body[0].value, ast.Call)
                    and (
                        (
                            isinstance(st.body[0].value.func, ast.Attribute)
                            and st.body[0].value.func.attr == "emit"
                            and isinstance(st.body[0].value.func.value, ast.Name)
                            and len(st.body[0].value.args) == 1
                        )
                        or (
                            isinstance(st.body[0].value.func, ast.Name)
                            and st.body[0].value.func.id == "emit"
                            and len(st.body[0].value.args) == 2
                            and isinstance(st.body[0].value.args[0], ast.Name)
                        )
                    )
                )
                cond_s = self._emit_expr(st.test)
                if is_emit:
                    call = st.body[0].value  # type: ignore[union-attr]
                    if call.keywords:
                        raise KproofError(
                            f"line {getattr(st, 'lineno', '?')}: keyword arguments are not supported in `emit(...)`"
                        )
                    if isinstance(call.func, ast.Attribute):
                        arr_nm = call.func.value.id  # type: ignore[union-attr]
                        val_s = self._emit_expr(call.args[0], u32_ctx=(arr_nm in u32_arrs))
                    else:
                        arr_nm = call.args[0].id  # type: ignore[union-attr]
                        val_s = self._emit_expr(call.args[1], u32_ctx=(arr_nm in u32_arrs))
                    out.append(f"{indent}if {cond_s} {{ emit({arr_nm}, {val_s}) }}")
                else:
                    # 2. Structured branchless SIMD `if / elif / else` -> `.kp` `if cond { ... } else { ... }`
                    # Auto-declare any local variable assigned in both branches that isn't defined yet!
                    def _top_assigned_exprs(branch: Sequence[ast.stmt]) -> Dict[str, List[ast.expr]]:
                        d: Dict[str, List[ast.expr]] = {}
                        for b in branch:
                            if isinstance(b, ast.Assign) and len(b.targets) == 1 and isinstance(b.targets[0], ast.Name):
                                d.setdefault(b.targets[0].id, []).append(b.value)
                            elif isinstance(b, ast.If):
                                lb = _top_assigned_exprs(b.body)
                                rb = _top_assigned_exprs(b.orelse)
                                for k in set(lb.keys()) & set(rb.keys()):
                                    d.setdefault(k, []).extend(lb[k])
                                    d[k].extend(rb[k])
                        return d

                    b_then = _top_assigned_exprs(st.body)
                    b_else = _top_assigned_exprs(st.orelse)
                    both_new = (set(b_then.keys()) & set(b_else.keys())) - local_defined
                    for vnm in sorted(both_new):
                        exprs_v = b_then[vnm] + b_else[vnm]
                        if any(self._expr_is_u32_ast(e) for e in exprs_v):
                            u32_locs.add(vnm)
                            out.append(f"{indent}let mut {vnm} = 0x00000000")
                        else:
                            out.append(f"{indent}let mut {vnm} = 0.0")
                        local_defined.add(vnm)

                    out.append(f"{indent}if {cond_s} {{")
                    saved_u32 = set(self._u32_locals)
                    self._u32_locals = set(saved_u32)
                    try:
                        self._emit_block(st.body, out, indent + "    ", local_defined)
                    finally:
                        self._u32_locals = set(saved_u32)
                    if st.orelse:
                        out.append(f"{indent}}} else {{")
                        self._u32_locals = set(saved_u32)
                        try:
                            self._emit_block(st.orelse, out, indent + "    ", local_defined)
                        finally:
                            self._u32_locals = set(saved_u32)
                    out.append(f"{indent}}}")
            elif isinstance(st, ast.Return):
                is_bare_none = (
                    st.value is None
                    or (isinstance(st.value, ast.Constant) and st.value.value is None)
                )
                if is_bare_none:
                    if is_void_top_level and st_idx == len(stmts) - 1:
                        continue
                    raise KproofError(
                        f"line {getattr(st, 'lineno', '?')}: bare `return` / `return None` is only allowed "
                        f"as the final statement of a void `@kproof.kernel` (early returns inside loops or "
                        f"branches are not supported)",
                        owner="author",
                    )
                out.append(f"{indent}return {self._emit_expr(st.value, u32_ctx=self._expr_is_u32_ast(st.value))}")
            elif isinstance(st, ast.Pass):
                continue
            else:
                raise KproofError(
                    f"Unsupported Python statement `{type(st).__name__}` in `@kproof.kernel` "
                    f"(use branchless `a if cond else b` or `select(cond, a, b)` inside SIMD loops)"
                )

    def _resolve_masked_index(self, arr_name: str, sl: ast.BinOp) -> Tuple[str, Optional[int]]:
        """Validate `idx[i] & mask` (or `mask & idx[i]`) without ever discarding the caller's mask.

        Returns `(idx_sub_str, const_mask_or_None)` where:
        - `None` means exact `(len_param - 1)` / `(len(arr) - 1)` dynamic mask,
        - `int` (`0 <= C <= 0x7FFFFFFF`) means exact constant bitmask `C` (enforcing `len >= C + 1`).
        """
        if isinstance(sl.left, ast.Subscript) and not isinstance(sl.right, ast.Subscript):
            idx_node, mask_node = sl.left, sl.right
        elif isinstance(sl.right, ast.Subscript) and not isinstance(sl.left, ast.Subscript):
            idx_node, mask_node = sl.right, sl.left
        else:
            raise KproofError(
                f"Masked subscript on `{arr_name}` must have the form `idx[i] & mask`"
            )

        idx_s = self._emit_subscript(idx_node)
        arr_len_param = getattr(self, "_array_len_map", {}).get(arr_name)

        # 1. Exact dynamic full-table mask: `(table_len - 1)` or `(len(table) - 1)`
        if (
            isinstance(mask_node, ast.BinOp)
            and isinstance(mask_node.op, ast.Sub)
            and isinstance(mask_node.right, ast.Constant)
            and isinstance(mask_node.right.value, int)
            and not isinstance(mask_node.right.value, bool)
            and mask_node.right.value == 1
        ):
            lhs_m = mask_node.left
            if isinstance(lhs_m, ast.Name) and arr_len_param and lhs_m.id == arr_len_param:
                return idx_s, None
            if (
                isinstance(lhs_m, ast.Call)
                and isinstance(lhs_m.func, ast.Name)
                and lhs_m.func.id == "len"
                and len(lhs_m.args) == 1
                and isinstance(lhs_m.args[0], ast.Name)
                and lhs_m.args[0].id == arr_name
            ):
                return idx_s, None

        # 2. Exact constant integer literal mask: `idx[i] & 3` / `idx[i] & 0xFF`
        if (
            isinstance(mask_node, ast.Constant)
            and isinstance(mask_node.value, int)
            and not isinstance(mask_node.value, bool)
        ):
            mv = int(mask_node.value)
            if 0 <= mv <= 0x7FFF_FFFF:
                return idx_s, mv
            raise KproofError(
                f"Masked subscript constant mask `{mv}` on `{arr_name}` must be in `0..=0x7FFFFFFF`"
            )

        # 3. Closure/global constant integer mask (never a kernel param or mutated local)
        if isinstance(mask_node, ast.Name):
            nm = mask_node.id
            ns = getattr(self, "_ns", {})
            if (
                nm not in getattr(self, "_param_names", set())
                and nm not in getattr(self, "_local_names", set())
                and nm in ns
                and isinstance(ns[nm], (int, np.integer))
                and not isinstance(ns[nm], (bool, np.bool_))
            ):
                mv = int(ns[nm])
                if 0 <= mv <= 0x7FFF_FFFF:
                    return idx_s, mv
                raise KproofError(
                    f"Masked subscript constant `{nm}={mv}` on `{arr_name}` must be in `0..=0x7FFFFFFF`"
                )

        len_hint = f"({arr_len_param} - 1)" if arr_len_param else f"(len({arr_name}) - 1)"
        raise KproofError(
            f"Unsupported mask `{ast.unparse(mask_node) if hasattr(ast, 'unparse') else '<expr>'}` "
            f"in `{arr_name}[{idx_s} & ...]` — mask must be a non-negative integer constant "
            f"(e.g. `idx[i] & 3`), `{len_hint}`, or use explicit `gather_masked({arr_name}, {idx_s})` / "
            f"`scatter_add_masked({arr_name}, {idx_s}, val)`"
        )

    def _emit_subscript(self, node: ast.Subscript) -> str:
        if not isinstance(node.value, ast.Name):
            raise KproofError("Array subscript base must be a parameter name")
        sl = node.slice
        if isinstance(sl, ast.Name):
            return f"{node.value.id}[{sl.id}]"
        if isinstance(sl, ast.Constant) and isinstance(sl.value, int) and not isinstance(sl.value, bool) and sl.value == 0:
            return f"{node.value.id}[0]"
        if (
            isinstance(sl, ast.BinOp)
            and isinstance(sl.op, ast.Add)
            and isinstance(sl.left, ast.Name)
        ):
            if (
                isinstance(sl.right, ast.Constant)
                and isinstance(sl.right.value, int)
                and not isinstance(sl.right.value, bool)
                and int(sl.right.value) >= 0
            ):
                return f"{node.value.id}[{sl.left.id} + {int(sl.right.value)}]"
            if isinstance(sl.right, ast.Name):
                return f"{node.value.id}[{sl.left.id} + {sl.right.id}]"
        # Masked indirect LUT gather sugar: `table[idx[i] & mask]` -> `gather_masked(table, idx[i][, C])`
        if (
            isinstance(sl, ast.BinOp)
            and isinstance(sl.op, ast.BitAnd)
            and (isinstance(sl.left, ast.Subscript) or isinstance(sl.right, ast.Subscript))
        ):
            idx_s, cmask = self._resolve_masked_index(node.value.id, sl)
            if cmask is None:
                return f"gather_masked({node.value.id}, {idx_s})"
            return f"gather_masked({node.value.id}, {idx_s}, {cmask})"
        raise KproofError("Array subscript index must be `i`, `i + K`, `i + s`, or `idx[i] & mask`")

    def _binop_str(self, op: ast.operator) -> str:
        if isinstance(op, ast.Add):
            return "+"
        if isinstance(op, ast.Sub):
            return "-"
        if isinstance(op, ast.Mult):
            return "*"
        if isinstance(op, ast.Div):
            return "/"
        if isinstance(op, ast.BitAnd):
            return "&"
        if isinstance(op, ast.BitOr):
            return "|"
        if isinstance(op, ast.BitXor):
            return "^"
        if isinstance(op, ast.LShift):
            return "<<"
        if isinstance(op, ast.RShift):
            return ">>"
        raise KproofError(f"Unsupported binary operator `{type(op).__name__}` in `@kproof.kernel`")

    def _cmpop_str(self, op: ast.cmpop) -> str:
        if isinstance(op, ast.Lt):
            return "<"
        if isinstance(op, ast.LtE):
            return "<="
        if isinstance(op, ast.Gt):
            return ">"
        if isinstance(op, ast.GtE):
            return ">="
        if isinstance(op, ast.Eq):
            return "=="
        if isinstance(op, ast.NotEq):
            return "!="
        raise KproofError(f"Unsupported comparison operator `{type(op).__name__}`")

    def _emit_expr(self, node: ast.expr, *, u32_ctx: bool = False) -> str:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, int) and not isinstance(node.value, bool):
                # Emit hex u32 literals strictly in u32/bitwise contexts so large integer constants
                # inside f32/f64 expressions (e.g. `100000`) stay valid numeric floats!
                if u32_ctx:
                    if node.value < 0 or node.value > 0xFFFFFFFF:
                        raise KproofError(
                            f"line {getattr(node, 'lineno', '?')}: u32 integer literal {node.value} is outside [0, 0xFFFFFFFF] "
                            f"(use an explicit 32-bit unsigned constant or mask `& 0xFFFFFFFF`)"
                        )
                    return f"0x{node.value:08x}"
                try:
                    fv = float(node.value)
                except OverflowError as exc:
                    raise KproofError(
                        f"line {getattr(node, 'lineno', '?')}: integer literal overflows float64 range"
                    ) from exc
                if not math.isfinite(fv):
                    raise KproofError(
                        f"line {getattr(node, 'lineno', '?')}: numeric literal overflows to non-finite float"
                    )
                return repr(fv)
            if isinstance(node.value, float):
                return repr(float(node.value))
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Subscript):
            return self._emit_subscript(node)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return f"(-({self._emit_expr(node.operand, u32_ctx=u32_ctx)}))"
            if isinstance(node.op, ast.UAdd):
                return self._emit_expr(node.operand, u32_ctx=u32_ctx)
            if isinstance(node.op, ast.Not):
                return f"(!({self._emit_expr(node.operand)}))"
            raise KproofError(f"Unsupported unary operator `{type(node.op).__name__}`")
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                if (
                    isinstance(node.right, ast.Constant)
                    and isinstance(node.right.value, int)
                    and not isinstance(node.right.value, bool)
                    and node.right.value == 2
                ):
                    b = self._emit_expr(node.left)
                    if isinstance(node.left, (ast.Name, ast.Constant, ast.Subscript)):
                        res = f"(({b}) * ({b}))"
                        self._charge_emit_bytes(len(res))
                        return res
                    # Hoist compound bases into a temp so nested `((x)**2)**2...` stays O(N) (`B2`).
                    tmp = self._hoist_temp(b, "sq")
                    if tmp is not None:
                        return f"({tmp} * {tmp})"
                    res = f"(({b}) * ({b}))"
                    self._charge_emit_bytes(len(res))
                    return res
                return f"pow({self._emit_expr(node.left)}, {self._emit_expr(node.right)})"
            if (
                isinstance(node.op, (ast.LShift, ast.RShift))
                and isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, int)
                and not isinstance(node.right.value, bool)
            ):
                op_s = "<<" if isinstance(node.op, ast.LShift) else ">>"
                return f"({self._emit_expr(node.left, u32_ctx=True)} {op_s} {int(node.right.value)})"
            op_s = self._binop_str(node.op)
            child_u32 = (
                u32_ctx
                or isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor))
                or (
                    isinstance(node.op, (ast.Add, ast.Sub, ast.Mult))
                    and (self._expr_is_u32_ast(node.left) or self._expr_is_u32_ast(node.right))
                )
            )
            return f"({self._emit_expr(node.left, u32_ctx=child_u32)} {op_s} {self._emit_expr(node.right, u32_ctx=child_u32)})"
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                parts = [self._emit_expr(v) for v in node.values]
                return "(" + " && ".join(parts) + ")"
            if isinstance(node.op, ast.Or):
                parts = [self._emit_expr(v) for v in node.values]
                return "(" + " || ".join(parts) + ")"
            raise KproofError("Only `and` / `or` boolean operators are supported in `@kproof.kernel` conditions")
        if isinstance(node, ast.Compare):
            def _check_u32_neg_cmp(lhs_n: ast.expr, rhs_n: ast.expr, is_u32: bool) -> None:
                if not is_u32:
                    return
                for side in (lhs_n, rhs_n):
                    if (
                        isinstance(side, ast.UnaryOp)
                        and isinstance(side.op, ast.USub)
                        and isinstance(side.operand, ast.Constant)
                        and isinstance(side.operand.value, (int, float))
                        and side.operand.value > 0
                    ):
                        raise KproofError(
                            f"line {getattr(node, 'lineno', '?')}: cannot compare unsigned `u32` expression against negative literal -{side.operand.value}"
                        )

            if len(node.ops) == 1 and len(node.comparators) == 1:
                op_s = self._cmpop_str(node.ops[0])
                cmp_u32 = self._expr_is_u32_ast(node.left) or self._expr_is_u32_ast(node.comparators[0])
                _check_u32_neg_cmp(node.left, node.comparators[0], cmp_u32)
                return f"{self._emit_expr(node.left, u32_ctx=cmp_u32)} {op_s} {self._emit_expr(node.comparators[0], u32_ctx=cmp_u32)}"
            # Chained comparisons like `lo <= p <= hi` -> `(lo <= p && p <= hi)`.
            # Hoist non-leaf middle operands so chained comparisons stay O(N) (`B2`).
            clauses = []
            cur_l = node.left
            first_u32 = self._expr_is_u32_ast(cur_l) or self._expr_is_u32_ast(node.comparators[0])
            cur_s = self._emit_expr(cur_l, u32_ctx=first_u32)
            for cidx, (op, cmp_r) in enumerate(zip(node.ops, node.comparators)):
                cmp_u32 = self._expr_is_u32_ast(cur_l) or self._expr_is_u32_ast(cmp_r)
                _check_u32_neg_cmp(cur_l, cmp_r, cmp_u32)
                r_s = self._emit_expr(cmp_r, u32_ctx=cmp_u32)
                if cidx < len(node.ops) - 1 and not isinstance(cmp_r, (ast.Name, ast.Constant, ast.Subscript)):
                    hoisted = self._hoist_temp(r_s, "cmp")
                    if hoisted is not None:
                        r_s = hoisted
                clause = f"{cur_s} {self._cmpop_str(op)} {r_s}"
                self._charge_emit_bytes(len(clause))
                clauses.append(clause)
                cur_l = cmp_r
                cur_s = r_s
            return "(" + " && ".join(clauses) + ")"
        if isinstance(node, ast.IfExp):
            cond = self._emit_expr(node.test)
            t = self._emit_expr(node.body, u32_ctx=u32_ctx)
            f = self._emit_expr(node.orelse, u32_ctx=u32_ctx)
            return f"select({cond}, {t}, {f})"
        if isinstance(node, ast.Call):
            if node.keywords:
                raise KproofError(
                    f"line {getattr(node, 'lineno', '?')}: keyword arguments are not supported in `@kproof.kernel` calls"
                )
            if isinstance(node.func, ast.Name):
                cname = node.func.id
            elif isinstance(node.func, ast.Attribute):
                mod_name = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                attr_name = node.func.attr
                # Accept standard `math.*` calls natively so the undecorated function is valid pure Python!
                if mod_name == "math":
                    cname = "abs" if attr_name == "fabs" else attr_name
                elif mod_name in ("np", "numpy"):
                    if attr_name in (
                        "exp", "exp2", "log", "log2", "sin", "cos", "tanh", "sqrt", "abs", "fabs",
                        "floor", "ceil", "round", "rint", "trunc", "copysign", "isnan", "isinf",
                        "maximum", "minimum", "clip", "power",
                    ):
                        alias_map = {
                            "fabs": "abs",
                            "maximum": "max",
                            "minimum": "min",
                            "clip": "clamp",
                            "power": "pow",
                            "rint": "round",
                        }
                        cname = alias_map.get(attr_name, attr_name)
                    else:
                        raise KproofError(
                            f"line {getattr(node, 'lineno', '?')}: `{mod_name}.{attr_name}(...)` is not a scalar lane op in `@kproof.kernel` — "
                            f"fix: use `math.{attr_name}(...)` or built-ins (`exp`, `log`, `sin`, `cos`, `tanh`, `sqrt`, `floor`, `ceil`, `round`, `min`, `max`, `clamp`)"
                        )
                elif mod_name in ("kproof", "kp"):
                    cname = attr_name
                else:
                    raise KproofError(
                        f"line {getattr(node, 'lineno', '?')}: unsupported attribute call `{mod_name or '<expr>'}.{attr_name}(...)` in `@kproof.kernel` "
                        f"(only `math.*`, `np.*`/`numpy.*`, and `kproof.*` are allowed)"
                    )
            else:
                raise KproofError(f"line {getattr(node, 'lineno', '?')}: unsupported call target in `@kproof.kernel`")
            if cname == "fabs":
                cname = "abs"
            if cname in ("u32_shl", "u32_shr") and len(node.args) == 2:
                a0 = self._emit_expr(node.args[0], u32_ctx=True)
                a1 = (
                    str(int(node.args[1].value))
                    if (
                        isinstance(node.args[1], ast.Constant)
                        and isinstance(node.args[1].value, int)
                        and not isinstance(node.args[1].value, bool)
                    )
                    else self._emit_expr(node.args[1], u32_ctx=True)
                )
                return f"{cname}({a0}, {a1})"
            if cname == "select" and len(node.args) == 3:
                sel_u32 = u32_ctx or self._expr_is_u32_ast(node.args[1]) or self._expr_is_u32_ast(node.args[2])
                c_s = self._emit_expr(node.args[0], u32_ctx=False)
                t_s = self._emit_expr(node.args[1], u32_ctx=sel_u32)
                f_s = self._emit_expr(node.args[2], u32_ctx=sel_u32)
                return f"select({c_s}, {t_s}, {f_s})"
            call_u32 = (
                cname in ("u32_add", "u32_sub", "u32_mul", "u32_and", "u32_or", "u32_xor")
                or (cname in ("min", "max") and (u32_ctx or any(self._expr_is_u32_ast(a) for a in node.args)))
                or (cname in ("to_f32", "to_u8") and len(node.args) == 1 and self._expr_is_u32_ast(node.args[0]))
            )
            args_s = ", ".join(self._emit_expr(a, u32_ctx=call_u32) for a in node.args)
            return f"{cname}({args_s})"
        raise KproofError(f"line {getattr(node, 'lineno', '?')}: unsupported Python expression `{type(node).__name__}` in `@kproof.kernel`")


def kernel(
    fn: Optional[Callable[..., Any]] = None,
    *,
    tier: str = "auto",
    max_bytes: int = 32768,
    max_elems: Optional[int] = None,
    fast_math: bool = True,
    streaming: bool = False,
    lib_path: Optional[Union[str, Path]] = None,
    fallback: Optional[Callable[..., Any]] = None,
    cache: Optional[bool] = None,
) -> Any:
    """
    Decorator compiling a typed Python 1D numeric loop (`f32`, `f64`, `u32`, `u8`, structured `if/else`)
    into a statically verified AVX-512 & AVX2 kernel.

    Set `fast_math=False` to emit strict IEEE-754 `vdivps`/`vsqrtps` (no implicit FMA or reciprocal approx).
    Set `streaming=True` to emit non-temporal streaming stores (`vmovntps`/`vmovntdq` + `sfence`) for
    write-only buffers exceeding L3 cache (enforces 64B pointer alignment).
    If `fallback` is provided and the host is non-x86-64 (e.g. Apple Silicon ARM64) or lacks the
    native library, returns a `FallbackKernel` calling `fallback` transparently.
    """

    def _wrap(func: Callable[..., Any]) -> Any:
        if not is_x86_64() and fallback is not None:
            return FallbackKernel(fallback, f"non-x86-64 host ({platform.machine()})")
        try:
            kproof_src = _PyToKproofLowerer(
                func,
                max_bytes=max_bytes,
                max_elems=max_elems,
                fast_math=fast_math,
                streaming=streaming,
            ).lower()
            from ._compile import compile_kproof

            return compile_kproof(kproof_src, tier=tier, lib_path=lib_path, cache=cache)
        except KproofError as err:
            if fallback is not None and not isinstance(err, VerificationError):
                msg_l = str(err).lower()
                if (
                    not is_x86_64()
                    or "could not locate" in msg_l
                    or "native library" in msg_l
                    or "kproof_ffi" in msg_l
                ):
                    return FallbackKernel(fallback, str(err))
            raise

    if fn is not None:
        return _wrap(fn)
    return _wrap
