#!/usr/bin/env python3
"""Static check of client code against the MotifCompendium package API.

Scans .py files and the code cells of .ipynb notebooks for uses of MotifCompendium
(module aliases such as ``import MotifCompendium.utils.motif as utils_motif``,
``MotifCompendium.X``, ``from MotifCompendium... import ...``) and checks them against
the package found in ``--src`` (default: ``<repo>/src``, next to this tool):

  - every referenced module and attribute exists;
  - every call binds to the callee's signature (literal positional count and keyword
    names, with ``inspect.signature(...).bind``);
  - method calls on MotifCompendium objects bind to MotifCompendium methods. Compendium
    objects are found heuristically: names such as ``mc``, ``mc_x``, ``x_mc``, values
    returned by package calls annotated as returning a MotifCompendium, ``mc[...]`` and
    chained calls, and parameters annotated as MotifCompendium;
  - the result of a call that returns a tuple in v1 but a single value in next_version
    (``TUPLE_RESULTS``) is not assigned to a single target;
  - ``cluster()`` is not given next_version's multi-step arguments (``CLUSTER_RECIPES``: a
    literal list of algorithms or of algorithm_kwargs, ``cluster_on``, ``cluster_within_on``,
    ``cluster_on_weight``), which are recipes in ``MotifCompendium.analysis.clustering``.

Output: one ``file:line: problem`` line per problem (``file:cell C:line`` in notebooks, C
counting all cells from 0), then a per-file summary. Exit code 1 if any problem was found
(2 for usage errors), else 0. Calls with ``*args``/``**kwargs`` are checked for their
literal keyword names only. Shadowed aliases and dynamic attributes are not followed.

Optional (``--notes``): notes for calls that bind but whose defaults or results differ
from next_version (see docs/source/porting_from_next_version.md). Notes never change the
exit code. ``--unresolved`` lists calls of MotifCompendium-only method names on
receivers that were not recognized as compendiums.

Usage:
    python tools/check_client_api.py [--src SRC] [--notes] [--unresolved] PATH [PATH ...]
"""

from __future__ import annotations

import argparse
import ast
import collections
import importlib
import inspect
import json
import os
import re
import sys

PKG = "MotifCompendium"

# Receivers recognised by name as MotifCompendium objects
MC_NAME = re.compile(r"^(mc|mcs|mc_\w+|\w+_mc|\w+_mc_\w+)$")

# next_version MotifCompendium methods (da4a6ec). A missing one is reported even on a
# receiver recognised only by its name.
NV_METHODS = {
    "save", "validate", "get_standard_motif_stack", "columns", "rename_columns",
    "delete_columns", "images", "get_images", "set_images", "add_logos",
    "add_logo_stacks", "rename_images", "delete_images", "sort", "copy",
    "get_similarity_slice", "cluster", "clustering_quality", "cluster_averages",
    "motif_collection_html", "summary_table_html", "update_from_summary_table",
    "heatmap", "add_motif_strings", "symmetricness", "extend", "assign_label_from_motifs",
}
# Method names too common to report as unresolved on unrecognised receivers
GENERIC_METHODS = {"save", "validate", "columns", "images", "sort", "copy", "extend", "heatmap"}

# Calls that bind on v1 but whose defaults, columns or return values differ from
# next_version. key: qualified name, or ".method" for MotifCompendium methods; value: list
# of (silencers, triggers, note). A note is printed when any trigger argument is passed
# (always if triggers is None) and no silencer argument is passed (by keyword or position).
# See docs/source/porting_from_next_version.md.
NOTES = {
    ".get_similarity_slice": [((), ("with_names",), "with_names= is motif_names='name' in v1")],
    "MotifCompendium.build_from_pfm": [(("prefix_names", "file_col"), None, "metadata name, posneg, file (next_version: '<set>-<name>', posneg, source; pass prefix_names=True, file_col='source')")],
    "MotifCompendium.build_from_modisco": [((), None, "metadata name, num_seqlets, posneg, avg_contrib, avgdist_summit, model (next_version: name, num_seqlets, model, posneg, avg_dist_from_summit; the same median distance)")],
    "MotifCompendium.utils.plotting.LogoPlottingInput": [(("ic_scale",), None, "ic_scale is the 2nd positional parameter (next_version: revcomp); not IC-scaled by default, as next_version"),
                                                         ((), ("trim",), "trim takes the tuple form; no length")],
    "MotifCompendium.utils.plotting.plot_motif": [(("ic_scale",), None, "(motif, trim, encode, show, save_loc); trim is None/('trim', v)/('length', n), no length")],
    "MotifCompendium.utils.plotting.plot_motif_stack": [(("ic_scale",), None, "4th positional is trim, no length; then encode, show, save_loc, parallel")],
    "MotifCompendium.utils.loader.load_pfm": [((), None, "returns (motifs, metadata DataFrame) (next_version: (pfms, names))")],
    "MotifCompendium.utils.loader.load_pfms": [((), None, "returns (motifs, metadata[name, file]) with unprefixed names (next_version: (motifs, '<set>-<name>' names, files))")],
    "MotifCompendium.utils.loader.load_modisco": [((), None, "returns (motifs, metadata DataFrame); 2nd positional is load_subpatterns (next_version: score_type; a 5-tuple)")],
    "MotifCompendium.utils.loader.load_modiscos": [((), None, "returns (motifs, metadata DataFrame) (next_version: a 6-tuple)")],
    "MotifCompendium.utils.clustering.cluster": [((), None, "signature (similarity_matrix, similarity_threshold, algorithm, *, motifs, ...) (next_version: (motifs, similarity_matrix, alignment_rc_matrix, alignment_h_matrix, algorithm, ...))")],
    ".cluster": [(("algorithm",), None, "the default algorithm is \"cpm_leiden\" alone (next_version: [\"cpm_leiden\", \"k_centroids\"], which is MotifCompendium.analysis.clustering.chain(mc, ...))")],
}

# next_version's multi-step cluster() arguments, which are recipes in v1
# (MotifCompendium.analysis.clustering): passing one is reported as a problem (cluster() takes
# them through **kwargs, so they bind). key: ".method" for MotifCompendium methods, or a
# qualified name; value: {argument: what to use instead}. "algorithm" and "algorithm_kwargs" are
# reported when given as a literal list or tuple (by keyword or position).
CLUSTER_RECIPES = {
    ".cluster": {
        "algorithm": "a list of algorithms is MotifCompendium.analysis.clustering.chain(mc, algorithms, ...)",
        "algorithm_kwargs": "one dict per step is MotifCompendium.analysis.clustering.chain(mc, algorithms, algorithm_kwargs=[...])",
        "cluster_on": "use MotifCompendium.analysis.clustering.cluster_on(mc, on, ...)",
        "cluster_within_on": "use MotifCompendium.analysis.clustering.cluster_on(mc, on, cluster_within=...)",
        "cluster_on_weight": "use weight_col=, or MotifCompendium.analysis.clustering.cluster_on(mc, on, weight_col=...)",
    },
    "MotifCompendium.utils.clustering.cluster": {
        "algorithm": "it runs one algorithm (a list of algorithms is MotifCompendium.analysis.clustering.chain(mc, algorithms, ...))",
        "algorithm_kwargs": "it takes one dict (one per step is MotifCompendium.analysis.clustering.chain())",
    },
}

# Calls that return a tuple in v1 but a single value in next_version: assigning the result
# to a single target (next_version's ``x = f(...)``) is reported as a problem.
# key: qualified name; value: what v1 returns.
TUPLE_RESULTS = {
    "MotifCompendium.utils.motif.remove_motif_component": "(main_motifs_updated, scaled_removed_motifs) (next_version: main_motifs_updated only)",
}


class Placeholder:
    def __repr__(self):
        return "<arg>"


ARG = Placeholder()


def _load_src(path):
    if path.endswith(".ipynb"):
        try:
            nb = json.load(open(path))
        except Exception as e:  # noqa: BLE001
            return None, f"cannot read notebook: {e}"
        cells = []
        for i, c in enumerate(nb.get("cells", [])):
            if c.get("cell_type") != "code":
                continue
            src = c.get("source", "")
            src = "".join(src) if isinstance(src, list) else src
            # IPython magics and shell escapes are not Python
            lines = [("pass  # " + l) if l.lstrip().startswith(("!", "%", "?")) else l for l in src.split("\n")]
            cells.append((i, "\n".join(lines)))
        return cells, None
    try:
        return [(None, open(path).read())], None
    except Exception as e:  # noqa: BLE001
        return None, f"cannot read: {e}"


def _iter_files(paths):
    for p in paths:
        if os.path.isdir(p):
            for dp, dn, fn in os.walk(p):
                dn[:] = sorted(d for d in dn if not d.startswith(".") and d != "__pycache__")
                for f in sorted(fn):
                    if f.endswith((".py", ".ipynb")):
                        yield os.path.join(dp, f)
        else:
            yield p


class Checker:
    def __init__(self, show_notes, show_unresolved):
        self.show_notes = show_notes
        self.show_unresolved = show_unresolved
        self.mc_cls = importlib.import_module(PKG).MotifCompendium
        self.mc_methods = {n for n, _ in inspect.getmembers(self.mc_cls) if not n.startswith("__")}
        self.mc_instance_attrs = self._instance_attrs(self.mc_cls)
        self.module_cache = {}
        self.problems = []  # (file, loc, msg)
        self.notes = []
        self.unresolved = []
        self.n_checked_calls = 0

    @staticmethod
    def _instance_attrs(cls):
        attrs = set()
        try:
            tree = ast.parse(inspect.getsource(cls))
        except (OSError, TypeError, SyntaxError):
            return attrs
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self" and isinstance(n.ctx, ast.Store):
                attrs.add(n.attr)
        return attrs

    def _module(self, name):
        if name not in self.module_cache:
            try:
                self.module_cache[name] = (importlib.import_module(name), None)
            except Exception as e:  # noqa: BLE001
                self.module_cache[name] = (None, f"{type(e).__name__}: {e}")
        return self.module_cache[name]

    # ---------------------------------------------------------------- per file
    def check_file(self, path):
        cells, err = _load_src(path)
        if err:
            self.problems.append((path, "", err))
            return
        self.path = path
        self.aliases = {}  # name -> (object, qualified name)
        self.typed = set()  # names known to hold a MotifCompendium
        for cell, src in cells:
            self.cell = cell
            try:
                tree = ast.parse(src)
            except SyntaxError as e:
                self._problem(e, f"syntax error: {e.msg}")
                continue
            self._check_tree(tree)

    def _loc(self, node):
        line = getattr(node, "lineno", "?")
        return f"cell {self.cell}:{line}" if self.cell is not None else f"{line}"

    def _problem(self, node, msg):
        self.problems.append((self.path, self._loc(node), msg))

    def _note(self, node, msg):
        self.notes.append((self.path, self._loc(node), msg))

    def _check_tree(self, tree):
        # Imports first (in source order), so later references resolve
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] != PKG:
                        continue
                    mod, err = self._module(a.name)
                    if mod is None:
                        self._problem(node, f"import {a.name}: module not found ({err})")
                        if a.asname:
                            self.aliases[a.asname] = (None, a.name)
                        continue
                    if a.asname:
                        self.aliases[a.asname] = (mod, a.name)
                    else:
                        self.aliases[PKG] = (self._module(PKG)[0], PKG)
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == PKG and node.level == 0:
                mod, err = self._module(node.module)
                if mod is None:
                    self._problem(node, f"from {node.module} import ...: module not found ({err})")
                    for a in node.names:
                        self.aliases[a.asname or a.name] = (None, f"{node.module}.{a.name}")
                    continue
                for a in node.names:
                    if a.name == "*":
                        continue
                    q = f"{node.module}.{a.name}"
                    if hasattr(mod, a.name):
                        obj = getattr(mod, a.name)
                    else:
                        obj, err = self._module(q)
                        if obj is None:
                            self._problem(node, f"from {node.module} import {a.name}: no such name")
                            self.aliases[a.asname or a.name] = (None, q)
                            continue
                    self.aliases[a.asname or a.name] = (obj, q)
        # Typed compendium variables: assignments from compendium-returning expressions
        self.memo = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg in node.args.args + node.args.kwonlyargs + node.args.posonlyargs:
                    if arg.annotation is not None and "MotifCompendium" in ast.unparse(arg.annotation):
                        self.typed.add(arg.arg)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if self._is_compendium(node.value, strict=True):
                    self.typed.add(node.targets[0].id)
        # References and calls
        call_funcs = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                call_funcs.add(id(node.func))
                self._check_call(node)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Call):
                self._check_tuple_result(node)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and id(node) not in call_funcs:
                self._resolve(node)  # reports missing attributes
                if self._is_compendium(node.value, strict=True) and node.attr not in self.mc_methods \
                        and node.attr not in self.mc_instance_attrs and isinstance(node.ctx, ast.Load):
                    self._problem(node, f"MotifCompendium has no attribute {node.attr!r}")

    def _check_tuple_result(self, node):
        """A TUPLE_RESULTS call assigned to a single target (not unpacked)."""
        r = self._resolve(node.value.func)
        if r is None or r[0] is None:
            return
        obj, q = r
        key = q if q in TUPLE_RESULTS else getattr(obj, "__module__", "") + "." + getattr(obj, "__qualname__", "")
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if key in TUPLE_RESULTS and not all(isinstance(t, (ast.Tuple, ast.List)) for t in targets):
            self._problem(node, f"{q}() returns {TUPLE_RESULTS[key]}: unpack the result")

    # ---------------------------------------------------------------- resolution
    def _resolve(self, node):
        """(object, qualified name) for a package reference, or None if not one."""
        key = id(node)
        if key in self.memo:
            return self.memo[key]
        res = None
        if isinstance(node, ast.Name) and node.id in self.aliases:
            res = self.aliases[node.id]
        elif isinstance(node, ast.Attribute):
            base = self._resolve(node.value)
            if base is not None and base[0] is not None:
                obj, q = base
                if hasattr(obj, node.attr):
                    res = (getattr(obj, node.attr), f"{q}.{node.attr}")
                elif inspect.ismodule(obj):
                    sub, err = self._module(f"{obj.__name__}.{node.attr}")
                    if sub is not None:
                        res = (sub, f"{q}.{node.attr}")
                    else:
                        self._problem(node, f"{q}.{node.attr}: no such attribute or module")
                        res = (None, f"{q}.{node.attr}")
                elif inspect.isclass(obj) and node.attr in self._instance_attrs(obj):
                    res = None
                else:
                    self._problem(node, f"{q}.{node.attr}: no such attribute")
                    res = (None, f"{q}.{node.attr}")
            elif base is not None:
                # Through an alias whose module failed to import: report each use once
                if isinstance(node.value, ast.Name):
                    self._problem(node, f"{base[1]}.{node.attr}: module {base[1]} not found")
                res = (None, f"{base[1]}.{node.attr}")
        self.memo[key] = res
        return res

    @staticmethod
    def _returns_compendium(obj):
        try:
            ann = inspect.signature(obj).return_annotation
        except (TypeError, ValueError):
            return False
        if ann is inspect.Signature.empty:
            return False
        s = ann if isinstance(ann, str) else getattr(ann, "__name__", str(ann))
        return "MotifCompendium" in s and "list" not in s and "tuple" not in s

    def _is_compendium(self, node, strict=False):
        """Whether an expression evaluates to a MotifCompendium (strict: provably, not by name)."""
        if isinstance(node, ast.Name):
            if node.id in self.typed:
                return True
            return (not strict) and bool(MC_NAME.match(node.id)) and node.id not in self.aliases
        if isinstance(node, ast.Subscript):
            # mc["col"] / mc[Args.col] / mc[f"..."] / mc[name] give a column (pd.Series) or are
            #   ambiguous; masks, slices, index lists and comparisons give a MotifCompendium
            key = node.slice
            if isinstance(key, (ast.Constant, ast.JoinedStr, ast.Attribute, ast.Name)):
                return False
            return self._is_compendium(node.value, strict)
        if isinstance(node, ast.Call):
            f = node.func
            r = self._resolve(f)
            if r is not None and r[0] is not None:
                if inspect.isclass(r[0]) and r[0] is self.mc_cls:
                    return True
                return self._returns_compendium(r[0])
            if isinstance(f, ast.Attribute) and f.attr in self.mc_methods and self._is_compendium(f.value, strict):
                meth = getattr(self.mc_cls, f.attr)
                if f.attr == "sort":  # returns None when inplace=True
                    return not any(k.arg == "inplace" and not (isinstance(k.value, ast.Constant) and k.value.value is False) for k in node.keywords)
                return self._returns_compendium(meth)
        return False

    # ---------------------------------------------------------------- calls
    def _bind(self, node, sig, label, prefix=()):
        has_star = any(isinstance(a, ast.Starred) for a in node.args)
        has_dstar = any(k.arg is None for k in node.keywords)
        npos = len(node.args)
        kws = {k.arg: ARG for k in node.keywords if k.arg is not None}
        self.n_checked_calls += 1
        if not has_star and not has_dstar:
            try:
                return set(sig.bind(*prefix, *([ARG] * npos), **kws).arguments)
            except TypeError as e:
                self._problem(node, f"{label}(): {e} {self._sig_hint(sig, prefix)}")
            return set(kws)
        params = sig.parameters
        var_kw = any(p.kind is p.VAR_KEYWORD for p in params.values())
        for k in kws:
            p = params.get(k)
            if (p is None and not var_kw) or (p is not None and p.kind is p.POSITIONAL_ONLY):
                self._problem(node, f"{label}(): unexpected keyword argument {k!r} {self._sig_hint(sig, prefix)}")
        if not has_star:
            n_pos_params = sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params.values()) - len(prefix)
            if npos > n_pos_params and not any(p.kind is p.VAR_POSITIONAL for p in params.values()):
                self._problem(node, f"{label}(): takes {n_pos_params} positional arguments but {npos} were given {self._sig_hint(sig, prefix)}")
        positional = [p.name for p in params.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)][len(prefix):]
        return set(kws) | set(positional[:npos])

    @staticmethod
    def _sig_hint(sig, prefix):
        out, star = [], False
        for p in list(sig.parameters.values())[len(prefix):]:
            if p.kind is p.VAR_POSITIONAL:
                out.append("*" + p.name)
                star = True
            elif p.kind is p.VAR_KEYWORD:
                out.append("**" + p.name)
            else:
                if p.kind is p.KEYWORD_ONLY and not star:
                    out.append("*")
                    star = True
                out.append(p.name)
        return f"[signature: ({', '.join(out)})]"

    def _notes(self, node, key, label, passed):
        # A trigger passed as a literal False/None (e.g. compute_quality_stats=False) is off
        off = {k.arg for k in node.keywords
               if isinstance(k.value, ast.Constant) and k.value.value in (False, None)}
        for silencers, triggers, msg in NOTES.get(key, []):
            if triggers is not None and not ((passed - off) & set(triggers)):
                continue
            if passed & set(silencers):
                continue
            self._note(node, f"{label}(): {msg}")

    def _check_recipes(self, node, key, label, sig, prefix=()):
        """next_version's multi-step cluster() arguments (CLUSTER_RECIPES)."""
        rules = CLUSTER_RECIPES.get(key)
        if not rules:
            return
        positional = [p.name for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)][len(prefix):]
        given = {k.arg: k.value for k in node.keywords if k.arg is not None}
        for name, value in zip(positional, node.args):
            if isinstance(value, ast.Starred):
                break
            given.setdefault(name, value)
        for arg, instead in rules.items():
            if arg not in given:
                continue
            if arg in ("algorithm", "algorithm_kwargs") and not isinstance(given[arg], (ast.List, ast.Tuple, ast.ListComp)):
                continue  # One algorithm, one dict (or not a literal)
            self._problem(node, f"{label}(): {arg} is a next_version multi-step argument: {instead}")

    def _check_call(self, node):
        f = node.func
        r = self._resolve(f)
        if r is not None:
            obj, q = r
            if obj is None:
                return  # already reported
            if inspect.ismodule(obj):
                self._problem(node, f"{q}: a module is not callable")
                return
            try:
                sig = inspect.signature(obj)
            except (TypeError, ValueError):
                return
            passed = self._bind(node, sig, q)
            key = getattr(obj, "__module__", "") + "." + getattr(obj, "__qualname__", "")
            self._check_recipes(node, q if q in CLUSTER_RECIPES else key, q, sig)
            if self.show_notes:
                key = q if q in NOTES else key
                self._notes(node, key, q, passed)
            return
        # Method call on a compendium
        if not isinstance(f, ast.Attribute):
            return
        name = f.attr
        if self._is_compendium(f.value):
            strict = self._is_compendium(f.value, strict=True)
            if name in self.mc_methods:
                attr = inspect.getattr_static(self.mc_cls, name)
                if isinstance(attr, property):
                    self._problem(node, f"MotifCompendium.{name} is a property, not callable")
                    return
                meth = getattr(self.mc_cls, name)
                try:
                    sig = inspect.signature(meth)
                except (TypeError, ValueError):
                    return
                prefix = (ARG,) if isinstance(attr, (type(lambda: 0),)) else ()
                passed = self._bind(node, sig, f"MotifCompendium.{name}", prefix)
                self._check_recipes(node, "." + name, f"MotifCompendium.{name}", sig, prefix)
                if self.show_notes:
                    self._notes(node, "." + name, f"MotifCompendium.{name}", passed)
            elif strict or name in NV_METHODS:
                self._problem(node, f"MotifCompendium has no method {name!r}")
        elif name in (self.mc_methods | NV_METHODS) - GENERIC_METHODS and not name.startswith("_"):
            self.unresolved.append((self.path, self._loc(node), f"{ast.unparse(f.value)[:40]}.{name}(): receiver not recognised as a MotifCompendium"))


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("paths", nargs="+", help="files or directories (.py, .ipynb)")
    ap.add_argument("--src", default=os.path.join(here, "..", "src"), help="directory that contains the MotifCompendium package (default: %(default)s)")
    ap.add_argument("--notes", action="store_true", help="also print notes on calls whose next_version behaviour needs extra arguments")
    ap.add_argument("--unresolved", action="store_true", help="also list MotifCompendium-only method calls on unrecognised receivers")
    ap.add_argument("--summary-only", action="store_true", help="print only the per-file summary")
    args = ap.parse_args(argv)
    src = os.path.abspath(args.src)
    if not os.path.isdir(os.path.join(src, PKG)):
        print(f"error: no {PKG} package in {src}", file=sys.stderr)
        return 2
    sys.path.insert(0, src)
    import warnings
    warnings.filterwarnings("ignore")
    pkg = importlib.import_module(PKG)
    if not os.path.abspath(pkg.__file__).startswith(src):
        print(f"error: {PKG} imported from {pkg.__file__}, not {src}", file=sys.stderr)
        return 2
    ch = Checker(args.notes, args.unresolved)
    files = list(_iter_files(args.paths))
    for f in files:
        ch.check_file(f)
    if not args.summary_only:
        for f, loc, msg in ch.problems:
            print(f"{f}:{loc}: {msg}")
        if args.notes:
            for f, loc, msg in ch.notes:
                print(f"{f}:{loc}: note: {msg}")
        if args.unresolved:
            for f, loc, msg in ch.unresolved:
                print(f"{f}:{loc}: unresolved: {msg}")
    per = collections.defaultdict(lambda: [0, 0, 0])
    for f, _, _ in ch.problems:
        per[f][0] += 1
    for f, _, _ in ch.notes:
        per[f][1] += 1
    for f, _, _ in ch.unresolved:
        per[f][2] += 1
    print(f"\nSummary ({PKG} from {src}; {len(files)} files, {ch.n_checked_calls} calls bound)")
    print(f"{'problems':>8} {'notes':>6} {'unres.':>6}  file")
    for f in files:
        if f in per:
            p, n, u = per[f]
            print(f"{p:8d} {n if args.notes else '-':>6} {u if args.unresolved else '-':>6}  {f}")
    print(f"{len(ch.problems):8d} {len(ch.notes) if args.notes else '-':>6} {len(ch.unresolved) if args.unresolved else '-':>6}  total")
    return 1 if ch.problems else 0


if __name__ == "__main__":
    sys.exit(main())
