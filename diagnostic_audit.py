"""Local aggregate-only manuscript audit. Run from the repository root.
Requires the original raw dataset and the original exported preprocessed CSV.
See --help. No notebook or dataset is modified. Never share raw inputs.
"""
import argparse
import ast
import contextlib
import io
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
    calinski_harabasz_score, adjusted_rand_score, normalized_mutual_info_score)

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "notebooks" / "BD_dataset_preprocessing.ipynb"


def education_fixed(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower()
    if not s:
        return np.nan
    if any(x in s for x in ("illiterate", "not literate", "no formal education")):
        return "Illiterate"
    rules = [
        (r"\b(?:post[\s-]?graduate|msc|m\.a|m\.e|mcom|ma|phd|bed)\b", "Postgraduate"),
        (r"\b(?:undergraduate|graduate|b\.a|b\.e|bcom|b\.com|bba|bds|bsc|btech)\b", "Undergraduate"),
        (r"\b(?:diploma|iti)\b", "Diploma/ITI"),
        (r"\b(?:sslc|high school|puc|secondary|11(?:th)?|12(?:th)?)\b", "Secondary/Pre-University"),
        (r"\b(?:primary|std|class|grade)\b|^(?:[1-9]|10)(?:st|nd|rd|th)?$", "Primary/Secondary"),
    ]
    for pattern, category in rules:
        if re.search(pattern, s):
            return category
    return "Other/Unknown"


def replay(raw_path):
    """Replay local notebook source only up to its first df_subset deduplication.
    Capture original inputs immediately before their respective recodings.
    Fail closed if expected landmarks are absent. No saved outputs are read.
    """
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    env = {"__name__": "__audit__", "display": lambda *a, **k: None}
    captured = {}
    original_read_csv, original_read_excel = pd.read_csv, pd.read_excel
    def local_reader(reader):
        def read(_path, *args, **kwargs):
            return reader(raw_path, *args, **kwargs)
        return read

    def capture(key):
        df = env["df_subset"]
        captured[key] = df[key].copy(deep=True)

    # Block filesystem mutations, process launches and network connections
    # during replay. This is a guardrail, not a sandbox for untrusted code.
    active = False
    def guard(event, args):
        if not active:
            return
        if event == "open":
            mode, flags = args[1], args[2]
            if (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            ):
                raise PermissionError("Notebook write blocked")
        if event.startswith(("socket.", "subprocess.", "os.exec", "os.spawn")) or event in {
            "os.system", "os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.chmod",
            "os.link", "os.symlink", "os.truncate", "os.chdir"
        }:
            raise PermissionError("Notebook side effect blocked")

    # Initialise plotting before activating guard; do not display figures.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: None
    sys.addaudithook(guard)
    pd.read_csv = local_reader(original_read_csv)
    pd.read_excel = local_reader(original_read_excel)
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        active = True
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for cell_number, cell in enumerate(notebook["cells"], 1):
                if cell_number not in {2, 5, 7, 8, 9, 10, 19, 21, 22, 24, 26, 33}:
                    continue
                if cell.get("cell_type") != "code":
                    continue
                source = "".join(cell["source"])
                try:
                    tree = ast.parse(source)
                except SyntaxError:
                    raise RuntimeError(f"Unsupported syntax in preprocessing cell {cell_number}") from None
                for stmt in tree.body:
                    code = ast.unparse(stmt)
                    if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                        if re.search(r"df_subset\[['\"]education_standard['\"]\]\s*=", code):
                            capture("education")
                        if re.search(r"df_subset\[['\"]antipsychotic['\"]\]\s*=", code) and "antipsychotic_map" in code:
                            capture("antipsychotic")
                    calls = [n for n in ast.walk(stmt) if isinstance(n, ast.Call)]
                    dedup = [n for n in calls if isinstance(n.func, ast.Attribute)
                             and n.func.attr == "drop_duplicates"
                             and isinstance(n.func.value, ast.Name)
                             and n.func.value.id == "df_subset"]
                    if dedup:
                        if len(dedup) != 1 or dedup[0].args:
                            raise RuntimeError("Unsupported deduplication call")
                        kwargs = {kw.arg: eval(compile(ast.Expression(kw.value), "<dedup>", "eval"), env)
                                  for kw in dedup[0].keywords if kw.arg is not None}
                        kwargs.pop("inplace", None)
                        before = env["df_subset"].copy(deep=True)
                        if before.shape != (367, 87):
                            raise RuntimeError("Unexpected pre-deduplication dimensions")
                        return before, captured, env["standardize_education"], env["antipsychotic_map"], kwargs
                    # Notebook-only display/plot expressions are unnecessary.
                    if isinstance(stmt, ast.Expr):
                        if not any(isinstance(n.func, ast.Attribute) and
                                   (n.func.attr in {"drop", "rename", "replace", "fillna", "reset_index", "sort_values", "update", "insert", "pop", "extend", "remove"}
                                    or any(k.arg == "inplace" for k in n.keywords))
                                   for n in calls):
                            continue
                    try:
                        exec(compile(ast.Module(body=[stmt], type_ignores=[]), "<preprocessing>", "exec"), env)
                    except Exception as exc:
                        raise RuntimeError(f"Replay failed in preprocessing cell {cell_number}: {type(exc).__name__} (details suppressed)") from None
    finally:
        active = False
        sys.dont_write_bytecode = old_bytecode
        pd.read_csv, pd.read_excel = original_read_csv, original_read_excel
        plt.close("all")
    raise RuntimeError("Expected deduplication landmark not found")


def preprocessing_audit(before, captured, original_education, mapping, kwargs):
    edu, anti = captured["education"], captured["antipsychotic"]
    if not before.index.is_unique or not edu.index.equals(before.index) or not anti.index.equals(before.index):
        raise RuntimeError("Pre-deduplication record alignment failed")
    old_edu, new_edu = edu.map(original_education), edu.map(education_fixed)
    norm = anti.str.strip().str.lower()
    old_anti = norm.map(mapping)
    if not old_edu.equals(before["education_standard"]) or not old_anti.equals(before["antipsychotic"]):
        raise RuntimeError("Original recoding does not reproduce pre-deduplication values")
    fixed, case_only = {}, {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        for target, k in ((fixed, key.strip().lower()), (case_only, key.lower())):
            if k in target and target[k] != value:
                raise RuntimeError("Conflicting medication mapping keys")
            target[k] = value
    new_anti = norm.map(fixed)
    baseline = before.drop_duplicates(**kwargs)
    if len(baseline) != 342:
        raise RuntimeError("Original deduplication does not reproduce 342 records")
    print("PREPROCESSING: pre-deduplication records", len(before))
    old, new = old_edu.fillna("[Missing]"), new_edu.fillna("[Missing]")
    changed = old.ne(new)
    print("Education rule changes:", int(changed.sum()))
    print("Education non-null rule changes:", int((changed & edu.notna()).sum()))
    for (a, b), count in pd.DataFrame({"old": old[changed], "new": new[changed]}).value_counts().items():
        print(f"  {a} -> {b}: {count}")
    recovered = old_anti.isna() & new_anti.notna() & anti.notna()
    casing = recovered & norm.map(case_only).notna()
    blank = anti.notna() & norm.eq("").fillna(False)
    print("Antipsychotic null inputs:", int(anti.isna().sum()))
    print("Antipsychotic blank inputs:", int(blank.sum()))
    print("Original mapping missing:", int(old_anti.isna().sum()))
    print("Recovered by casing:", int(casing.sum()))
    print("Additional whitespace recoveries:", int((recovered & ~casing).sum()))
    print("Still unmapped nonblank:", int((anti.notna() & ~blank & new_anti.isna()).sum()))
    print("Original retained mapping missing:", int(baseline["antipsychotic"].isna().sum()))
    print("Casing losses among original retained records:", int(casing.reindex(baseline.index).sum()) if not kwargs.get("ignore_index") else "unavailable: reset index")
    for name, e, a in (("original", False, False), ("education only", True, False),
                       ("antipsychotic only", False, True), ("both", True, True)):
        work = before.copy()
        if e: work["education_standard"] = new_edu
        if a: work["antipsychotic"] = new_anti
        n = len(work.drop_duplicates(**kwargs))
        print(f"Deduplication {name}: {n}; difference {n-342:+d}")
    return baseline


def demographics(df):
    print("DEMOGRAPHICS: original deduplicated records", len(df))
    # Fixed allowlist; never print arbitrary source categories.
    numeric = ("age", "age_onset", "total_number_of_episodes",
               "total_duration_of_illness_in_months", "total_duration_of_all_episodes_in_months",
               "total_number_of_manic_episodes", "total_number_of_hypomanic_episodes",
               "total_number_of_mixed_episodes", "total_number_of_depressive_episodes",
               "number_of_ip_care_recieved")
    categorical = {
        "gender": ("Male", "Female", "Other"),
        "sex": ("Male", "Female", "Other"),
        "education_standard": ("Illiterate", "Primary/Secondary", "Secondary/Pre-University",
            "Diploma/ITI", "Undergraduate", "Postgraduate", "Other/Unknown"),
        "marital_status": ("Married", "Unmarried", "Single", "Divorced", "Separated", "Widowed"),
        "employment_status": ("Employed", "Unemployed", "Student", "Retired"),
        "occupation": ("Employed", "Unemployed", "Student", "Retired"),
        "hospitalized": ("Yes", "No"),
        "suicidal_attempt": ("Yes", "No"),
        "social_dysfunction": ("Yes", "No"),
        "relationship_dysfunction": ("Yes", "No"),
        "occupational_dysfunction": ("Yes", "No"),
    }
    for col in numeric:
        if col not in df: continue
        x = pd.to_numeric(df[col], errors="coerce")
        print(col, "n", x.count(), "missing", x.isna().sum(), "mean", x.mean(),
              "SD", x.std(), "median", x.median(), "Q1", x.quantile(.25), "Q3", x.quantile(.75))
    for col, levels in categorical.items():
        if col not in df: continue
        x = df[col].astype("string").str.strip().str.casefold()
        counts = {level: int(x.eq(level.casefold()).sum()) for level in levels}
        counts["Unlisted"] = int(x.notna().sum()) - sum(counts.values())
        counts["Missing"] = int(x.isna().sum())
        print(col, counts)


def models(k):
    return {"K-Means": KMeans(n_clusters=k, random_state=42, n_init="auto"),
            "Ward": AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward"),
            "GMM": GaussianMixture(n_components=k, random_state=42)}


def metrics(X, y):
    return dict(silhouette=silhouette_score(X, y), DB=davies_bouldin_score(X, y),
                CH=calinski_harabasz_score(X, y))


def agreement(a, b):
    return dict(ARI=adjusted_rand_score(a, b), NMI=normalized_mutual_info_score(a, b))


def clustering(X):
    if X.shape != (342, 168) or not np.isfinite(X.to_numpy(dtype=float)).all():
        raise RuntimeError("Unexpected original matrix dimensions or nonfinite values")
    unknown = [c for c in X if "_Unknown" in c]
    if len(unknown) != 64:
        raise RuntimeError("Expected 64 Unknown columns")
    original = {}
    for k in range(2, 11):
        for name, model in models(k).items():
            y = model.fit_predict(X)
            m = metrics(X, y)
            if name == "K-Means": m["WCSS"] = model.inertia_
            if name == "GMM": m.update(AIC=model.aic(X), BIC=model.bic(X))
            print("Original", k, name, m)
            if k == 3:
                original[name] = y
                print("Sizes:", np.bincount(y).tolist())
                expected = (0.245421, 1.645275, 114.865810) if name == "Ward" else (0.265246, 1.432613, 124.618042)
                print("Matches recorded k=3 metrics:", int(np.allclose(
                    [m["silhouette"], m["DB"], m["CH"]], expected, rtol=0, atol=0.000001)))
    for a, b in itertools.combinations(original, 2):
        print("Original agreement", a, b, agreement(original[a], original[b]))
    reduced = X.drop(columns=unknown)
    for name, model in models(3).items():
        y = model.fit_predict(reduced)
        print("Reduced", name, metrics(reduced, y), "sizes", np.bincount(y).tolist())
        print("Original vs reduced", name, agreement(original[name], y))


def versions():
    print("Python", sys.version.split()[0])
    allowed = {"numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl",
               "matplotlib", "seaborn", "openpyxl", "xlrd", "ipython", "missingno"}
    result = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    for line in result.stdout.splitlines():
        if "==" in line:
            name, version = line.split("==", 1)
            if name.lower().replace("_", "-") in allowed and re.fullmatch(r"[A-Za-z0-9.+!_-]+", version):
                print(line)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True, help="Original local raw dataset")
    p.add_argument("--processed", type=Path, default=ROOT / "notebooks" / "Bipolar_preprocessed.csv",
                   help="Original exported 342 x 168 CSV, not a corrected export")
    p.add_argument("--preprocessing-only", action="store_true", help="Skip clustering and package freeze")
    args = p.parse_args()
    failures = 0
    try:
        demographics(preprocessing_audit(*replay(args.raw.resolve())))
    except Exception as exc:
        failures += 1
        # Only explicitly authored errors are safe to display; no traceback.
        print("Preprocessing audit unavailable:", str(exc) if type(exc) is RuntimeError else type(exc).__name__)
    if args.preprocessing_only:
        return int(bool(failures))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clustering(pd.read_csv(args.processed))
    except Exception as exc:
        failures += 1
        print("Clustering audit unavailable:", type(exc).__name__)
    try:
        versions()
    except Exception:
        failures += 1
        print("Package freeze unavailable")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
