"""Compare on selection data, then freeze one choice before its outer check.

Examples:
  python scripts/run_server.py compare --model lightgbm --candidate lightgbm_raw
  python scripts/run_server.py finalize --n-jobs 8 --folds 3

No network, account access, or competition submission is performed.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprints(data_dir):
    return {name: _sha256(data_dir / name) for name in ("train.csv", "test.csv", "sample_submission.csv")}


def _configure(args):
    """Set numerical thread limits before importing any numerical modules."""
    if args.n_jobs < 1 or args.folds < 2:
        raise ValueError("n-jobs must be positive and folds must be at least 2.")
    args.data_dir = Path(args.data_dir).expanduser().resolve()
    args.output_dir = Path(args.output_dir).expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.n_jobs)
    os.environ["MPLCONFIGDIR"] = str(args.output_dir / ".mplconfig")
    os.environ["MPLBACKEND"] = "Agg"
    sys.path.insert(0, str(ROOT / "src"))
    fallback = Path("/tmp/fraud-competition-deps")
    missing = [name for name in ("lightgbm", "catboost") if importlib.util.find_spec(name) is None]
    if missing and fallback.is_dir() and str(fallback) not in sys.path:
        # Append so an existing system installation always takes precedence.
        sys.path.append(str(fallback))


def _versions():
    versions = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scikit-learn", "matplotlib", "lightgbm", "catboost", "xgboost"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _collect_experiments(output):
    experiments, skipped = [], []
    for path in sorted((output / "experiments").glob("*/metrics.json")):
        try:
            result = _read_json(path)
            metrics = result.get("selection_metrics") or {}
            auc = metrics.get("roc_auc")
            if not isinstance(auc, (int, float)) or not math.isfinite(auc) or not 0 <= auc <= 1:
                raise ValueError("missing or invalid selection ROC-AUC")
            config = result.get("config") or {}
            if config.get("evaluate_holdout") is True or result.get("holdout_metrics") is not None:
                raise ValueError("candidate was evaluated on outer holdout; excluded from selection")
            if config.get("feature_transform") not in (None, "add_features"):
                raise ValueError("unknown feature transform")
            result["config"] = config
            result["candidate"] = path.parent.name
            result["features"] = "engineered" if config.get("feature_transform") else "raw"
            result["source_metrics_sha256"] = _sha256(path)
            experiments.append(result)
        except (ValueError, TypeError, OSError) as error:
            skipped.append({"path": str(path), "reason": str(error)})
    if not experiments:
        raise RuntimeError("No successful selection-only candidates found in experiments/*/metrics.json.")
    # Comparing scores from different splits is not a valid selection rule.
    signatures = {
        (item.get("seed", 42), item["train_rows"], item["test_rows"],
         item["config"].get("holdout_size", .2), item["config"].get("validation_size", .2),
         item["selection_metrics"].get("rows")) for item in experiments
    }
    if len(signatures) != 1:
        raise ValueError("Candidates use different dataset sizes/seeds/splits; compare them on the same selection split first.")
    return experiments, skipped


def _train_config(args, best, final):
    from fraud_features import add_features
    from fraud_pipeline import TrainConfig
    config = best.get("config") or {}
    return TrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir / ("final_model" if final else "experiments" + "/" + best["candidate"]),
        model=best["model"], seed=best.get("seed", 42),
        folds=args.folds if final else 0, n_jobs=args.n_jobs,
        quick=config.get("quick", False), evaluate_holdout=final,
        holdout_size=config.get("holdout_size", .2),
        validation_size=config.get("validation_size", .2),
        feature_transform=add_features if config.get("feature_transform") else None,
        model_params=config.get("model_params", {}),
    )


def compare(args):
    from fraud_pipeline import run_training
    if (args.output_dir / "selection_decision.json").exists():
        raise RuntimeError("Selection is already frozen. Use a new output directory for another development experiment.")
    if not args.candidate or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.candidate):
        raise ValueError("candidate must contain only letters, digits, hyphens and underscores.")
    params = json.loads(args.model_params)
    if not isinstance(params, dict):
        raise ValueError("model-params must be a JSON object.")
    metrics_path = args.output_dir / "experiments" / args.candidate / "metrics.json"
    if metrics_path.exists():
        raise FileExistsError(f"Candidate already exists; use a new candidate name: {metrics_path}")
    candidate = {"candidate": args.candidate, "model": args.model, "seed": args.seed,
                 "config": {"quick": args.quick, "model_params": params,
                            "feature_transform": "add_features" if args.features == "engineered" else None}}
    result = run_training(_train_config(args, candidate, final=False))
    result.update(candidate=args.candidate, features=args.features,
                  data_fingerprint=_fingerprints(args.data_dir), versions=_versions())
    _write_json(metrics_path, result)
    print(json.dumps({"candidate": args.candidate, "selection_metrics": result["selection_metrics"]}, ensure_ascii=False), flush=True)


def _profile_and_plot(args, comparison):
    import matplotlib.pyplot as plt
    import pandas as pd
    from fraud_features import add_features
    from fraud_pipeline import TrainConfig, _load_data
    train, test, _ = _load_data(TrainConfig(data_dir=args.data_dir, output_dir=args.output_dir))
    base = train.drop(columns=["id", "is_fraud"])
    summary = {
        "train_rows": len(train), "test_rows": len(test),
        "positive_rate": float(train["is_fraud"].mean()), "features": list(base.columns),
        "derived_features": [name for name in add_features(base.head(100)) if name not in base],
        "data_fingerprint": _fingerprints(args.data_dir), "versions": _versions(),
        "student_name": args.student_name, "student_number": args.student_number,
    }
    profile = pd.DataFrame({"dtype": base.dtypes.astype(str),
                            "missing_rate": base.isna().mean(),
                            "unique_values": base.nunique(dropna=True)})
    profile.to_csv(args.output_dir / "data_profile.csv", index_label="feature")
    _write_json(args.output_dir / "data_summary.json", summary)
    figures = args.output_dir / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    train["is_fraud"].value_counts().reindex([0, 1], fill_value=0).plot.bar(ax=axes[0], color=["#4c78a8", "#e45756"])
    axes[0].set(title="Target distribution", xlabel="is_fraud", ylabel="Rows")
    profile["missing_rate"].sort_values(ascending=False).head(15).plot.barh(ax=axes[1], color="#72b7b2")
    axes[1].set(title="Missing-value rates (top 15)", xlabel="Rate")
    fig.tight_layout()
    fig.savefig(figures / "01_data_overview.png", dpi=150)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(10, max(4, len(comparison) * .4)))
    ordered = comparison.sort_values("roc_auc")
    axis.barh(ordered["candidate"], ordered["roc_auc"], color="#4c78a8")
    axis.set(xlabel="Selection ROC-AUC (used for model choice)", title="Candidate comparison")
    fig.tight_layout()
    fig.savefig(figures / "03_model_comparison.png", dpi=150)
    plt.close(fig)
    return summary


def _final_plots_and_thresholds(output, final_result):
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                                 precision_recall_curve, precision_score, recall_score,
                                 roc_auc_score, roc_curve)
    holdout = pd.read_csv(final_result["paths"]["holdout_predictions"])
    truth, probability = holdout["y_true"].to_numpy(), holdout["y_pred"].to_numpy()
    fpr, tpr, _ = roc_curve(truth, probability)
    precision, recall, _ = precision_recall_curve(truth, probability)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(fpr, tpr, label=f"AUC = {roc_auc_score(truth, probability):.6f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(title="Selected model: outer holdout ROC", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend()
    axes[1].plot(recall, precision, label=f"AP = {average_precision_score(truth, probability):.6f}")
    axes[1].axhline(float(truth.mean()), linestyle="--", color="gray", label="Fraud prevalence")
    axes[1].set(title="Selected model: outer holdout PR", xlabel="Recall", ylabel="Precision")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "figures" / "02_holdout_roc_pr.png", dpi=150)
    plt.close(fig)
    rows = []
    # Descriptive operating points, never used to change the selected model.
    for threshold in (.01, .02, .05, .10, .20, .50):
        predicted = probability >= threshold
        tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
        rows.append({"threshold": threshold, "precision": precision_score(truth, predicted, zero_division=0),
                     "recall": recall_score(truth, predicted, zero_division=0),
                     "f1": f1_score(truth, predicted, zero_division=0),
                     "false_positives": int(fp), "false_negatives": int(fn),
                     "true_positives": int(tp), "true_negatives": int(tn),
                     "scope": "outer holdout descriptive only; not a tuned threshold"})
    pd.DataFrame(rows).to_csv(output / "threshold_analysis.csv", index=False)


def _package(args, decision, final_result, summary, report):
    output = args.output_dir
    source = output / "source"
    (source / "src").mkdir(parents=True, exist_ok=True)
    (source / "scripts").mkdir(exist_ok=True)
    for path in sorted((ROOT / "src").glob("*.py")):
        shutil.copy2(path, source / "src" / path.name)
    for name in ("run_server.py", "build_notebook.py"):
        shutil.copy2(ROOT / "scripts" / name, source / "scripts" / name)
    (source / "tests").mkdir(exist_ok=True)
    for path in sorted((ROOT / "tests").glob("*.py")):
        shutil.copy2(path, source / "tests" / path.name)
    for name in ("credit_card_fraud_s6e11.ipynb", "README.md", "requirements.txt"):
        if (ROOT / name).is_file():
            shutil.copy2(ROOT / name, output / name)
            shutil.copy2(ROOT / name, source / name)
    _write_json(source / "run_parameters.json", {
        "command": "finalize", "data_dir": str(args.data_dir), "output_dir": str(output),
        "n_jobs": args.n_jobs, "folds": args.folds, "selected": decision["selected"],
        "final_config": final_result["config"], "versions": summary["versions"],
    })
    _write_json(output / "experiment_summary.json", {
        "selection": decision, "data": summary, "final": final_result,
        "report": report, "leaderboard": _read_json(output / "rank_record.json"),
    })
    (output / "SERVER_RESULTS_README.txt").write_text(
        "真实数据服务器训练结果\n"
        "submission.csv 是官方测试集概率提交文件；服务器没有向 Kaggle 自动提交。\n"
        "selection_decision.json 在首次 outer holdout 评估前冻结候选和选择规则；复跑不会按 outer 指标重选。\n"
        "最终 CSV 为各分层CV训练折模型对官方测试集概率的平均；OOF不是独立模型选择测试。\n"
        "threshold_analysis.csv 只是预先列出的阈值在outer上的描述，不是据此调优后的阈值。\n"
        "rank_record.json 的空值需本人实际提交后补录。中文Word为草稿，个人心得和排名截图由本人完成。\n"
        "source/含训练源码和运行参数；根目录Notebook为同套源码的交互运行入口，其默认候选不代表本次冻结选择。\n"
        "源码保留原项目src/、scripts/目录结构。先进入source目录，按requirements.txt安装依赖，再使用本人另行准备的官方数据。\n"
        "例如：python -m pip install -r requirements.txt；python scripts/run_server.py compare --model lightgbm --candidate lightgbm_raw --data-dir /实际数据目录。\n"
        "各冻结候选的模型参数见run_parameters.json与实验指标；先重现候选再运行python scripts/run_server.py finalize --data-dir /实际数据目录。\n"
        "原始比赛CSV不包含在本结果包中。\n", encoding="utf-8")
    archive_path = output / "fraud_server_results.zip"
    allowed = {".csv", ".json", ".png", ".docx", ".txt", ".py", ".ipynb", ".md", ".log"}
    with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
        for path in sorted(output.rglob("*")):
            relative = path.relative_to(output)
            if (path.is_file() and not path.is_symlink() and path.suffix.lower() in allowed
                    and not any(part.startswith(".") or part in {"data", "__pycache__"} for part in relative.parts)
                    and path.resolve() not in {args.data_dir / name for name in ("train.csv", "test.csv", "sample_submission.csv")}):
                archive.write(path, relative.as_posix())
    return archive_path


def finalize(args):
    import pandas as pd
    from fraud_pipeline import run_training
    from fraud_reporting import make_report
    output = args.output_dir
    # Reject concurrent finalizers rather than fitting twice on the outer data.
    with (output / ".finalize.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another finalize process is already running.") from error
        decision_path = output / "selection_decision.json"
        if decision_path.exists():
            decision = _read_json(decision_path)
            if decision["data_fingerprint"] != _fingerprints(args.data_dir):
                raise ValueError("Data changed after selection was frozen; use a new output directory.")
        else:
            experiments, skipped = _collect_experiments(output)
            best = max(experiments, key=lambda item: item["selection_metrics"]["roc_auc"])
            fingerprints = _fingerprints(args.data_dir)
            for item in experiments:
                if item.get("data_fingerprint") and item["data_fingerprint"] != fingerprints:
                    raise ValueError(f"Candidate {item['candidate']} belongs to different input files.")
            decision = {
                "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                "rule": "Highest selection ROC-AUC; ties resolved by sorted candidate name. No outer score used.",
                "selected": best, "experiments": experiments, "skipped": skipped,
                "data_fingerprint": fingerprints,
                "legacy_candidates_without_fingerprints": [item["candidate"] for item in experiments if not item.get("data_fingerprint")],
            }
            _write_json(decision_path, decision)
        best, experiments = decision["selected"], decision["experiments"]
        print(f"Frozen selection: {best['candidate']}", flush=True)
        rows = [{"candidate": item["candidate"], "model": item["model"], "features": item["features"],
                 **item["selection_metrics"], "total_seconds": item.get("total_seconds"),
                 "model_params": json.dumps(item["config"].get("model_params", {}), sort_keys=True)} for item in experiments]
        comparison = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
        comparison.to_csv(output / "model_comparison.csv", index=False)
        summary = _profile_and_plot(args, comparison)
        if summary["train_rows"] != best["train_rows"] or summary["test_rows"] != best["test_rows"]:
            raise ValueError("Candidate row counts differ from actual data.")
        metrics_path = output / "final_model" / "metrics.json"
        if metrics_path.exists():
            final_result = _read_json(metrics_path)
            actual = final_result.get("config", {})
            expected = best.get("config", {})
            if (final_result["model"] != best["model"] or final_result.get("seed", 42) != best.get("seed", 42)
                    or actual.get("feature_transform") != expected.get("feature_transform")
                    or actual.get("model_params", {}) != expected.get("model_params", {})
                    or actual.get("quick", False) != expected.get("quick", False)
                    or actual.get("holdout_size", .2) != expected.get("holdout_size", .2)
                    or actual.get("validation_size", .2) != expected.get("validation_size", .2)
                    or actual.get("folds") != args.folds
                    or final_result.get("data_fingerprint", decision["data_fingerprint"]) != decision["data_fingerprint"]
                    or not final_result.get("holdout_metrics") or not final_result.get("cv_metrics")):
                raise ValueError("Existing final result does not match frozen choice or is incomplete; refusing to re-evaluate outer holdout.")
            print("Reusing existing final_model/metrics.json; no model is retrained.", flush=True)
        else:
            if (output / "final_model" / "holdout_predictions.csv").exists():
                raise RuntimeError("A previous final run already wrote outer predictions but did not finish. Preserve them and resume its CV stage; refusing to evaluate outer holdout again.")
            final_result = run_training(_train_config(args, best, final=True))
            final_result.update(candidate=best["candidate"], features=best["features"],
                                data_fingerprint=decision["data_fingerprint"])
            _write_json(metrics_path, final_result)
        shutil.copy2(final_result["paths"]["submission"], output / "submission.csv")
        _final_plots_and_thresholds(output, final_result)
        leaderboard = _read_json(output / "rank_record.json") if (output / "rank_record.json").exists() else None
        report = make_report(output, experiments, final_result, summary, leaderboard)
        archive_path = _package(args, decision, final_result, summary, report)
        result = {"selected_candidate": best["candidate"], "submission": str(output / "submission.csv"),
                  "report": report, "archive": str(archive_path),
                  "holdout_metrics": final_result["holdout_metrics"], "cv_metrics": final_result["cv_metrics"]}
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("compare", "finalize"):
        sub = commands.add_parser(command)
        sub.add_argument("--data-dir", default=str(ROOT / "data"))
        sub.add_argument("--output-dir", default=str(ROOT / "outputs" / "server_run"))
        sub.add_argument("--n-jobs", type=int, default=8)
        sub.add_argument("--folds", type=int, default=3)
        sub.add_argument("--student-name", default="待填写")
        sub.add_argument("--student-number", default="待填写")
        if command == "compare":
            sub.add_argument("--model", choices=("logistic", "hist", "lightgbm", "catboost", "xgboost"), required=True)
            sub.add_argument("--candidate", required=True)
            sub.add_argument("--features", choices=("raw", "engineered"), default="raw")
            sub.add_argument("--model-params", default="{}")
            sub.add_argument("--seed", type=int, default=42)
            sub.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    _configure(args)
    return compare(args) if args.command == "compare" else finalize(args)


if __name__ == "__main__":
    main()
