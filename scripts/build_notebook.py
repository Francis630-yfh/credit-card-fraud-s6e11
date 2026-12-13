"""Build the self-contained Kaggle notebook from the reviewed Python sources."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": dedent(text).strip().splitlines(True)}


def code(text):
    source = dedent(text).strip() + "\n"
    ast.parse(source)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source.splitlines(True)}


def embedded(name):
    source = (ROOT / "src" / name).read_text(encoding="utf-8")
    tree = ast.parse(source)
    # A notebook is not a command-line invocation, even when executed by a checker.
    for node in reversed(tree.body):
        if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test) and "__main__" in ast.unparse(node.test):
            lines = source.splitlines(True)
            del lines[node.lineno - 1:node.end_lineno]
            source = "".join(lines)
    return code(source + "\nEMBEDDED_SOURCES[" + repr(name) + "] = " + repr(source) + "\n")


def main():
    cells = [
        markdown("""
        # 信用卡交易欺诈识别：先验证，再查看实际竞赛排名

        比赛：[Predicting Credit Card Fraud — Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11)。
        预测 `is_fraud` 的概率，官方指标为 **ROC-AUC，越大越好**。ROC-AUC 不是分类准确率。

        本 Notebook 只读取加入比赛后获得的官方 `train.csv`、`test.csv` 和 `sample_submission.csv`，不需要联网安装依赖，也不使用外部预测或外部标签。
        此 Notebook 的代码单元不预填运行结果；服务器已执行的实验材料另存于 `outputs/server_run/`。
        下方本地指标和图表由实际运行生成，**Kaggle 成绩与排名须提交后记录**。

        ## 如何运行
        1. 在比赛页面登录，选择 **Join Competition**，阅读并接受规则。
        2. 在 Kaggle 的 Code 页面新建 Notebook，通过 **File → Import Notebook** 上传此 `.ipynb`。
        3. 在右侧 **Add Input / Add Data** 添加 **Playground Series S6E11 / Predicting Credit Card Fraud** 比赛数据。
        4. 保持默认 `MODE="trial"`，使用 CPU，点击 **Save Version → Save & Run All**。
        5. 成功后从 Output 中找到 `submission.csv`，点击 **Submit to Competition**；若界面没有该按钮，就下载文件，再去比赛的提交页面上传。
        6. 记下网页上的 **Public Score、排名、总队伍数**。先根据这三项判断效果，再决定是否跑 `MODE="full"`。

        官方赛程显示截止为 2026-11-30 23:59 UTC，即北京时间 **2026-12-01 07:59**；以比赛网页最新通知为准。
        Notebook 不会自动提交，也不会自动读取你的账号。CPU 用时取决于数据规模和 Kaggle 分配资源，首次运行不承诺时长。
        """),
        code("""
        import os
        from pathlib import Path
        MODE = "trial"  # trial: 精简候选 + 3折提交；full: 更多候选 + 5折提交
        SEED = 42
        N_JOBS = min(4, os.cpu_count() or 2)
        QUICK = False   # True 仅供检查流程，不适合据此判断最终排名
        DATA_DIR = None # 一般无需修改；本地运行时可填写比赛CSV目录
        OUTPUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd() / "outputs"
        STUDENT_NAME = "待填写"
        STUDENT_NUMBER = "待填写"
        EMBEDDED_SOURCES = {}
        assert MODE in {"trial", "full"}
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(OUTPUT_DIR / ".mplconfig")
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[variable] = str(N_JOBS)
        print({"mode": MODE, "seed": SEED, "threads": N_JOBS, "output": str(OUTPUT_DIR)})
        """),
        markdown("""
        ## 数据与评估设计

        固定留出 20% 数据作为最终检查集；候选模型只在剩余开发数据中比较。
        选择结束后，最终检查集只评估选定方案。任何填充、编码、标准化均在相应训练分区拟合。
        Early stopping 使用训练分区内部的子集；确定迭代次数后，在该分区重新训练。
        最后用全量训练数据的分层交叉验证模型平均预测测试集，生成提交文件。

        开发集分数用来选模型，会存在选择偏差；最终留出分数是选定方案的单次检查。
        全量 OOF 分数也不能当作独立于模型选择的测试结果。实际竞赛成绩、排名只能在提交后由 Kaggle 给出。
        """),
        embedded("fraud_features.py"),
        embedded("fraud_pipeline.py"),
        code("""
        import hashlib
        import importlib.util
        import json
        import platform
        import time
        import traceback
        import numpy as np
        import pandas as pd
        import sklearn
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import (roc_curve, precision_recall_curve,
                                     confusion_matrix, precision_score, recall_score,
                                     f1_score, roc_auc_score, average_precision_score)

        def find_competition_data(explicit=None):
            if explicit is not None:
                candidates = [Path(explicit)]
            else:
                candidates = [Path("/kaggle/input/playground-series-s6e11"),
                              Path("/kaggle/input/competitions/playground-series-s6e11"),
                              Path.cwd() / "data"]
                if Path("/kaggle/input").is_dir():
                    candidates += [p.parent for p in Path("/kaggle/input").rglob("train.csv")]
            matches = []
            for candidate in dict.fromkeys(candidates):
                if not all((candidate / filename).is_file() for filename in
                           ("train.csv", "test.csv", "sample_submission.csv")):
                    continue
                columns = pd.read_csv(candidate / "train.csv", nrows=1).columns
                if {"id", "is_fraud"}.issubset(columns):
                    matches.append(candidate.resolve())
            matches = list(dict.fromkeys(matches))
            if len(matches) != 1:
                raise FileNotFoundError(
                    "需要且只能找到一份含 id、is_fraud 的比赛数据。请在 Add Input 添加 "
                    "Predicting Credit Card Fraud / playground-series-s6e11；"
                    "若有多个同名数据源，请在 DATA_DIR 指定正确目录。发现：" + str(matches))
            return matches[0]

        def file_sha256(path):
            digest = hashlib.sha256()
            with open(path, "rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            return digest.hexdigest()

        DATA_DIR = find_competition_data(DATA_DIR)
        train = pd.read_csv(DATA_DIR / "train.csv")
        test = pd.read_csv(DATA_DIR / "test.csv")
        sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
        assert train["id"].notna().all() and train["id"].is_unique, "训练ID不能缺失或重复"
        assert test["id"].notna().all() and test["id"].is_unique, "测试ID不能缺失或重复"
        assert train["is_fraud"].notna().all() and set(train["is_fraud"].unique()) == {0, 1}, "目标必须是0/1"
        assert "is_fraud" not in test.columns, "请选择官方无标签测试集"
        assert set(train.columns) - {"is_fraud"} == set(test.columns), "训练/测试字段不匹配"
        assert list(sample.columns) == ["id", "is_fraud"], "样例提交字段不符合本赛格式"
        assert sample["id"].is_unique and set(sample["id"]) == set(test["id"]), "样例提交ID不匹配"
        base_features = train.drop(columns=["id", "is_fraud"])
        # 只用少量训练行检查逐行派生字段；不从测试集学习任何参数。
        feature_probe = add_features(base_features.head(100))
        added_features = [column for column in feature_probe if column not in base_features]
        data_summary = {
            "train_rows": len(train), "test_rows": len(test),
            "positive_rate": float(train["is_fraud"].mean()),
            "features": list(base_features.columns), "derived_features": added_features,
            "data_fingerprint": {name: file_sha256(DATA_DIR / name) for name in
                                 ("train.csv", "test.csv", "sample_submission.csv")},
            "student_name": STUDENT_NAME, "student_number": STUDENT_NUMBER,
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "sklearn": sklearn.__version__},
        }
        profile = pd.DataFrame({"dtype": base_features.dtypes.astype(str),
                                "missing_rate": base_features.isna().mean(),
                                "unique_values": base_features.nunique(dropna=True)})
        profile.to_csv(OUTPUT_DIR / "data_profile.csv", index_label="feature")
        (OUTPUT_DIR / "data_summary.json").write_text(json.dumps(data_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("数据目录：", DATA_DIR)
        print("训练行数：", len(train), "测试行数：", len(test))
        print("欺诈比例：", f"{data_summary['positive_rate']:.4%}")
        print("实际字段：", list(base_features.columns))
        print("新增逐行特征：", added_features or "没有匹配到白名单字段，保留原始数据")
        display(profile.head(30))
        """),
        code("""
        FIGURE_DIR = OUTPUT_DIR / "figures"
        FIGURE_DIR.mkdir(exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        train["is_fraud"].value_counts().reindex([0, 1], fill_value=0).plot.bar(ax=axes[0], color=["#4c78a8", "#e45756"])
        axes[0].set(title="Target distribution", xlabel="is_fraud", ylabel="Rows")
        profile["missing_rate"].sort_values(ascending=False).head(15).plot.barh(ax=axes[1], color="#72b7b2")
        axes[1].set(title="Missing-value rates (top 15)", xlabel="Rate")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "01_data_overview.png", dpi=150)
        display(fig)
        plt.close(fig)
        # 避免候选训练重复加载CSV时保留多份完整数据。
        del train, test, sample, base_features, feature_probe
        """),
        markdown("""
        ## 候选比较与自己的改进实验

        基线为逻辑回归；主力为 LightGBM / CatBoost。若金融字段匹配，加入逐行金融特征，
        对照加入前后的开发集表现；没有匹配字段时不会编造特征。
        额外记录 Average Precision，便于观察少数欺诈样本的识别效果。
        本次先用官方数据完成可复现的方案，不使用其他选手预测文件。
        """),
        code("""
        shallow_params = {"num_leaves": 7, "max_depth": 3, "learning_rate": 0.03,
                          "n_estimators": 1800, "min_child_samples": 120,
                          "reg_lambda": 10.0, "colsample_bytree": 1.0, "subsample": 1.0}
        candidates = [("logistic_raw", "logistic", False, {})]
        if added_features:
            candidates.append(("logistic_features", "logistic", True, {}))
        if importlib.util.find_spec("lightgbm") is not None:
            candidates.extend([("lightgbm_raw", "lightgbm", False, {}),
                               ("lightgbm_shallow_raw", "lightgbm", False, shallow_params)])
            if added_features:
                candidates.extend([("lightgbm_features", "lightgbm", True, {}),
                                   ("lightgbm_shallow_features", "lightgbm", True, shallow_params)])
        if importlib.util.find_spec("catboost") is not None:
            candidates.append(("catboost_raw", "catboost", False, {}))
            if added_features and MODE == "full":
                candidates.append(("catboost_features", "catboost", True, {}))
        if MODE == "full" and importlib.util.find_spec("xgboost") is not None:
            candidates.append(("xgboost_features" if added_features else "xgboost_raw", "xgboost", bool(added_features), {}))
        if not any(item[1] in {"lightgbm", "catboost", "xgboost"} for item in candidates):
            candidates.append(("hist_raw", "hist", False, {}))
            if added_features:
                candidates.append(("hist_features", "hist", True, {}))

        experiments, failures = [], []
        for candidate, model_name, engineered, model_params in candidates:
            print("\\n开始候选：", candidate, flush=True)
            try:
                result = run_training(TrainConfig(
                    data_dir=DATA_DIR, output_dir=OUTPUT_DIR / "experiments" / candidate,
                    model=model_name, folds=0, quick=QUICK, seed=SEED, n_jobs=N_JOBS,
                    model_params=model_params,
                    evaluate_holdout=False,
                    feature_transform=add_features if engineered else None))
                result.update(candidate=candidate, features="engineered" if engineered else "raw")
                experiments.append(result)
                print(candidate, result["selection_metrics"], flush=True)
            except Exception as error:
                failures.append({"candidate": candidate, "error": repr(error),
                                 "traceback": traceback.format_exc()})
                print("该候选失败，完整错误已记录，继续其他候选：", repr(error), flush=True)
        if not experiments:
            raise RuntimeError("没有候选成功，请查看上方错误；不要提交空预测。")
        (OUTPUT_DIR / "candidate_failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
        comparison = pd.DataFrame([
            {"candidate": row["candidate"], "model": row["model"], "features": row["features"],
             **row["selection_metrics"], "seconds": row["total_seconds"]}
            for row in experiments]).sort_values("roc_auc", ascending=False)
        comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
        display(comparison)
        best = max(experiments, key=lambda row: row["selection_metrics"]["roc_auc"])
        print("已锁定方案：", best["candidate"], "；下一步才使用最终留出数据评分。")
        """),
        code("""
        final_result = run_training(TrainConfig(
            data_dir=DATA_DIR, output_dir=OUTPUT_DIR / "final_model",
            model=best["model"], folds=3 if MODE == "trial" else 5,
            quick=QUICK, seed=SEED, n_jobs=N_JOBS, evaluate_holdout=True,
            model_params=best["config"].get("model_params", {}),
            feature_transform=add_features if best["features"] == "engineered" else None))
        final_result.update(candidate=best["candidate"], features=best["features"])
        print("选定模型的最终留出检查：", final_result["holdout_metrics"])
        print("全量分层OOF（方案已在部分数据上选择过）：", final_result["cv_metrics"])
        import shutil
        shutil.copy2(final_result["paths"]["submission"], OUTPUT_DIR / "submission.csv")
        print("生成提交文件：", OUTPUT_DIR / "submission.csv")
        """),
        code("""
        holdout = pd.read_csv(final_result["paths"]["holdout_predictions"])
        truth = holdout["y_true"].to_numpy()
        probability = holdout["y_pred"].to_numpy()
        fpr, tpr, _ = roc_curve(truth, probability)
        precision, recall, _ = precision_recall_curve(truth, probability)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].plot(fpr, tpr, label=f"AUC = {roc_auc_score(truth, probability):.5f}")
        axes[0].plot([0, 1], [0, 1], "--", color="gray")
        axes[0].set(title="Final holdout: ROC", xlabel="False positive rate", ylabel="True positive rate")
        axes[0].legend()
        axes[1].plot(recall, precision, label=f"AP = {average_precision_score(truth, probability):.5f}")
        axes[1].axhline(float(np.mean(truth)), linestyle="--", color="gray", label="Fraud prevalence")
        axes[1].set(title="Final holdout: precision-recall", xlabel="Recall", ylabel="Precision")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "02_holdout_roc_pr.png", dpi=150)
        display(fig)
        plt.close(fig)

        fig, axis = plt.subplots(figsize=(9, 4))
        ordered = comparison.sort_values("roc_auc")
        axis.barh(ordered["candidate"], ordered["roc_auc"], color="#4c78a8")
        axis.set(xlabel="Development selection ROC-AUC", title="Candidate comparison")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "03_model_comparison.png", dpi=150)
        display(fig)
        plt.close(fig)

        # 以下阈值仅作最终检查集上的经营权衡展示，不用它们重新选择模型或报告已优化阈值。
        # 若后续要实际选阈值，必须另用开发数据选定，再做新的独立评估。
        threshold_rows = []
        for threshold in (0.01, 0.02, 0.05, 0.10, 0.20, 0.50):
            predicted_label = probability >= threshold
            tn, fp, fn, tp = confusion_matrix(truth, predicted_label, labels=[0, 1]).ravel()
            threshold_rows.append({"threshold": threshold, "precision": precision_score(truth, predicted_label, zero_division=0),
                "recall": recall_score(truth, predicted_label, zero_division=0),
                "f1": f1_score(truth, predicted_label, zero_division=0),
                "false_positives": int(fp), "false_negatives": int(fn),
                "true_positives": int(tp), "true_negatives": int(tn)})
        threshold_table = pd.DataFrame(threshold_rows)
        threshold_table.to_csv(OUTPUT_DIR / "threshold_analysis.csv", index=False)
        display(threshold_table)
        print("ROC-AUC评估的是概率排序；上表说明拦截阈值会改变误报和漏报，不影响本次提交格式。")
        """),
        markdown("""
        ## 记录真实排行榜结果

        第一次运行保持下面三个值为 `None`。提交后可在此填写网页结果，并只重新运行本节及报告打包节，无需再次训练。
        Public Score 与 Private Score 必须分开；当前公开排名会变化，最终排名以比赛结束后的私榜为准。
        若先把“前 20%”作为课程项目的试跑目标，属于我们自定的工作目标，不代表老师的评分标准或比赛奖项。
        """),
        code("""
        PUBLIC_SCORE = None   # 例：填写你自己提交后看到的ROC-AUC，不能填写其他人的成绩
        PUBLIC_RANK = None
        TOTAL_TEAMS = None
        leaderboard = {"status": "not_submitted", "public_score": PUBLIC_SCORE,
                       "public_rank": PUBLIC_RANK, "total_teams": TOTAL_TEAMS,
                       "recorded_at_utc": pd.Timestamp.now(tz="UTC").isoformat()}
        if PUBLIC_SCORE is not None:
            assert 0 <= PUBLIC_SCORE <= 1
            leaderboard["status"] = "user_recorded_public_result"
        if PUBLIC_RANK is not None and TOTAL_TEAMS is not None:
            assert 1 <= PUBLIC_RANK <= TOTAL_TEAMS
            leaderboard["top_percent"] = 100 * PUBLIC_RANK / TOTAL_TEAMS
            print(f"网页记录：第 {PUBLIC_RANK}/{TOTAL_TEAMS}，约前 {leaderboard['top_percent']:.1f}%")
        else:
            print("尚未记录真实排名；本地分数不能换算成真实排名。")
        (OUTPUT_DIR / "rank_record.json").write_text(json.dumps(leaderboard, ensure_ascii=False, indent=2), encoding="utf-8")
        """),
        embedded("fraud_reporting.py"),
        code("""
        import zipfile
        report_paths = make_report(OUTPUT_DIR, experiments, final_result, data_summary, leaderboard)
        source_dir = OUTPUT_DIR / "source"
        source_dir.mkdir(exist_ok=True)
        for source_name, source_text in EMBEDDED_SOURCES.items():
            (source_dir / source_name).write_text(source_text, encoding="utf-8")
        (source_dir / "run_parameters.json").write_text(json.dumps({
            "mode": MODE, "seed": SEED, "quick": QUICK, "n_jobs": N_JOBS,
            "selected_candidate": best["candidate"], "selected_model": best["model"],
            "selected_features": best["features"], "final_config": final_result["config"]},
            ensure_ascii=False, indent=2), encoding="utf-8")
        (OUTPUT_DIR / "experiment_summary.json").write_text(json.dumps(
            {"selected": best["candidate"], "mode": MODE, "data": data_summary,
             "experiments": experiments, "final": final_result, "leaderboard": leaderboard},
            ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        known_identity = STUDENT_NAME != "待填写" and STUDENT_NUMBER != "待填写"
        archive_name = STUDENT_NAME + "_" + STUDENT_NUMBER if known_identity else "fraud_experiment_results"
        archive_name = "".join(c for c in archive_name if c.isalnum() or c in "_-（）()")
        archive_path = OUTPUT_DIR / (archive_name + ".zip")
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(OUTPUT_DIR.rglob("*")):
                if (path.is_file() and path != archive_path
                        and not any(part.startswith(".") for part in path.relative_to(OUTPUT_DIR).parts)
                        and path.suffix.lower() in {".csv", ".json", ".png", ".docx", ".html", ".py", ".txt"}):
                    archive.write(path, path.relative_to(OUTPUT_DIR))
        print("报告：", report_paths)
        print("完整结果包：", archive_path)
        print("下一步：提交 submission.csv，记录真实 Public Score、排名和总队伍数。")
        from IPython.display import FileLink
        display(FileLink(str(OUTPUT_DIR / "submission.csv")))
        display(FileLink(str(archive_path)))
        """),
        markdown("""
        ## 报告与提交检查

        结果包包含提交文件、开发集模型对比、最终留出/OOF预测、ROC/PR图、阈值分析、数据指纹及中文 Word 报告草稿。
        报告按课程列出的七部分组织，正文宋体小四、标题宋体四号加粗、英文 Times New Roman。
        **请根据实际学习过程填写个人心得，保存真实排名网页截图，并在报告中补充公开/最终成绩及时间。**
        正式课程提交时，还应把本 Notebook 及源码放入最终材料，并按 `姓名_学号` 命名压缩包。
        附件对竞赛方案是否另需双螺旋神经网络实验没有明确说明；此文件只覆盖竞赛项目，不冒充完成了该实验。

        来源：[比赛目标、指标与赛程](https://www.kaggle.com/competitions/playground-series-s6e11/overview/abstract)、
        [比赛数据](https://www.kaggle.com/competitions/playground-series-s6e11/data)、
        [比赛规则](https://www.kaggle.com/competitions/playground-series-s6e11/rules)、
        [排行榜](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard)。
        公开/私榜比例、每日提交上限和外部数据许可请直接查看本赛网页，不套用其他赛季设置。
        """),
    ]
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
                "kaggle": {"accelerator": "none", "isInternetEnabled": False, "language": "python", "sourceType": "notebook"}},
                "nbformat": 4, "nbformat_minor": 5}
    for i, cell in enumerate(cells):
        cell["id"] = f"fraud-{i:02d}"
    destination = ROOT / "credit_card_fraud_s6e11.ipynb"
    destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
