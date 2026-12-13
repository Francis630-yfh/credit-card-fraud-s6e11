"""Seven-part Chinese report for real round-four results and their limits."""
from __future__ import annotations

import json
import math
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fraud_reporting import _image_paragraph, _paragraph, _plain, _table, _write_docx


SECTIONS = ("一、实验目的", "二、实验原理", "三、实验内容", "四、实验步骤",
            "五、实验结果", "六、实验分析", "七、个人心得")


def _display(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.8f}" if math.isfinite(value) else ""
    if isinstance(value, (list, dict)):
        return json.dumps(_plain(value), ensure_ascii=False, sort_keys=True)
    return str(value)


def _rows(value):
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        for key in ("ranking", "rows", "records"):
            if isinstance(value.get(key), list):
                return _rows(value[key])
        return [dict(item, name=item.get("name", name)) for name, item in value.items() if isinstance(item, dict)]
    return []


def _metrics(row):
    return row.get("selection_metrics") or row.get("cv_metrics") or row.get("metrics") or row


def _auc(row):
    value = _metrics(row).get("roc_auc")
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _name(row):
    return row.get("name", row.get("candidate", row.get("component", "")))


def _fit_summary(record):
    info = record.get("fit_info") or record.get("fit") or record
    if not isinstance(info, dict):
        return info
    return {key: info[key] for key in (
        "rows", "keys", "target_encoded_features", "design_features", "solver_iterations",
        "inner_crossfit_folds", "feature_count", "mode", "selected_epochs", "full_fit_rows",
        "training_features_crossfit", "inner_validation_preprocessing_fit_on_inner_training_only",
        "config", "full_fit", "early_stopping",
    ) if key in info and key not in ("early_stopping", "full_fit")} | {
        key: {k: v for k, v in info[key].items() if k != "history"}
        for key in ("early_stopping", "full_fit") if isinstance(info.get(key), dict)
    }


def make_round4_report(output_dir, result: dict) -> str:
    """Format supplied measurements; never substitute historical Public scores."""
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = _plain(result or {})
    recipe = result.get("recipe") or result.get("spec") or {}
    old, new = result.get("baseline_cv_metrics") or {}, result.get("new_cv_metrics") or {}
    comparison = _rows(result.get("development_comparison"))
    valid = sorted((row for row in comparison if _auc(row) is not None), key=lambda row: -_auc(row))
    singles = [row for row in valid if row.get("type") in ("single", "standalone", "anchor", "reference_component")]
    blends = [row for row in valid if row not in singles]
    sources = result.get("source_references") or []
    sources = [sources] if isinstance(sources, (str, dict)) else sources
    target = result.get("target", 0.956)
    new_public = result.get("new_public_score")
    baseline_record = {}
    baseline_path = output / "baseline_public_result.json"
    if baseline_path.is_file():
        candidate_record = json.loads(baseline_path.read_text())
        if candidate_record.get("public_score") == result.get("baseline_public_score"):
            baseline_record = candidate_record
    baseline_rank = result.get("baseline_public_rank")
    if baseline_rank is None:
        baseline_rank = baseline_record.get("public_rank")
    baseline_rank_date = result.get("baseline_public_rank_date", baseline_record.get("reported_date_local"))
    baseline_rank_source = result.get("baseline_public_rank_source", baseline_record.get("rank_source", baseline_record.get("source")))
    created = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    blocks, text, images = [], [], []

    def paragraph(value, heading=False, center=False):
        blocks.append(_paragraph(value, heading=heading, center=center))
        text.append(("\n" if heading else "") + str(value))

    def table(rows):
        safe = [[_display(value) for value in row] for row in rows]
        blocks.append(_table(safe))
        text.extend(" | ".join(row) for row in safe)

    title = "信用卡欺诈识别：尺度编码、多算法与融合优化实验报告（第四轮草稿）"
    paragraph(title, heading=True, center=True)
    paragraph(f"姓名：{_display(result.get('student_name'))}  学号：{_display(result.get('student_number'))}  "
              f"班级：{_display(result.get('student_class'))}  日期：________")
    paragraph("生成时间（北京时间）：" + created)
    paragraph("本稿保留实际成功、失败及预算受限实验。身份、个人心得、平台排名与截图由本人核查补齐，未知项留空。")

    paragraph(SECTIONS[0], heading=True)
    paragraph(f"在用户报告上一轮 Public ROC-AUC 为 {_display(result.get('baseline_public_score'))} 的基础上，"
              f"继续执行可复现的特征和算法比较，争取接近目标 {_display(target)}。目标是期望值，不是已取得的成绩。")
    paragraph("本轮重点检查数字表示是否丢失数量级信息、目标编码的噪声和平滑是否适合、不同提升树是否存在互补，以及小型神经网络和受限 RealMLP 是否能提供新的排序信号。")

    paragraph(SECTIONS[1], heading=True)
    paragraph("比赛评估 ROC-AUC，即随机一个欺诈样本排在随机一个正常样本之前的概率。本实验同时报告 Average Precision 与 Log Loss。欺诈比例较低，仅看准确率不足以评估排序质量。")
    paragraph("精确值、数位、尾数和尺度前缀作为类别 key，再用平滑目标编码表达。尺度前缀将整数位数与首位或前两位合为一个 key，例如 1371.37 对应尺度前缀 41 和 413。其有效性来自实测消融；不能仅凭合成数据假设就断言它有增益。")
    paragraph("目标编码在每个模型的训练分区内部交叉拟合，训练行不接触自身编码折的标签。词表、分位边界与频率也仅在相应训练分区拟合。新增层次编码逐级收缩到较粗数值层级，跨字段小数编码则收缩到共享先验；内部折数和先验强度以真实参数为准。ID 与标签不作为模型输入。")
    paragraph("GLM 在 logit 目标编码、连续样条及类别表征上学习加性起点。浅层 LightGBM、CatBoost 或 XGBoost 再学习残差，概率为 sigmoid(GLM logit + 树残差)。CatBoost 推理时只补一次 GLM offset；XGBoost 通过 base_margin 接收 offset，不能再次相加。零轮最优的候选实际保存为 GLM。")
    paragraph("神经候选包括已有数字表征上的残差 MLP、低秩交互、排序辅助目标及受限 RealMLP。未胜出的配置只说明本轮该设置没有提供足够开发证据，不能据此否定整个算法族。RealMLP 的具体宽度、调度、轮数和资源限制须依据随附记录解释。")
    paragraph("外部研究只作为方法来源。GPT-2 tokenizer 仅用于确定数字如何拆成 token，未引入语言模型权重、其他选手预测或测试标签。公开作者的成绩不记作本实验成绩；来源副本、许可证和指纹随材料保留。")
    if sources:
        table([["来源", "URL / 许可及版本记录"]] + [[
            item.get("author", item.get("name", "公开方法来源")),
            item.get("url", item.get("repository", item)),
        ] if isinstance(item, dict) else ["公开方法来源", item] for item in sources])

    paragraph(SECTIONS[2], heading=True)
    table([["项目", "实际记录"], ["训练行数", result.get("train_rows", new.get("rows"))],
           ["官方无标签测试行数", result.get("test_rows")], ["原始输入字段数", result.get("feature_count", 24)],
           ["开发 fit / selection", "447974 / 111994"], ["外层 CV 折数 / 种子", [recipe.get("folds"), recipe.get("seed")]],
           ["组件组合空间", recipe.get("aggregation_space")], ["CV 与 full-fit 测试聚合", recipe.get("test_aggregation")]])
    components = recipe.get("components") or []
    if components:
        table([["冻结组件", "方法 / 基模型", "权重", "树轮数", "基模型参数", "提升参数"]] + [[
            item.get("name"), [item.get("kind"), item.get("base_class")], item.get("weight"), item.get("iterations"),
            item.get("base_params", item.get("params")), item.get("boost_params"),
        ] for item in components])
    paragraph("reference 组件复用上一轮已保存的五折 OOF、测试提交及其原配方；新组件在同一分层外折划分上重训。每个模型的内部目标编码折数可不同，外层诊断折数以冻结配方为准。")

    paragraph(SECTIONS[3], heading=True)
    for step in (
        "1. 保留用户上传的数据、历史提交和公开成绩记录。旧 outer 早先已查看，本轮不再称其为独立测试，也不使用其分数选择新权重。",
        "2. 在相同 fit / selection 开发划分上比较预先定义的编码和算法预算，核对 ID、标签、顺序和指纹。失败候选、零轮最优及早停记录保留。",
        "3. 以旧版两个残差树各 50% 的 logit 融合作固定开发 anchor，对每个候选检查固定比例 0.1 / 0.25 / 0.5 的概率及 logit 融合。重复开发搜索存在选择偏差，微小差值不称为显著提升。",
        "4. 在读取新 CV 结果前冻结组件、参数、轮数、折数、测试聚合以及输入源码指纹。各外折仅用 fit 行训练，包括全部标签相关预处理。",
        "5. 拼接新模型对各自验证折的预测，每个训练 ID 恰有一项 OOF；全量 refit 只预测无标签测试集，不进入 OOF。旧 reference 与新组件按冻结权重组合。",
        "6. 读取聚合后的 CSV 回核 299984 个样例 ID 的顺序、完整行数、概率范围、空值和 SHA-256。新平台成绩必须来自本人上传该文件后的页面记录。",
    ):
        paragraph(step)
    fits = result.get("fits") or []
    if fits:
        table([["实际拟合", "参数及训练记录摘要"]] + [[
            f"{_name(item)} / {item.get('fold', '')}", _fit_summary(item),
        ] for item in fits if isinstance(item, dict)])

    paragraph(SECTIONS[4], heading=True)
    paragraph("5.1 开发集全部单模型与固定 anchor", heading=True)
    table([["方案", "类型", "ROC-AUC", "AP", "Log Loss"]] + [[
        _name(row), row.get("type"), _auc(row), _metrics(row).get("average_precision"), _metrics(row).get("log_loss"),
    ] for row in singles])
    if blends:
        paragraph("开发分数最高的至多八个固定融合；完整搜索网格和所有失败设置保留在 development_comparison.json / CSV。")
        table([["固定融合", "ROC-AUC", "相对 anchor ΔAUC"]] + [[
            _name(row), _auc(row), row.get("delta_auc_vs_anchor"),
        ] for row in blends[:8]])
    development_path = output / "development_comparison.json"
    if development_path.is_file():
        diagnostic = json.loads(development_path.read_text())
        paragraph("开发搜索次数与选择偏差记录：" + _display(diagnostic.get("search_accounting")))
    if recipe.get("selection"):
        paragraph("最终冻结组件组合的开发实测记录：" + _display(recipe["selection"]))
    if recipe.get("additional_subset_blends_evaluated"):
        paragraph("冻结阶段另比较的有限多候选组合数：" + _display(recipe["additional_subset_blends_evaluated"])
                  + "。这部分搜索应加到前述固定单候选网格的次数中，同样存在重复开发选择偏差。")
    subset_path = output / "ensemble_selection.json"
    if subset_path.is_file():
        subset_record = json.loads(subset_path.read_text())
        paragraph("额外子集筛选固定保留 50% anchor，另 50% 在非空候选子集中等分；单候选子集与前述部分网格重复，不算新增独立证据。完整筛选记录见 ensemble_selection.json。")
        table([["非空候选子集", "Anchor权重", "每候选权重", "开发 ROC-AUC"]] + [[
            row.get("names"), row.get("anchor_weight"), row.get("each_candidate_weight"), row.get("roc_auc"),
        ] for row in _rows(subset_record.get("cases"))])
    paragraph("以上是反复用于选型的开发诊断，不能换算成新 Public 分数或独立验证的显著性。")
    paragraph("5.2 冻结配方的选型后 OOF 诊断", heading=True)
    table([["指标", "上一轮五折 OOF", "本轮 CV-only OOF"]] + [[label, old.get(key), new.get(key)] for key, label in (
        ("roc_auc", "ROC-AUC"), ("average_precision", "Average Precision"), ("log_loss", "Log Loss"),
        ("rows", "行数"), ("positive_rate", "欺诈比例"))])
    if result.get("cv_gain") is not None:
        paragraph("两版同一批训练行的 OOF AUC 差值：" + _display(result["cv_gain"]) + "。这是选型后诊断差值，不自动构成统计显著性或线上收益。")
    fold_records = _rows(new.get("fold_metrics"))
    if fold_records:
        table([["折", "ROC-AUC", "AP", "Log Loss", "行数"]] + [[
            row.get("fold", i), _auc(row), _metrics(row).get("average_precision"),
            _metrics(row).get("log_loss"), _metrics(row).get("rows"),
        ] for i, row in enumerate(fold_records)])
    component_metrics = result.get("component_cv_metrics") or {}
    if component_metrics:
        table([["组件 CV 诊断", "实际指标"]] + [[name, value] for name, value in component_metrics.items()] if isinstance(component_metrics, dict)
              else [["组件 CV 诊断", "实际指标"]] + [[_name(item), _metrics(item)] for item in _rows(component_metrics)])
    if isinstance(_auc(new), (int, float)) and isinstance(target, (int, float)):
        paragraph((f"本地 OOF {_auc(new):.8f} 尚未达到目标 {target:.6f}。" if _auc(new) < target else
                   f"本地 OOF {_auc(new):.8f} 达到目标数值 {target:.6f}，这仍不是平台成绩。"))
    paragraph("OOF 对应 CV 分支；含全量 refit 的最终提交组合并未由训练 OOF 完整测量。新 CV 仍属于此前开发选型之后的诊断，不能称为新独立测试。")
    paragraph("5.3 文件与平台实测分开记录", heading=True)
    table([["证据", "实际记录"], ["上一轮旧 CSV Public（用户报告）", result.get("baseline_public_score")],
           ["上一轮旧 CSV Public 排名快照", baseline_rank], ["旧排名快照日期", baseline_rank_date],
           ["旧排名快照来源", baseline_rank_source],
           ["本轮 CSV", result.get("submission_path")], ["本轮 CSV SHA-256", result.get("submission_sha256")],
           ["本轮 Public", new_public], ["本轮 Public 排名", result.get("new_public_rank")],
           ["本轮 Private", result.get("new_private_score")], ["推荐替换旧提交", result.get("chosen_for_submission")]])
    if new_public is None:
        paragraph("新 CSV 的 Public、Private 和排名尚未知，不能将旧版 0.95131 写作新版成绩，也不能声称线上已达到 0.956。")
    if baseline_rank is not None:
        paragraph(f"旧版排名 {_display(baseline_rank)} 是 {_display(baseline_rank_date)} 的用户反馈快照，"
                  "排行榜可能继续变化；该名次不属于本轮新 CSV，也未通过账号独立查询。")
    if result.get("chosen_for_submission") is False:
        paragraph("该文件保留为本轮实验候选；当前选择记录未推荐用其替换旧版提交，具体原因以实测诊断和冻结决策说明为准。")
    for path in sorted((output / "figures").glob("*.png")):
        data = path.read_bytes()
        if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
            continue
        width, height = struct.unpack(">II", data[16:24])
        if width and height:
            images.append((path, data, width, height))
            index = len(images)
            blocks.append(_image_paragraph(index, f"rIdImage{index}", width, height, path.name))
            paragraph(f"图 {index}：{path.name}。仅为本地开发或 OOF 诊断。")

    paragraph(SECTIONS[5], heading=True)
    experiment_records = []
    for path in sorted((output / "experiments").glob("*/metrics.json")):
        experiment_records.append(json.loads(path.read_text()))
    if experiment_records:
        paragraph("全部实际运行配置摘要（含失败消融和未采用候选）：")
        table([["候选", "方法 / 实际预算", "参数与受限设置", "开发 AUC"]] + [[
            _name(item), [item.get("kind", item.get("model_kind")), item.get("used_iterations", (item.get("fit_info") or {}).get("full_fit", {}).get("selected_epochs"))],
            item.get("resolved_params", item.get("params", item.get("base_params"))), _auc(item),
        ] for item in experiment_records])
        for item in experiment_records:
            if "realmlp" in str(item.get("kind", "")).lower():
                params, info = item.get("params") or {}, item.get("fit_info") or {}
                paragraph(f"RealMLP 受限配置 {_name(item)}：实际 hidden_sizes={_display(params.get('hidden_sizes'))}；"
                          f"num_emb_type={_display(params.get('num_emb_type'))}；最大调度预算 n_epochs={_display(params.get('n_epochs'))}；"
                          f"内部选定轮数={_display(info.get('selected_epochs'))}；显式记录的实际 refit 轮数={_display(info.get('actual_refit_epochs'))}。"
                          "未显式记录的实际轮数不从最大预算推断；完整训练日志摘要和默认参数变更见该候选 metrics.json。")
    attempt = output / "experiments/nn_cache/realmlp_first_attempt.json"
    if attempt.is_file():
        paragraph("RealMLP 初次尝试或资源约束记录（与最终实际训练设置分开保留）：" + _display(json.loads(attempt.read_text())))
    paragraph("不同算法需要合适的输入表征和正则。CatBoost 与 LightGBM 的少量互补可作为进一步检验的线索；神经候选若仅在受限参数和训练预算下失败，结论应限定到本次配置。不能以模型名称更新、更复杂或训练更久作为性能改进证据。")
    paragraph("本轮使用固定 anchor 和有限预设融合网格，减少任意调权；但开发标签已多次用于模型、预算及融合比较，选择偏差仍存在。即使局部增益为正，也需报告增益大小和失败方向，避免将极小开发提升称为显著突破。")
    paragraph("公开 Notebook 标题中的高分不等于已验证的独立交叉验证成绩。无法读取的源码不推断其方法，也未把其他选手的预测、模型权重或未知平台分数纳入本地训练和结果。")
    for key, label in (("selected_justification", "冻结决策说明"), ("validation_note", "验证范围")):
        if result.get(key):
            paragraph(label + "：" + _display(result[key]))
    paragraph("最终限制包括重复开发选择、早先已查看的旧 outer、各外折训练数据重叠、CV 与全量 refit 推理分支的差异，以及真实新 Public 尚未知。所有成绩必须对应具体文件和哈希，结果不达目标时保留真实分数。")

    paragraph(SECTIONS[6], heading=True)
    paragraph("【待本人根据实际参与、理解和独立核查填写，不代写个人经历】")
    paragraph("本人完成的数据核验、参数调整、训练和提交操作：________________________")
    paragraph("本人对尺度 key、交叉拟合编码、GLM offset 和防止泄漏的理解：____________")
    paragraph("失败实验、算法预算限制及开发结果与平台成绩差异带来的认识：____________")
    paragraph("AI 辅助范围、本人修改与核查内容、可以独立解释的代码：__________________")
    path = output / "fraud_round4_report_draft.docx"
    _write_docx(path, blocks, images, title, created)
    (output / "fraud_round4_report_draft.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    return str(path)
