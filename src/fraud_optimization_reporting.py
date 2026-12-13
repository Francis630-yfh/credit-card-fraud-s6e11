"""Chinese supplementary report for measured, selection-only optimization work.

No training or online lookup occurs here. Old public results, diagnostic OOF
results and the new submission are deliberately kept as separate evidence.
"""
from __future__ import annotations

import csv
import json
import math
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fraud_reporting import (_image_paragraph, _metric_values, _paragraph,
                             _plain, _table, _text, _write_docx)


def _auc(row):
    value = row.get("roc_auc", (row.get("selection_metrics") or {}).get("roc_auc"))
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _name(row):
    return str(row.get("candidate", row.get("name", "未记录")))


def _compact(value):
    if isinstance(value, list) and len(value) > 12:
        return f"共 {len(value)} 项，详见随附 JSON 原始诊断记录。"
    if isinstance(value, dict):
        return {key: _compact(item) for key, item in value.items()}
    return value


def make_optimization_report(output_dir, result: dict) -> str:
    """Generate a seven-part DOCX supplement, returning its absolute path.

    Optional ``data_summary``/``train_rows``/``test_rows`` and student identity
    improve the cover. Missing new Kaggle results always remain unreported.
    ``new_cv_metrics`` describes CV-only OOF, not the final CV/full-fit mixture.
    """
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = _plain(result or {})
    recipe = result.get("recipe") or {}
    summary = result.get("data_summary") or {}
    old_cv = result.get("baseline_cv_metrics") or {}
    new_cv = result.get("new_cv_metrics") or {}
    new_public_score = result.get("new_public_score", result.get("optimized_public_score"))
    development = result.get("development_comparison") or []
    selected = str(recipe.get("candidate", "未记录"))
    selected_row = next((row for row in development if _name(row) == selected), {})
    valid = [row for row in development if _auc(row) is not None]
    singles = [row for row in valid if row.get("type", "single") == "single"]
    blends = [row for row in valid if row.get("type", "single") != "single"]
    singles.sort(key=lambda row: -_auc(row))
    blends.sort(key=lambda row: -_auc(row))
    by_name = {_name(row): row for row in valid}
    submission = result.get("submission_path") or (result.get("paths") or {}).get("submission")
    train_rows = result.get("train_rows", summary.get("train_rows", new_cv.get("rows")))
    test_rows = result.get("test_rows", summary.get("test_rows"))
    if test_rows is None and submission and Path(submission).is_file():
        with Path(submission).open(encoding="utf-8-sig", newline="") as stream:
            test_rows = max(0, sum(1 for _ in csv.reader(stream)) - 1)
    created_at = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    blocks, plain_text, images = [], [], []

    def paragraph(text, heading=False, center=False):
        blocks.append(_paragraph(text, heading=heading, center=center))
        plain_text.append(("\n" if heading else "") + str(text))

    def table(rows):
        blocks.append(_table(rows))
        plain_text.extend(" | ".join(_text(cell) for cell in row) for row in rows)

    title = "信用卡欺诈识别：优化补充实验报告（草稿）"
    paragraph(title, heading=True, center=True)
    name = result.get("student_name", summary.get("student_name"))
    number = result.get("student_number", summary.get("student_number"))
    name = name if name and "待填写" not in str(name) else "________"
    number = number if number and "待填写" not in str(number) else "________"
    paragraph(f"姓名：{name}  学号：{number}  班级：________  日期：________")
    paragraph(f"生成时间（北京时间）：{created_at}")
    paragraph("本报告补充首轮实验后的优化过程。文中实测值来自调用方提供的运行记录；个人心得、网页成绩及截图仍需本人据实核查和补充。")

    paragraph("一、实验目的", heading=True)
    paragraph(f"在首轮已完成的信用卡欺诈预测模型基础上，检验树模型、加性模型、稀疏精确值特征及小型神经网络等不同假设，争取更好的实际竞赛表现。用户设置的期望目标 ROC-AUC 为 {_text(result.get('target'))}；这是优化目标，不能当作本次已达到的分数或成绩承诺。")
    paragraph("本轮先在既有固定开发划分上比较方案，再冻结模型配方并重训生成新的官方测试集预测。最终评价仍需本人提交该 CSV 后读取 Kaggle 的新成绩。")

    paragraph("二、实验原理", heading=True)
    paragraph("欺诈识别是少数类二分类任务，输出 is_fraud 的预测概率，以 ROC-AUC 评价排序能力，辅以 Average Precision 和 Log Loss。加性模型拟合各字段的非线性单变量效应；EBM 可加入有限交互。样条模型使用训练折内节点，精确值 OneHot 假设部分离散取值存在额外效应；神经网络检验连续非线性表征。模型名称与结构本身不能证明预测更强。")
    paragraph("证据边界：首轮 outer holdout 已被查看，本轮没有把它重新包装为从未查看的独立测试。模型选型使用的开发数据已经复用，本轮选型后得到的全量 OOF 仅是诊断，不是全新的独立泛化测试。即使每个 OOF 预测由未拟合该行的折模型生成，前面的选型复用仍然存在。")
    paragraph("OOF 与最终提交预测须区分：OOF 只来自交叉验证模型对各自验证折的预测；全量 refit 使用全部训练标签，只用于官方无标签测试集预测，不能产生对训练样本的 OOF。旧 Public 成绩也不能直接迁移给新的 CSV。")

    paragraph("三、实验内容", heading=True)
    table([
        ["项目", "本次记录"], ["训练数据行数", train_rows], ["官方测试行数", test_rows],
        ["训练欺诈比例", summary.get("positive_rate", new_cv.get("positive_rate"))],
        ["原始字段数", len(summary["features"]) if isinstance(summary.get("features"), list) else result.get("feature_count")],
        ["最终开发候选", selected], ["开发 selection ROC-AUC", _auc(selected_row)],
        ["最终参数覆盖", recipe.get("params")], ["分层交叉验证折数", recipe.get("folds")],
        ["官方测试概率聚合", recipe.get("test_aggregation")],
    ])
    paragraph("不同假设只使用对应训练分区拟合预处理、样条节点、类别编码或模型参数。ID 与标签不作为输入特征；不使用其他选手预测、测试标签或未确认许可的外部原始数据。神经网络的停止轮数只由 fit 分区内部的停止集决定。")
    paragraph("参数中的 max_rounds、n_estimators 或 max_epochs 是预算，不能自动等同于实际采用迭代数。若调用方提供逐折拟合记录，应结合下文及随附日志阅读。")
    fits = result.get("fits") or result.get("fit_records")
    if fits:
        table([["拟合记录项目", "实际内容"]] + [[str(index + 1), _compact(record)] for index, record in enumerate(fits)])

    paragraph("四、实验步骤", heading=True)
    for step in [
        "1. 保留与首轮一致的开发划分：随机种子42先划出20%旧outer；仅在其余开发数据内用种子43划出selection。所有候选使用相同的selection ID和真实标签。旧outer不参与本轮重复评分或选型。",
        "2. 对候选作有限比较：平滑加性效应、有限交互、不同树模型、两种数值预处理的小型神经网络，以及样条与稀疏精确值OneHot并联。记录各候选实测selection指标及收敛情况，不将预算当作已完成训练。",
        "3. 检验预设融合或交叉拟合元模型是否在已有开发数据上提供足够收益。极小的开发分差不能当作显著改进，不能为了模型数量而强行采用融合。",
        "4. 根据开发比较冻结最终候选及参数，再执行全量训练数据的分层CV与全量refit；此后的OOF只作诊断，不根据其结果重新包装独立测试结论。",
        "5. 对官方测试集分别取得CV各折概率平均与全量refit概率，再按已记录的权重聚合，核验ID顺序、行数、概率范围及CSV哈希。本人只提交核验过的新文件。",
        "6. 保留旧CSV及其历史Public记录；提交新CSV后，另行记录新的Public Score、排名、队伍数和截图。两版提交不共享成绩标签。",
    ]:
        paragraph(step)
    aggregation = recipe.get("test_aggregation") or {}
    cv_weight, full_weight = aggregation.get("cv_mean"), aggregation.get("full_fit")
    if isinstance(cv_weight, (int, float)) and isinstance(full_weight, (int, float)):
        paragraph(f"本次已记录的官方测试聚合：p_submit = {cv_weight:g} × mean(p_CV各折) + {full_weight:g} × p_full_fit；即CV平均占 {cv_weight:.1%}、全量refit占 {full_weight:.1%}。OOF只覆盖CV部分，不能把下面的OOF指标称为整个提交聚合的实测分数。")
    else:
        paragraph("本次输入尚未完整记录CV平均与全量refit的聚合权重，不能推测最终文件的组合方式。")

    paragraph("五、实验结果", heading=True)
    paragraph("5.1 开发 selection 比较", heading=True)
    comparison_rows = [["候选", "Selection ROC-AUC", "AP", "Log Loss"]]
    for row in singles:
        metrics = row.get("selection_metrics") or {}
        comparison_rows.append([_name(row), _auc(row), row.get("average_precision", row.get("AP", metrics.get("average_precision"))),
                                row.get("log_loss", metrics.get("log_loss"))])
    table(comparison_rows)
    if not singles:
        paragraph("尚未提供可识别的单模型开发比较记录，不能据此宣称某类模型优于另一类。")
    if blends:
        paragraph("融合开发诊断（仅列已有记录中分数最高的至多五项）：")
        table([["融合候选", "Selection ROC-AUC", "相对最终单模型ΔAUC"]] + [
            [_name(row), _auc(row), f"{_auc(row) - _auc(selected_row):+.8f}" if _auc(selected_row) is not None else None]
            for row in blends[:5]
        ])
    paragraph("以上selection指标用于本轮比较，已经发生选择复用。不能依据开发榜的小数点差异直接推导新Kaggle名次。")
    paragraph("5.2 旧版与新版的全量OOF诊断", heading=True)
    old_values, new_values = _metric_values(old_cv), _metric_values(new_cv)
    table([["指标", "旧版OOF", "新版CV-only OOF"]] + [
        [old[0], old[1], new[1]] for old, new in zip(old_values, new_values)
    ])
    paired = result.get("paired_oof_comparison") or {}
    if paired:
        paragraph("按同一行进行的OOF配对比较记录：")
        table([["诊断项", "调用方实测记录"]] + [[key, _compact(value)] for key, value in paired.items()])
        paragraph("配对比较应建立在两版OOF具有相同ID和标签的基础上。即使提供了近似置信区间，也仍受前期模型选择复用与各折训练集重叠影响，不能据此宣称独立测试显著改善；更不能据此承诺新Public达到目标。")
    else:
        paragraph("尚未提供OOF配对比较记录，不推测置信区间或显著性。")
    paragraph("5.3 提交文件与平台成绩严格分开", heading=True)
    table([
        ["证据项目", "记录"],
        ["上一版CSV的Public ROC-AUC（用户报告）", result.get("baseline_public_score")],
        ["新CSV", submission],
        ["新CSV SHA-256", result.get("submission_sha256", result.get("submission_sha", result.get("sha256")))],
        ["新CSV的Public ROC-AUC", new_public_score],
        ["新CSV的Public排名", result.get("new_public_rank")],
        ["新CSV的Private结果", result.get("new_private_score")],
    ])
    if new_public_score is None:
        paragraph("新文件尚未取得Kaggle Public成绩与排名。上表旧版Public只属于用户此前提交的旧CSV，不属于新CSV。本报告不以本地OOF替代平台成绩，不填写推测排名，也不声称已达到期望目标。")
    paragraph("5.4 运行图表", heading=True)
    for image_path in sorted((output / "figures").glob("*.png")):
        image_data = image_path.read_bytes()
        if len(image_data) < 24 or image_data[:8] != b"\x89PNG\r\n\x1a\n" or image_data[12:16] != b"IHDR":
            paragraph("未嵌入无法识别的PNG：" + image_path.name)
            continue
        width, height = struct.unpack(">II", image_data[16:24])
        if not width or not height:
            continue
        images.append((image_path, image_data, width, height))
        index = len(images)
        blocks.append(_image_paragraph(index, f"rIdImage{index}", width, height, image_path.name))
        paragraph(f"图 {index}：{image_path.name}。图中OOF曲线属于CV诊断，不等同于新CSV的公开榜成绩。")
    if not images:
        paragraph("当前目录尚无可嵌入的PNG；完成实际绘图后可再次生成本报告，无需重训模型。")

    paragraph("六、实验分析", heading=True)
    selected_auc = _auc(selected_row)
    if selected_auc is not None:
        paragraph(f"本轮冻结候选为 {selected}，其已有开发selection ROC-AUC为 {selected_auc:.8f}。选定配方来自开发比较，不因后续OOF或Public结果再改称独立测试最优。")
    else:
        paragraph(f"本轮冻结候选为 {selected}；输入中未找到其开发分数，不补造分数或改进幅度。")
    # These are measured ablations, not universal claims about model families.
    ablations = [
        ("ebm_additive", "ebm_interactions", "EBM增加有限交互"),
        ("ebm_interactions", "ebm_smooth_long", "进一步延长EBM预算"),
        ("neural_quantile_64_32", "neural_signedlog_64_32", "神经网络数值预处理替换"),
        ("sparse_exact_spline_c003", "sparse_exact_spline_c03", "稀疏精确值模型减弱正则（C增大）"),
        ("catboost_depth3", "catboost_depth4", "CatBoost树深改变"),
    ]
    ablation_rows = [["对照内容", "原方案AUC", "变更后AUC", "ΔAUC"]]
    for before_name, after_name, description in ablations:
        before, after = by_name.get(before_name), by_name.get(after_name)
        if before is not None and after is not None:
            ablation_rows.append([description, _auc(before), _auc(after), f"{_auc(after) - _auc(before):+.8f}"])
    if len(ablation_rows) > 1:
        table(ablation_rows)
    neural = [row for row in singles if "neural_" in _name(row)]
    sparse_rows = [row for row in singles if "sparse_exact_" in _name(row)]
    for family, records in [("本次两种预处理的小型神经网络", neural), ("本次稀疏精确值与样条并联模型", sparse_rows)]:
        if records and selected_auc is not None:
            best_family = max(records, key=_auc)
            difference = _auc(best_family) - selected_auc
            paragraph(f"{family}中最高的已记录selection AUC为 {_auc(best_family):.8f}（{_name(best_family)}），相对冻结方案差值 {difference:+.8f}。"
                      + ("本轮没有得到替代冻结方案的开发证据。" if difference <= 0 else "该差异仍是复用开发数据上的描述，需结合冻结决策解释。"))
    paragraph("消融说明：如果延长预算、减弱正则或加入精确值效应后分数下降，应记录为本次假设未被支持，不能把更长训练、更复杂结构或更多特征自动称为改进。容量与稀有类别噪声可能影响方差，但本次分差本身不足以证明具体因果机制或普遍过拟合。神经网络没有胜出也不等于该类方法在其他设置下必然无效。")
    if blends and selected_auc is not None:
        gain = max(_auc(row) for row in blends) - selected_auc
        paragraph(f"已提供融合记录中的最高selection分数相对冻结方案增益为 {gain:+.8f}。微小的重复开发增益不能当作稳定、显著改善；增加模型训练与维护成本应有相应证据。最终是否采用多模型融合，以冻结recipe为准。")
    if result.get("selected_justification"):
        paragraph("冻结决策说明：" + _text(result["selected_justification"]))
    paragraph("最终CV平均与全量refit的概率聚合属于同一冻结方案的重训输出组合。OOF并未评估全量refit分支，也没有证明该聚合一定优于纯CV平均。公开榜只使用部分测试样本，最终私榜和真实业务分布还可能不同；实际结果需等待新CSV提交后核对。")

    paragraph("七、个人心得", heading=True)
    paragraph("【待本人根据实际操作、理解及学习经历填写】")
    paragraph("请本人说明：为何仍需保留失败候选记录；如何区分开发选择、旧outer、OOF诊断与新Public；哪些改动有数据支持；为何没有仅为模型数量而采用融合；本人核查、修改并能独立解释哪些代码。")
    paragraph("本人完成的工作与问题处理：____________________________________________")
    paragraph("本人对消融结果和局限的理解：__________________________________________")
    paragraph("AI辅助范围、本人核查内容及后续改进：__________________________________")
    docx_path = output / "credit_card_fraud_optimization_report_draft.docx"
    _write_docx(docx_path, blocks, images, title, created_at)
    (output / "credit_card_fraud_optimization_report_draft.txt").write_text("\n".join(plain_text) + "\n", encoding="utf-8")
    return str(docx_path)
