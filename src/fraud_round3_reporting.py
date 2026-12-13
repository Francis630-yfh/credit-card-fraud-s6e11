"""Seven-part report of measured third-round experiments and their limits.

This module only formats supplied results. It does not train models, infer an
online score, or reuse historical Public scores for a different submission.
"""
from __future__ import annotations

import math
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fraud_reporting import (_image_paragraph, _paragraph, _plain, _table,
                             _text, _write_docx)


def _display(value):
    return "" if value is None else _text(value)


def _metrics(row):
    row = row if isinstance(row, dict) else {}
    return row.get("selection_metrics") or row.get("cv_metrics") or row.get("metrics") or row


def _auc(row):
    value = _metrics(row).get("roc_auc")
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _name(row):
    return str(row.get("name", row.get("candidate", row.get("component", ""))))


def _compact(value):
    if isinstance(value, list) and len(value) > 16:
        return f"共 {len(value)} 项；完整内容见随附 JSON 记录。"
    if isinstance(value, dict):
        return {key: _compact(item) for key, item in value.items()}
    return value


def make_round3_report(output_dir, result: dict) -> str:
    """Write ``fraud_round3_report_draft.docx`` using supplied real results.

    Missing fields remain blank. New OOF scores describe the CV branch only;
    the full-fit inference branch and Public leaderboard are separate evidence.
    """
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = _plain(result or {})
    recipe = result.get("recipe") or {}
    summary = result.get("data_summary") or {}
    baseline = result.get("baseline_cv_metrics") or {}
    current = result.get("new_cv_metrics") or {}
    comparison = result.get("development_comparison") or []
    components = recipe.get("components") or []
    sources = result.get("source_references", recipe.get("source_references", [])) or []
    sources = [sources] if isinstance(sources, dict) else sources
    submission = result.get("submission_path")
    new_public = result.get("new_public_score")
    created = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    blocks, text_lines, images = [], [], []

    def paragraph(text, heading=False, center=False):
        blocks.append(_paragraph(text, heading=heading, center=center))
        text_lines.append(("\n" if heading else "") + str(text))

    def table(rows):
        safe_rows = [[_display(value) for value in row] for row in rows]
        blocks.append(_table(safe_rows))
        text_lines.extend(" | ".join(row) for row in safe_rows)

    title = "信用卡欺诈识别：数字结构与残差提升实验报告（草稿）"
    paragraph(title, heading=True, center=True)
    paragraph(f"姓名：{_display(result.get('student_name', summary.get('student_name')))}  "
              f"学号：{_display(result.get('student_number', summary.get('student_number')))}  班级：________  日期：________")
    paragraph("生成时间（北京时间）：" + created)
    paragraph("本稿记录第三轮实际模型优化。个人心得、身份信息、平台排名和截图由本人核查补齐；缺少的数据不推测填写。")

    paragraph("一、实验目的", heading=True)
    paragraph("在浅层 LightGBM 和 EBM 的已有结果基础上，检查此前特征表达与训练策略是否遗漏了合成表格数据的数字取值结构，重新比较可复现的方法，并生成可提交的官方测试集概率。")
    paragraph(f"本轮期望 Public ROC-AUC 达到 {_display(result.get('target'))}。该数值是任务目标；本地开发指标、交叉验证指标和历史 Public 成绩均不能替代新 CSV 的平台实测成绩。")

    paragraph("二、实验原理", heading=True)
    paragraph("ROC-AUC 衡量欺诈样本与正常样本的排序能力；本实验同时记录 Average Precision 与 Log Loss。原始数值的连续大小可由样条或树拟合，但精确取值、舍入尺度、数位尾部及有效数字前缀可能表示不同的合成数据效应。该解释是建模假设，是否有用由同一开发划分上的消融检验。")
    paragraph("新方法将原始字段与多尺度数字 keys 结合。目标编码把某个 key 的标签比例与训练先验作平滑；训练行的编码通过当前训练分区内部五折交叉拟合产生，每行不使用自身所在编码折的标签。预测阶段使用当前训练分区拟合的映射，未见 key 回退至训练先验。词表、分位边界与计数均在当前训练分区拟合，ID 与标签不作为输入特征。")
    paragraph("正则化 GLM 在连续样条、类别与目标编码表征上拟合 logit。可选的浅层 LightGBM 以 GLM logit 为初始分数，再学习剩余非线性与交互：p = sigmoid(z_GLM + f_tree)。本轮树结构与迭代数以冻结配方为准；更复杂或更长的训练不自动表示更高的泛化性能。")
    paragraph("方法研究参考 GitHub 账号 kabartay 的公开 MIT 项目；本地独立实现特征与训练流程，未使用其他选手预测、模型权重、测试标签或外部原始数据。来源作者报告的分数不记作本实验结果。引用信息和许可位置如下；原始 MIT 版权与许可声明应随源码研究副本保留。")
    if sources:
        table([["公开研究来源", "URL", "源码版本", "许可与本地位置"]] + [
            [item.get("author", item.get("account", "kabartay")),
             item.get("url", item.get("repository")), item.get("commit"),
             item.get("license_path", item.get("license"))]
            for item in sources if isinstance(item, dict)
        ])

    paragraph("三、实验内容", heading=True)
    table([
        ["项目", "实际记录"],
        ["训练样本数", result.get("train_rows", summary.get("train_rows"))],
        ["官方无标签测试样本数", result.get("test_rows", summary.get("test_rows"))],
        ["训练欺诈比例", summary.get("positive_rate", current.get("positive_rate"))],
        ["输入原始特征数", result.get("feature_count")],
        ["旧开发 fit / selection 行数", "447974 / 111994"],
        ["新模型分层 CV 折数", recipe.get("folds")],
        ["CV 随机种子", recipe.get("seed")],
        ["官方测试概率聚合", recipe.get("test_aggregation")],
    ])
    if components:
        table([["冻结组件", "方法", "组合权重", "实际固定树轮数", "GLM参数", "树参数"]] + [
            [item.get("name"), item.get("kind"), item.get("weight"), item.get("iterations"),
             item.get("base_params", item.get("params")), item.get("boost_params")]
            for item in components
        ])
    paragraph("消融范围包括更高交互容量、数字精确值与多尺度 keys、单尺度或多尺度平滑目标编码、GLM 残差树，以及频率特征和小型神经网络。未胜出的设置保留实测记录，不能据此笼统否定某类模型。")

    paragraph("四、实验步骤", heading=True)
    steps = [
        "1. 保留原始 CSV 和两版历史提交。按种子42分层划出20%旧 outer，再在其余开发数据中按种子43分层划出 selection。旧 outer 先前已查看，本轮不将其称为新的独立测试。",
        "2. 所有开发候选仅拟合相同的 fit 分区；核验 selection 的 ID、标签和顺序一致。在 fit 内学习词表、节点、计数及内部五折目标编码，完整记录实际参数和停止情况。",
        "3. 在既有 selection 比较原始 EBM、数字 GLM、残差树及有限的固定融合。该开发集已反复用于选型，其分数属于开发诊断，不属于独立测试。",
        "4. 根据开发结果冻结组件、参数、树迭代数、CV设置和测试聚合权重，再运行全训练集的分层CV与全量refit。各外层验证折标签不进入对应模型及其预处理。",
        "5. 拼接各折对自身验证行的预测得到CV-only OOF；每个训练 ID 恰好有一项 OOF。全量refit只预测官方无标签测试集，不进入训练集OOF。",
        "6. 按冻结配方聚合官方测试集概率，检查行数、样例提交ID顺序、有限值与[0,1]范围，计算CSV SHA-256。本人提交新CSV后，单独记录其新Public与排名。",
    ]
    for step in steps:
        paragraph(step)
    aggregation = recipe.get("test_aggregation") or {}
    if isinstance(aggregation, dict):
        cv_weight, full_weight = aggregation.get("cv_mean"), aggregation.get("full_fit")
        if isinstance(cv_weight, (int, float)) and isinstance(full_weight, (int, float)):
            paragraph(f"官方测试预测采用 p_submit = {cv_weight:g} × mean(p_CV) + {full_weight:g} × p_full_fit。"
                      "若存在多个组件，则组件按上表冻结权重先作对应聚合；完整执行顺序以 recipe 和脚本为准。")
    fits = result.get("fits") or []
    if fits:
        paragraph("实际逐折与全量拟合记录：")
        table([["记录", "实际拟合信息"]] + [[index+1, _compact(item)] for index,item in enumerate(fits)])

    paragraph("五、实验结果", heading=True)
    paragraph("5.1 同一开发划分的方法比较", heading=True)
    valid_rows = [row for row in comparison if isinstance(row, dict) and _auc(row) is not None]
    valid_rows.sort(key=lambda row:-_auc(row))
    if valid_rows:
        table([["方案", "类型", "Selection ROC-AUC", "AP", "Log Loss"]] + [
            [_name(row), row.get("type", "single"), _auc(row),
             _metrics(row).get("average_precision"), _metrics(row).get("log_loss")]
            for row in valid_rows
        ])
    else:
        paragraph("当前输入未提供开发比较结果；待实际运行记录补齐。")
    paragraph("上述候选共享开发划分，可用于比较本次具体特征与方法。反复比较会产生选择偏差，不能把开发提升直接换算为Public提升或排名。")
    paragraph("5.2 全量训练数据的选型后OOF诊断", heading=True)
    metrics = [("roc_auc","ROC-AUC"),("average_precision","Average Precision"),
               ("log_loss","Log Loss"),("rows","OOF行数"),("positive_rate","欺诈比例")]
    table([["指标", "上一轮EBM（3折）", "本轮冻结方法CV-only OOF"]] + [
        [label,baseline.get(key),current.get(key)] for key,label in metrics
    ])
    paragraph("上一轮 EBM 为三折，本轮以配方记载的五折为准。三折与五折每个模型使用的训练比例不同，因此这两列不是完全同训练量的受控方法对照；方法比较应优先查看前面的同划分开发结果。新OOF是在开发选型后计算的诊断，不能称为新独立测试。最终提交含全量refit分支时，该分支并未包含在OOF指标内。")
    fold_records = current.get("fold_metrics") or []
    if fold_records:
        table([["CV折", "ROC-AUC", "AP", "Log Loss", "验证行数"]] + [
            [row.get("fold", index), _metrics(row).get("roc_auc"), _metrics(row).get("average_precision"),
             _metrics(row).get("log_loss"), _metrics(row).get("rows")]
            for index,row in enumerate(fold_records) if isinstance(row,dict)
        ])
    paragraph("5.3 历史Public与新文件", heading=True)
    table([
        ["证据", "记录"],
        ["首轮LightGBM旧CSV Public（用户报告）", result.get("previous_lgb_public_score")],
        ["上一轮EBM旧CSV Public（用户报告）", result.get("baseline_public_score")],
        ["本轮新CSV路径", submission],
        ["本轮新CSV SHA-256", result.get("submission_sha256")],
        ["本轮新CSV Public", new_public],
        ["本轮新CSV Public排名", result.get("new_public_rank")],
        ["本轮新CSV Private", result.get("new_private_score")],
    ])
    if new_public is None:
        paragraph("本轮新CSV尚无Public实测记录，目标是否达到仍未知。历史成绩分别属于此前两版CSV，不贴在本轮新CSV上；本地OOF也不替代平台成绩。")
    paragraph("5.4 实测图表", heading=True)
    for path in sorted((output/'figures').glob('*.png')):
        data = path.read_bytes()
        if len(data)<24 or data[:8] != b'\x89PNG\r\n\x1a\n' or data[12:16] != b'IHDR':
            continue
        width,height = struct.unpack('>II',data[16:24])
        if not width or not height:
            continue
        images.append((path,data,width,height))
        index=len(images)
        blocks.append(_image_paragraph(index,f'rIdImage{index}',width,height,path.name))
        paragraph(f"图 {index}：{path.name}。开发比较与OOF曲线均为本地诊断，不是平台成绩图。")
    if not images:
        paragraph("当前输出目录暂无已生成的PNG图表。")

    paragraph("六、实验分析", heading=True)
    by_name = {_name(row):row for row in valid_rows}
    base_row = by_name.get('previous_ebm',by_name.get('ebm_interactions'))
    digits = [row for row in valid_rows if 'digit_glm' in _name(row)
              and row.get('type','single') == 'single']
    if base_row and digits:
        best_digit=max(digits,key=_auc)
        paragraph(f"在相同开发划分上，原EBM AUC为 {_auc(base_row):.8f}，"
                  f"最佳已记录数字GLM（{_name(best_digit)}）为 {_auc(best_digit):.8f}，"
                  f"差值 {_auc(best_digit)-_auc(base_row):+.8f}。这支持继续检验数字表征与正则化加性模型；"
                  "它并不单独证明某种生成机制，也不保证相同幅度出现在Public。")
    paragraph("此前优化主要改变常见模型容量与少量业务衍生特征；本轮把特征表达本身作为明确假设检验。精确值与多尺度 keys 让模型利用不同数值尺度，平滑与内部交叉拟合则约束稀有 key 的标签噪声。GLM提供加性起点，浅树处理剩余交互；是否采用残差树以及采用多少轮，以实测开发比较和冻结配方为准。")
    paragraph("较大交互容量、频率特征或神经网络并未自动带来足够收益。频率单模型不及原EBM、与EBM存在少量开发互补的现象，应记录为有限证据；不能为增加模型数量而默认加入最终融合。未采用候选仍保留源码、参数和真实评分，避免只报告胜出方案。")
    if result.get('selected_justification'):
        paragraph("冻结决策："+_display(result['selected_justification']))
    if result.get('validation_note'):
        paragraph("本次验证边界："+_display(result['validation_note']))
    paragraph("当前局限包括反复使用开发selection、旧outer已查看、CV训练折相互重叠，以及本轮五折相对旧三折的训练量差异。全量refit与CV平均的组合效果未被训练OOF完整测量。最终Public、Private及名次须根据本人实际提交新文件后的页面记录解释。")

    paragraph("七、个人心得", heading=True)
    paragraph("【待本人根据实际参与、理解与代码核查填写】")
    paragraph("本人完成的数据检查、代码修改与运行操作：________________________________")
    paragraph("本人对内部交叉拟合目标编码、GLM offset及防止标签泄漏的理解：________________")
    paragraph("本人如何区分开发比较、旧outer、选型后OOF与新CSV平台成绩：__________________")
    paragraph("失败实验带来的认识、AI辅助范围及本人独立核查内容：________________________")
    path=output/'fraud_round3_report_draft.docx'
    _write_docx(path,blocks,images,title,created)
    (output/'fraud_round3_report_draft.txt').write_text('\n'.join(text_lines)+'\n',encoding='utf-8')
    return str(path)
