"""Create the seven-part Chinese report for round-five diagnostics only.

Reads saved development comparisons and user-reported platform metadata. It
does not train, inspect OOF/old outer predictions, or export a submission CSV.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fraud_reporting import _paragraph, _table, _write_docx

SECTIONS = ("一、实验目的", "二、实验原理", "三、实验内容", "四、实验步骤",
            "五、实验结果", "六、实验分析", "七、个人心得")
STATUS = "diagnostic_non_submission"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def display(value, digits=8):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.{digits}f}" if math.isfinite(value) else ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def method_description(name, record):
    params = record.get("params") or record.get("base_params") or {}
    info = record.get("fit_info") or {}
    if name.startswith("char_"):
        if info.get("selected_epochs") == 0:
            return "字符网络 + GLM offset；内部选择0轮，最终返回GLM基线", "字符残差选0轮；不将其当作有效神经增量"
        return "原CSV字符卷积与字段注意力；不使用TE", (
            f"长度{params.get('length')}，最大{params.get('max_epochs')}轮；"
            f"内部选{info.get('selected_epochs')}轮，EMA={display(info.get('selected_ema'))}；"
            f"batch={params.get('batch_size')}，lr={params.get('learning_rate')}"
        )
    if "realmlp" in name:
        return ("RealMLP：原值及整数/小数类别嵌入" + (" + 独立scale TE/GLM" if params.get("feature_mode") != "raw" else ""),
                f"[512,256,128]，n_ens={params.get('n_ens')}，最大{params.get('n_epochs')}轮，"
                f"内部选{info.get('selected_epochs')}轮；PBLD实际linear")
    if "tabm" in name:
        return "官方TabM + 原值/强scale TE", (
            f"k={params.get('k')}，宽{params.get('width')}，{params.get('blocks')}层；"
            f"最大{params.get('max_epochs')}轮，内部选{info.get('selected_epochs')}轮"
        )
    if name.startswith("tebag"):
        return "多组内层交叉编码率平均后拟合一个GLM", (
            f"{params.get('bags')}组编码，te_cv={params.get('te_cv')}，"
            f"smooths={display(params.get('smooths'))}；不对全表推理重复加噪"
        )
    if name.startswith("neighbor_lgb"):
        return "邻近数值频率 + scale GLM + 浅LightGBM残差", f"固定{record.get('used_iterations')}轮；GLM offset仅加一次"
    if name.startswith("neighbor"):
        return "邻近数值频率、相邻间距 + scale GLM", "无标签频数；仅训练分区构表，训练自身计数扣1"
    if "ebm" in name.lower() or "ebm" in str(record.get("kind", "")).lower():
        return "EBM加性残差 + GLM offset", display(params or record.get("boost_params"))
    return str(record.get("kind", record.get("model_kind", "其他实际候选"))), display(params)


def make_round5_report(output):
    output = Path(output).resolve()
    comparison_path = output / "development_comparison.json"
    public_path = output / "baseline_public_result.json"
    comparison = json.loads(comparison_path.read_text())
    public = json.loads(public_path.read_text())
    if abs(comparison["baseline_auc"] - .9466121321283523) > 1e-12:
        raise ValueError("Frozen round-four development anchor differs")
    if comparison["fixed_grid"]["candidate_weights"] != [.1, .25, .5, .75]:
        raise ValueError("Unexpected development blend grid")
    if comparison["fixed_grid"]["spaces"] != ["logit", "probability"]:
        raise ValueError("Unexpected development blend spaces")
    names = [row["candidate"] for row in comparison["candidates"]]
    records, input_sha = {}, {str(comparison_path.relative_to(ROOT)): sha(comparison_path),
                            str(public_path.relative_to(ROOT)): sha(public_path)}
    for name in names:
        path = output / "experiments" / name / "metrics.json"
        if sha(path) != comparison["sources"][f"round5/{name}"]["metrics_sha256"]:
            raise ValueError(f"Re-run analyze_round5.py after metadata changed: {name}")
        records[name] = json.loads(path.read_text())
        input_sha[str(path.relative_to(ROOT))] = sha(path)
    old_rank_path = ROOT / "outputs/round3/public_result.json"
    old_rank = json.loads(old_rank_path.read_text()) if old_rank_path.is_file() else {}
    if old_rank_path.is_file():
        input_sha[str(old_rank_path.relative_to(ROOT))] = sha(old_rank_path)
    baseline, prior = public.get("public_score"), public.get("prior_public_score")
    gain = public.get("public_gain")
    if baseline is not None and prior is not None and gain is not None and abs((baseline - prior) - gain) > 1e-12:
        raise ValueError("Inconsistent historical Public gain")
    count = comparison["search_accounting"]["completed_round5_candidates"]
    cases = comparison["search_accounting"]["round5_comparison_cases"]
    best = comparison.get("best_case")
    created = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    blocks, text = [], []

    def paragraph(value, heading=False, center=False):
        blocks.append(_paragraph(value, heading=heading, center=center))
        text.append(("\n" if heading else "") + str(value))

    def table(rows):
        rows = [[display(v) for v in row] for row in rows]
        # Keep 12pt fonts while reducing redundant space inside diagnostic tables.
        compact = _table(rows).replace('w:after="120"', 'w:after="0"').replace('w:line="360"', 'w:line="300"')
        blocks.append(compact)
        text.extend(" | ".join(row) for row in rows)

    title = "信用卡欺诈识别：多算法与字符表示诊断实验报告（第五轮草稿）"
    paragraph(title, heading=True, center=True)
    paragraph("姓名：________  学号：________  班级：________  实验日期：________")
    paragraph("生成时间（北京时间）：" + created)
    paragraph(f"状态：{STATUS}。本稿记录真实开发实验；没有第五轮新提交、第五轮Public成绩或新增五折CV结果。")

    paragraph(SECTIONS[0], heading=True)
    paragraph(f"针对上一版用户反馈的Public ROC-AUC {display(baseline)}，继续检验训练策略和输入表征，目标为0.956。"
              f"上一版相对再前一版{display(prior)}仅提高{display(gain)}，本轮如实记录有效、无效及保存受限的实验，判断是否值得开展新的交叉验证。")
    paragraph("本实验关注金融交易欺诈排序。在类别高度不均衡的情况下，同时观察ROC-AUC、Average Precision（AP）和Log Loss，避免只凭模型名称、复杂度或单次排行榜微小变化评价方案。")

    paragraph(SECTIONS[1], heading=True)
    paragraph("ROC-AUC衡量随机一个欺诈样本排在随机一个正常样本之前的概率；AP刻画少数类检索质量，Log Loss同时衡量概率质量。开发集反复用于选型，因此本稿所有本轮分数均为重复开发诊断，不能写成新Public或独立测试成绩。")
    paragraph("固定参照由第四轮配方重建：50%第三轮双残差树anchor、25%尺度编码LightGBM和25%浅CatBoost，均在logit空间组合。第三轮anchor内部为两个残差树各50%；展开后四个保存预测各占25%。")
    paragraph("目标编码只在相应训练分区内部交叉拟合。本轮比较多组交叉编码率平均、仅由训练行构造的相邻数值频率与间距、使用原值/整数/小数类别嵌入的RealMLP、TabM，以及直接读取原CSV数值字符的独立字符网络。GLM offset残差推理为sigmoid(GLM logit + 残差)，只加入一次起点。")
    paragraph("字符网络保留原数值文本，以共享字符卷积和字段注意力学习表征。其词表规则固定，类别词表与数值尺度仅由内部训练行拟合；内部停止分区决定轮数及EMA/实时权重，再在完整开发fit分区按固定轮数重训。未使用外部模型权重或其他选手预测。")
    paragraph("RealMLP本轮采用官方pytabkit后端，配置8个集成成员、[512,256,128]宽度及最多3轮；输入从旧版弱TE设计调整为原值和整数/小数类别表示。记录中的plr_act_name=gelu属于传入参数，pytabkit的num_emb_type=pbld分支会覆盖为linear，因此不声称本轮启用了GELU PBLD。主干SiLU与该覆盖是不同设置。")
    paragraph("配对AUC差值区间使用含并列分数半权重的DeLong placement协方差与正态近似，保留同一样本预测间的相关性。95%区间只诊断当前已选定预测之间的差异，未修正重复模型及权重搜索的选择偏差，不能作为无偏的独立检验。")

    paragraph(SECTIONS[2], heading=True)
    split = comparison["split"]
    table([["项目", "本次记录"], ["比赛", "Kaggle Playground Series S6E11 / Predicting Credit Card Fraud"],
           ["有标签训练行 / 官方无标签测试行", "699960 / 299984"], ["原始模型输入字段 / 目标", "24 / is_fraud"],
           ["开发fit / selection行", f"447974 / {split['rows']}"],
           ["selection欺诈样本 / 总数", f"{split['positives']} / {split['rows']}"],
           ["selection ID SHA-256", split["selection_id_hash"]], ["已完成并纳入比较的候选数", count],
           ["新增比较case数（单体+固定融合）", cases], ["第五轮提交状态", STATUS]])
    table([["候选", "实际算法/输入", "实际预算或限制"]] + [[
        name, *method_description(name, records[name]),
    ] for name in names])
    paragraph("GPU用于神经网络训练，CPU用于GLM及浅树等实验；设备和训练轮数以每个候选metrics.json为准。未完成的训练或仅计时/序列化检查不计作完成候选，也不凭其名称推断成绩。")

    paragraph(SECTIONS[3], heading=True)
    for value in (
        "1. 保留用户上传的比赛数据及历史Public记录，不改变第四轮冻结输入或旧报告。ID仅用于对齐，标签不作为模型特征。",
        "2. 复用相同的447974行fit和111994行selection划分；拟合词表、尺度、编码及内部早停只使用相应训练分区。旧outer与OOF不用于本轮权重选择。",
        "3. 读取四份历史selection预测，核验列、行数、唯一ID、标签一致性、顺序、元数据指标及SHA-256；重建第三轮与第四轮anchor并检查预期AUC。",
        "4. 对每个完成候选计算单体指标，以及候选占比0.1、0.25、0.5、0.75的概率和logit融合。每候选固定9项比较，没有扩宽权重或增加任意多候选调权。",
        "5. 对第四轮anchor相对第三轮、当前最佳新case相对第四轮以及最佳新单体相对第四轮计算配对AUC差值区间，并保留全部候选与失败设置。",
        "6. 将本轮暂记为diagnostic_non_submission；不自动产生新提交CSV，不把单模型无标签test_predictions.csv视为推荐上传文件，也不声称取得了本轮平台成绩。",
    ):
        paragraph(value)

    paragraph(SECTIONS[4], heading=True)
    paragraph("5.1 固定参照与本轮单体实测", heading=True)
    anchor_metrics = comparison["fixed_anchor"]["metrics"]
    table([["方案", "ROC-AUC", "AP", "Log Loss"],
           ["第四轮固定开发anchor", anchor_metrics["roc_auc"], anchor_metrics["average_precision"], anchor_metrics["log_loss"]]] + [[
               row["candidate"], row["auc"], row["average_precision"], row["log_loss"],
           ] for row in comparison["candidates"]])
    paragraph("5.2 每个候选在预设网格中的最佳融合", heading=True)
    table([["新增候选", "候选占比/组合空间", "ROC-AUC", "相对anchor差值"]] + [[
        name,
        f"{summary['best_fixed_blend']['candidate_weight']:.2f} / {summary['best_fixed_blend']['blend_space']}",
        summary["best_fixed_blend"]["roc_auc"], summary["best_fixed_blend"]["delta_auc_vs_anchor"],
    ] for name, summary in comparison["candidate_summaries"].items()])
    if best:
        paragraph(f"当前网格最高case为{best['name']}，开发AUC={display(best['roc_auc'])}，"
                  f"相对anchor ΔAUC={display(best['delta_auc_vs_anchor'])}，"
                  f"ΔAP={display(best['delta_ap_vs_anchor'])}，ΔLogLoss={display(best['delta_log_loss_vs_anchor'])}。"
                  "这是筛选后的最高行，并非预先独立指定模型的无偏测量。")
    paragraph("5.3 配对AUC区间及多次比较限制", heading=True)
    ci_names = {"round4_anchor_vs_round3_anchor": "旧第四轮anchor－第三轮anchor",
                "best_new_case_vs_round4_anchor": "本轮最佳case－第四轮anchor",
                "best_new_standalone_vs_round4_anchor": "本轮最佳单体－第四轮anchor"}
    ci_rows = []
    for key, label in ci_names.items():
        item = comparison["paired_ci"].get(key)
        if item:
            ci_rows.append([label, item["delta_auc"], f"[{display(item['lower'])}, {display(item['upper'])}]", item["includes_zero"]])
    table([["比较", "ΔAUC", "配对95%区间", "包含0"]] + ci_rows)
    paragraph(f"当前完成{count}个候选，共{cases}项本轮开发比较；"
              f"保存最佳预测前的模型预算case下界为{comparison['search_accounting']['reported_model_budget_cases_lower_bound']}。"
              "重复运行同一输入不增加独立case。以上计数未穷尽内部停止、失败配置和此前各轮搜索，因此实际选型机会更多。")
    paragraph("区间包含0说明当前诊断未能排除无改善；即便某个区间不含0，也不能忽略该模型经过反复筛选的事实。不能将微小正增益称为显著突破。")
    paragraph("5.4 平台成绩及排名证据", heading=True)
    table([["证据", "实际记录"], ["再前一版第三轮Public（用户报告）", prior],
           ["最近已提交第四轮Public（用户报告）", baseline], ["两次旧Public差值", gain],
           ["最近第四轮Public排名", None], ["第五轮新Public", None], ["第五轮新排名", None],
           ["第五轮新提交CSV", "未生成"], ["目标Public", .956], ["目标是否已达到", "否"]])
    if old_rank.get("public_rank") is not None:
        paragraph(f"排名{old_rank['public_rank']}仅是第三轮旧Public {display(old_rank.get('public_score'))}在"
                  f"{old_rank.get('reported_date_local', '')}的用户反馈快照，不属于最近第四轮Public或第五轮。最新排名留空，未通过用户账号独立查询。")
    paragraph(f"最近平台成绩{display(baseline)}仍未达到0.956；本轮没有新Public结果。"
              "公开研究作者的分数未填入本实验结果表；开发集AUC与平台Public不能直接按差值互相换算。")

    paragraph(SECTIONS[5], heading=True)
    paragraph("本轮直接检验了表征和策略：交叉编码率bagging没有带来稳定增益，邻近数值统计及其浅树残差、RealMLP和TabM的结论以本稿当前表格为准。更换模型类别并不自动改善排序；若只有某个设置未胜出，结论限于该设置及预算。")
    if best:
        interval = comparison["paired_ci"].get("best_new_case_vs_round4_anchor") or {}
        paragraph(f"最有互补迹象的case为{best['name']}，开发提升{display(best['delta_auc_vs_anchor'])}。"
                  + ("其配对区间包含0，尚不足以证明可靠收益。" if interval.get("includes_zero") else
                     "其区间属于重复选型后的诊断，仍不足以证明独立泛化收益。")
                  + "该量级不能支持从现有Public跃升至0.956的承诺，暂不因最高开发行就替换已提交文件。")
    zero_chars = [name for name in names if name.startswith("char_") and (records[name].get("fit_info") or {}).get("selected_epochs") == 0]
    if zero_chars:
        paragraph("字符offset候选内部最优为0轮：" + "、".join(zero_chars) + "。其最终预测是原GLM，不能把该结果误写成成功训练出有效字符残差。原始字符独立网络则依据真实选定轮数完成重训。")
    missing = [name for name in names if str(records[name].get("checkpoint_status", "")).startswith("missing")]
    if missing:
        paragraph("RealMLP训练与selection/test预测已经完成，但以下候选原始标准joblib保存遇到局部schedule lambda序列化错误，未保留有效权重checkpoint："
                  + "、".join(missing) + "。指标由已保存的真实预测重新精确计算；dill保存修复仅另行小样本验证，未把它当作原权重恢复或重训成功。弱候选未因此重训，复现需按脚本重新训练。")
    paragraph("本轮材料保持来源边界：GPT-2如被依赖仅涉及官方tokenizer词表，未加载语言模型权重；外部研究只作为机制线索。字符网络由本项目独立编写。上游无LICENSE缓存源码不得收入材料包，只保留URL、SHA-256与方法说明。不存在将他人OOF、测试预测或排行榜分数冒作本项目成果的情况。")
    paragraph("当前状态保持diagnostic_non_submission。若后续要开展新CV，应先固定配方和数据/源码指纹，再只作选型后诊断；不根据新OOF或旧outer分数反复调整融合权重。未达目标、失败设置和工程限制均保留，个人需独立核查并补充平台截图。")

    paragraph(SECTIONS[6], heading=True)
    paragraph("本人实验操作与独立核查内容：________________________________________")
    paragraph("本人对特征、编码、模型和验证偏差的理解：____________________________")
    paragraph("本人对失败实验、AI辅助范围及下一步改进的认识：______________________")
    paragraph("________________________________________________________________")

    path = output / "fraud_round5_report_draft.docx"
    _write_docx(path, blocks, [], title, created)
    (output / "fraud_round5_report_draft.txt").write_text("\n".join(text) + "\n")
    readme_lines = [
        "# 第五轮诊断材料", "", f"状态：`{STATUS}`。没有生成或推荐第五轮新提交CSV。", "",
        f"最近用户反馈的第四轮Public为 **{display(baseline, 5)}**；第三轮为{display(prior, 5)}，仅提高{display(gain, 5)}。目标0.956尚未达到。第五轮没有新Public或排名。", "",
        "第三轮旧排名1213是2026-11-28用户反馈快照，不属于第四轮成绩或第五轮。姓名、个人心得、最新排名和提交截图需本人补全。", "",
        f"开发fit/selection为447974/{split['rows']}行，selection含{split['positives']}个欺诈样本。第四轮固定开发anchor AUC为{comparison['baseline_auc']:.12f}。本快照包含{count}个完成候选、{cases}个预设单体/融合case。", "",
    ]
    if best:
        ci = comparison["paired_ci"]["best_new_case_vs_round4_anchor"]
        readme_lines += [f"当前最佳开发case：`{best['name']}`，AUC={best['roc_auc']:.12f}，ΔAUC={best['delta_auc_vs_anchor']:.8f}；配对95%区间[{ci['lower']:.8f}, {ci['upper']:.8f}]。区间只作重复选型后的诊断，未校正选择偏差，不能视为独立验证或平台收益。", ""]
    readme_lines += [
        "文档：`outputs/round5/fraud_round5_report_draft.docx`（课程七部分；宋体12磅正文、英文Times New Roman、14磅加粗标题）。完整比较及输入指纹见`development_comparison.json`和CSV。", "",
        "## 复算当前诊断", "", "在项目根目录运行：", "", "```bash",
        "PYTHONPATH=/tmp/fraud-competition-deps python scripts/analyze_round5.py",
        "python scripts/report_round5.py", "```", "",
        "也可使用安装了requirements中依赖的普通Python环境，省略临时依赖路径。两个命令只读取保存的开发预测及元数据，不训练，也不读取旧outer/OOF预测。分析脚本只比较固定候选权重0.1/0.25/0.5/0.75与概率/logit两个空间；重新运行相同输入不增加独立试验。", "",
        "复算需要各Round5候选的metrics.json和selection_predictions.csv，以及Round3的digit_boost_m20/digit_boost_multismooth、Round4的lgb_enc_scalecv3/cat_offset_d2_long同名文件。scripts/analyze_round4.py是严格对齐辅助模块，也需保留。", "",
        "## 结果解释与复现限制", "",
        "RealMLP采用原始数值与整数/小数类别嵌入，并非旧版弱TE网络；配置8成员、最多3轮。PBLD分支在pytabkit中覆盖激活为linear，传入plr_act_name=gelu不代表实际启用GELU。两个RealMLP弱候选预测是真实训练产物，但原权重因joblib序列化失败未保存；dill修复另有小样本验证。材料保留metrics中的重训命令及失败说明。", "",
        "字符offset候选内部选择0轮时最终退化为GLM，不能当作字符残差成功增益。原始字符独立网络完整训练与checkpoint重载核验见char_review.json及character_checkpoint_validation.json。", "",
        "材料包不含原始比赛数据、模型权重、大型日志、候选test_predictions.csv或任何新提交文件。输入数据由用户按比赛规则自行取得。完整重训依赖另外安装官方训练库和用户数据；诊断包只保证保存预测层面的复算，不声称包含所有训练中间状态。", "",
        "外部来源见THIRD_PARTY_NOTICES_ROUND5.md及references/research_notes.json。无LICENSE的上游字符源码不打包，仅保留URL、SHA-256和机制说明；本项目实现独立编写。未下载或使用他人预测或模型权重。", "",
        f"报告数据快照UTC：{comparison['created_at_utc']}。后续新增候选后须顺序重跑分析、报告及打包，避免新旧快照混用。", "",
    ]
    (ROOT / "README_ROUND5.md").write_text("\n".join(readme_lines))

    with ZipFile(path) as archive:
        crc_ok = archive.testzip() is None
        for name in archive.namelist():
            if name.endswith(".xml"):
                ET.fromstring(archive.read(name))
        tree = ET.fromstring(archive.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs = tree.findall(".//w:p", ns)
    headings = {"".join(p.itertext()): p for p in paragraphs if "".join(p.itertext()) in SECTIONS}
    fonts_ok, heading_sizes_ok, body_sizes_ok = True, True, True
    for p in paragraphs:
        plain = "".join(p.itertext())
        for run in p.findall("w:r", ns):
            props = run.find("w:rPr", ns)
            if props is None:
                fonts_ok = False
                continue
            font, size = props.find("w:rFonts", ns), props.find("w:sz", ns)
            fonts_ok &= font is not None and font.get("{" + ns["w"] + "}eastAsia") == "宋体" and font.get("{" + ns["w"] + "}ascii") == "Times New Roman"
            if plain in SECTIONS:
                heading_sizes_ok &= size is not None and size.get("{" + ns["w"] + "}val") == "28" and props.find("w:b", ns) is not None
            elif plain not in (title, "5.1 固定参照与本轮单体实测", "5.2 每个候选在预设网格中的最佳融合", "5.3 配对AUC区间及多次比较限制", "5.4 平台成绩及排名证据"):
                body_sizes_ok &= size is not None and size.get("{" + ns["w"] + "}val") == "24"
    validation = {
        "status": "passed" if crc_ok and fonts_ok and heading_sizes_ok and body_sizes_ok and len(headings) == 7 else "failed",
        "created_at_local": created, "decision_status": STATUS,
        "report_path": str(path.relative_to(ROOT)), "report_sha256": sha(path), "report_bytes": path.stat().st_size,
        "readme_sha256": sha(ROOT / "README_ROUND5.md"), "script_sha256": sha(Path(__file__)),
        "comparison_snapshot_utc": comparison["created_at_utc"], "completed_candidates": count,
        "comparison_cases": cases, "zip_crc_ok": crc_ok, "all_xml_well_formed": True,
        "seven_course_sections_present": len(headings) == 7, "songti_and_times_new_roman": bool(fonts_ok),
        "body_font_12pt": bool(body_sizes_ok), "section_headings_bold_14pt": bool(heading_sizes_ok),
        "latest_user_reported_public": baseline, "round5_new_public": None, "latest_public_rank": None,
        "old_round3_rank_snapshot_only": old_rank.get("public_rank"),
        "new_submission_csv_generated": False, "source_and_prediction_inputs_unchanged_by_report": True,
        "input_sha256": input_sha,
    }
    (output / "report_validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n")
    if validation["status"] != "passed":
        raise ValueError("Report structure/typography validation failed")
    print(json.dumps(validation, ensure_ascii=False, indent=2))
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/round5")
    args = parser.parse_args()
    make_round5_report(args.output_dir)


if __name__ == "__main__":
    main()
