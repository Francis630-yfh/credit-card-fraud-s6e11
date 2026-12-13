"""Generate an honest Chinese experiment-report draft without office dependencies.

The module is deliberately self-contained so its source can be embedded in a
Kaggle notebook.  A leaderboard result is supplied by the user after an actual
submission; local validation scores never become a claimed Kaggle rank.
"""

from __future__ import annotations

import csv
import json
import math
import struct
from datetime import datetime, timezone, timedelta
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile


COMPETITION_URL = "https://www.kaggle.com/competitions/playground-series-s6e11"
_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _plain(value):
    """Turn common scalar/path/array values into strict JSON-compatible data."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if hasattr(value, "item"):
        return _plain(value.item())
    return str(value)


def _text(value):
    if value is None:
        return "未记录"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.6f}" if math.isfinite(value) else "未记录"
    if isinstance(value, (list, tuple)):
        return "、".join(_text(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(_plain(value), ensure_ascii=False, sort_keys=True)
    return str(value)


def _metric_values(metrics):
    """Flatten scalar or {mean, std} metrics for a readable report table."""
    result = []
    metrics = metrics if isinstance(metrics, dict) else {}
    names = [
        ("roc_auc", "ROC-AUC"),
        ("average_precision", "Average Precision"),
        ("log_loss", "Log Loss"),
        ("rows", "评估样本数"),
        ("positive_rate", "欺诈样本比例"),
    ]
    for key, label in names:
        value = metrics.get(key)
        if isinstance(value, dict):
            value = f"{_text(value.get('mean'))} ± {_text(value.get('std'))}"
        elif value is None and f"{key}_mean" in metrics:
            value = f"{_text(metrics.get(key + '_mean'))} ± {_text(metrics.get(key + '_std'))}"
        result.append([label, _text(value)])
    return result


def _feature_pairs(experiments):
    """Pair raw/engineered runs only when model settings and splits match."""
    groups = {}
    for experiment in experiments:
        config = experiment.get("config") or {}
        auc = (experiment.get("selection_metrics") or {}).get("roc_auc")
        if not isinstance(auc, (int, float)) or not math.isfinite(auc):
            continue
        signature = json.dumps([
            experiment.get("model"), config.get("model_params") or {},
            experiment.get("seed", 42), config.get("quick", False),
            config.get("holdout_size", .2), config.get("validation_size", .2),
            (experiment.get("selection_metrics") or {}).get("rows"),
        ], sort_keys=True, ensure_ascii=False)
        features = experiment.get("features") or ("engineered" if config.get("feature_transform") else "raw")
        if features not in ("raw", "engineered"):
            continue
        groups.setdefault(signature, {"raw": [], "engineered": []})[features].append(experiment)
    pairs = []
    for group in groups.values():
        raw = sorted(group["raw"], key=lambda item: str(item.get("candidate", "")))
        engineered = sorted(group["engineered"], key=lambda item: str(item.get("candidate", "")))
        for baseline, changed in zip(raw, engineered):
            raw_auc = baseline["selection_metrics"]["roc_auc"]
            engineered_auc = changed["selection_metrics"]["roc_auc"]
            pairs.append([baseline.get("candidate"), changed.get("candidate"),
                          f"{raw_auc:.8f}", f"{engineered_auc:.8f}", f"{engineered_auc - raw_auc:+.8f}"])
    return pairs


def _derived_description(name, summary):
    details = (summary.get("derived_feature_descriptions") or {}).get(name)
    if isinstance(details, dict):
        return _text(details.get("source_columns")) + "；" + _text(details.get("description"))
    if isinstance(details, str):
        return details
    descriptions = {
        "feat_amount_signed_log1p": "同一行交易金额：sign(x) × log(1 + |x|)，保留负值符号。",
        "feat_balance_signed_log1p": "同一行账户余额：sign(x) × log(1 + |x|)，保留负值符号。",
        "feat_amount_to_balance": "同一行交易金额 / 账户余额；零余额或非有限输入记为缺失。",
        "feat_distance_log1p": "同一行非负距离：log(1 + x)。",
        "feat_distance_from_home_log1p": "同一行距住所的非负距离：log(1 + x)。",
        "feat_distance_from_last_transaction_log1p": "同一行距上一交易的非负距离：log(1 + x)。",
        "feat_hours_since_last_txn_log1p": "同一行距上一交易的非负时间间隔：log(1 + x)。",
        "feat_transaction_hour_sin": "同一行交易小时 h：sin(2πh / 24)。",
        "feat_transaction_hour_cos": "同一行交易小时 h：cos(2πh / 24)。",
        "feat_transaction_weekday_sin": "同一行交易星期 d：sin(2πd / 7)，不额外推断原始起始日编码。",
        "feat_transaction_weekday_cos": "同一行交易星期 d：cos(2πd / 7)。",
        "feat_risk_flags_count": "同一行六个既有标志的真值计数：异地交易、新商户、VPN、IP国家不符、账单/收货不符、AI诈骗尝试；六列齐全且值有效时才生成。该计数不是欺诈概率，也不表示各标志的风险相等。",
    }
    return descriptions.get(name, "逐行构造的具体源字段和公式见随附特征代码；当前摘要未提供该字段的说明。")


def _threshold_rows(path):
    """Read at most six preset operating points, never choose a best point."""
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            if len(rows) >= 6:
                break
            values = []
            for key in ("threshold", "precision", "recall", "false_positives", "false_negatives"):
                try:
                    value = float(item[key])
                    if not math.isfinite(value):
                        raise ValueError("non-finite value")
                    values.append(int(value) if key.startswith("false_") else value)
                except (KeyError, TypeError, ValueError):
                    values.append(None)
            rows.append(values)
    return rows


def _rank_record(leaderboard, created_at):
    provided = _plain(leaderboard or {})
    # Only explicit platform/user evidence may populate these fields.
    return {
        "competition": "playground-series-s6e11",
        "competition_url": COMPETITION_URL,
        "recorded_at": created_at,
        "status": provided.get("status") or ("已传入记录，待本人核对平台" if provided else "未提交或尚未提供平台记录"),
        "submission_id": provided.get("submission_id"),
        "public_score": provided.get("public_score", provided.get("score")),
        "public_rank": provided.get("public_rank", provided.get("rank")),
        "private_score": provided.get("private_score"),
        "private_rank": provided.get("private_rank"),
        "total_teams": provided.get("total_teams"),
        "submitted_at": provided.get("submitted_at"),
        "leaderboard_url": provided.get("leaderboard_url") or COMPETITION_URL + "/leaderboard",
        "evidence_path": provided.get("evidence_path", provided.get("screenshot_path")),
        "source": provided.get("source"),
        "note": "分数、名次及参赛队伍数以 Kaggle 网页和本人提交记录为准；本地指标不用于推测排名。",
        "provided_record": provided,
    }


def _paragraph(text, heading=False, center=False):
    props = ''
    if heading:
        props += '<w:keepNext/><w:keepLines/>'
    props += '<w:spacing w:after="120" w:line="360" w:lineRule="auto"/>'
    if center:
        props += '<w:jc w:val="center"/>'
    run_props = (
        '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
        'w:eastAsia="宋体" w:cs="Times New Roman"/>'
        + ('<w:b/><w:bCs/>' if heading else '')
        + f'<w:sz w:val="{28 if heading else 24}"/><w:szCs w:val="{28 if heading else 24}"/>'
    )
    # XML 1.0 forbids control characters except tab/newline/carriage return.
    safe = "".join(c for c in str(text) if ord(c) >= 32 or c in "\n\r\t")
    lines = safe.splitlines() or [""]
    runs = '<w:br/>'.join(f'<w:t xml:space="preserve">{escape(line)}</w:t>' for line in lines)
    return f'<w:p><w:pPr>{props}</w:pPr><w:r><w:rPr>{run_props}</w:rPr>{runs}</w:r></w:p>'


def _table(rows):
    borders = ''.join(
        f'<w:{side} w:val="single" w:sz="4" w:color="B0B0B0"/>'
        for side in ["top", "left", "bottom", "right", "insideH", "insideV"]
    )
    body = []
    for row_index, row in enumerate(rows):
        cells = []
        for value in row:
            cells.append(
                '<w:tc><w:tcPr><w:tcW w:w="0" w:type="auto"/></w:tcPr>'
                + _paragraph(_text(value), heading=False)
                + '</w:tc>'
            )
        row_props = '<w:trPr><w:tblHeader/></w:trPr>' if row_index == 0 else ''
        body.append('<w:tr>' + row_props + ''.join(cells) + '</w:tr>')
    columns = max((len(row) for row in rows), default=1)
    grid = '<w:tblGrid>' + ''.join(f'<w:gridCol w:w="{9000 // columns}"/>' for _ in range(columns)) + '</w:tblGrid>'
    return (
        '<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/>'
        '<w:tblBorders>' + borders
        + '</w:tblBorders><w:tblLayout w:type="autofit"/></w:tblPr>' + grid + ''.join(body) + '</w:tbl>'
    )


def _image_paragraph(index, relationship, width, height, name):
    # Keep both image dimensions inside one A4 page's printable rectangle.
    scale = min(5_300_000 / width, 6_800_000 / height)
    cx, cy = int(width * scale), int(height * scale)
    return (
        '<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{index}" name="{escape(name, {chr(34): "&quot;"})}"/>'
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic><pic:nvPicPr>'
        f'<pic:cNvPr id="{index}" name="Figure {index}"/><pic:cNvPicPr/>'
        '</pic:nvPicPr><pic:blipFill>'
        f'<a:blip r:embed="{relationship}"/><a:stretch><a:fillRect/></a:stretch>'
        '</pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/>'
        f'<a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
    )


def _write_docx(path, blocks, images, title, created_at):
    namespaces = (
        f'xmlns:w="{_W}" xmlns:r="{_R}" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
    )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document {namespaces}><w:body>' + ''.join(blocks)
        + '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
        'w:header="720" w:footer="720" w:gutter="0"/></w:sectPr></w:body></w:document>'
    )
    types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        '</Types>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'<Relationship Id="rId1" Type="{_R}/officeDocument" Target="word/document.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        '</Relationships>'
    )
    doc_rels = [f'<Relationship Id="rIdStyles" Type="{_R}/styles" Target="styles.xml"/>']
    for index, _ in enumerate(images, 1):
        doc_rels.append(f'<Relationship Id="rIdImage{index}" Type="{_R}/image" Target="media/figure{index}.png"/>')
    relationships = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + ''.join(doc_rels) + '</Relationships>'
    )
    styles = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<w:styles xmlns:w="{_W}"><w:docDefaults><w:rPrDefault><w:rPr>'
        '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/>'
        '<w:sz w:val="24"/><w:szCs w:val="24"/>'
        '</w:rPr></w:rPrDefault></w:docDefaults></w:styles>'
    )
    core = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f'<dc:title>{escape(title)}</dc:title><dc:description>实验报告草稿，生成时间：{escape(created_at)}</dc:description>'
        '</cp:coreProperties>'
    )
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in {
            "[Content_Types].xml": types,
            "_rels/.rels": root_rels,
            "word/document.xml": document,
            "word/styles.xml": styles,
            "word/_rels/document.xml.rels": relationships,
            "docProps/core.xml": core,
        }.items():
            archive.writestr(name, content.encode("utf-8"))
        for index, (image_path, image_data, _, _) in enumerate(images, 1):
            archive.writestr(f"word/media/figure{index}.png", image_data)


def make_report(output_dir, experiments: list[dict], final_result: dict,
                data_summary: dict, leaderboard: dict | None = None) -> dict:
    """Write a seven-part DOCX draft and a nullable Kaggle rank record.

    Metrics must come from the caller's actual run.  Missing metrics remain
    labelled as missing.  PNG files already present in ``figures/`` are embedded
    where their PNG headers can be read; no plotting library is required.
    """
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    experiments = _plain(experiments or [])
    final_result = _plain(final_result or {})
    data_summary = _plain(data_summary or {})

    def student_field(key):
        value = str(data_summary.get(key) or "").strip()
        placeholders = {"姓名", "学号", "你的姓名", "你的学号", "your_name", "your_student_id", "none", "null"}
        if (not value or not value.strip("_ -") or "待填写" in value
                or "请填写" in value or value.lower() in placeholders):
            return ""
        return value

    student_name = student_field("student_name")
    student_number = student_field("student_number")
    created_at = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    ranking = _rank_record(leaderboard, created_at)
    rank_path = output / "rank_record.json"
    rank_path.write_text(json.dumps(ranking, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    blocks, text_lines, images, image_warnings = [], [], [], []

    def paragraph(text, heading=False, center=False):
        blocks.append(_paragraph(text, heading, center))
        text_lines.append(("\n" if heading else "") + str(text))

    def table(rows):
        blocks.append(_table(rows))
        text_lines.extend(" | ".join(_text(cell) for cell in row) for row in rows)

    title = "模式识别与机器学习实验报告（运行结果草稿）"
    paragraph(title, heading=True, center=True)
    paragraph("选题：信用卡交易欺诈识别——Kaggle Playground Series S6E11", center=True)
    paragraph(f"姓名：{student_name or '________'}  学号：{student_number or '________'}  班级：________  实验日期：________")
    paragraph(f"报告生成时间（北京时间）：{created_at}")
    paragraph("本文件根据本次运行记录自动生成。提交课程作业前，请本人核查结果、补全身份信息、截图及个人心得，并按实际运行情况修改文字。")

    paragraph("一、实验目的", heading=True)
    paragraph("将模式识别与机器学习方法用于经贸领域的信用卡交易风险识别，预测每笔交易属于欺诈的概率；比较基础模型与改进方案，学习类别不均衡评价、特征构造和无泄漏验证，形成可复现的代码、结果与实验报告。")

    paragraph("二、实验原理", heading=True)
    paragraph("将欺诈识别视为监督二分类任务，模型输出 P(is_fraud=1|x)。逻辑回归通过线性组合与 Sigmoid 函数估计概率；树集成模型通过非线性划分拟合交易特征与风险之间的关系。报告中的具体模型以本次实验记录为准。")
    paragraph("竞赛采用 ROC-AUC，衡量模型对正负样本的排序能力；Average Precision 用于补充观察不同阈值下的查准率与召回率；Log Loss 用于观察概率预测质量。ROC-AUC 与 Average Precision 越大越好，Log Loss 越小越好。类别不均衡时，不能仅凭准确率评价模型。")
    paragraph("验证分工：selection 数据上的分数用于比较候选模型和特征方案；outer holdout 仅在模型选择完成后对选定模型作一次评估；选定模型在全量训练数据上的交叉验证／OOF 用于估计重训方案表现，不作为独立的模型选择测试或独立泛化证据。不得根据 outer holdout 反复调参后仍称其为独立测试。")

    paragraph("三、实验内容", heading=True)
    paragraph(f"竞赛主页：{COMPETITION_URL}")
    paragraph("官方目标字段为 is_fraud，提交文件须包含 id 和 is_fraud 两列，后者填写欺诈概率。训练与提交必须遵守实际竞赛规则；如使用外部数据，应先确认本赛明确许可并在报告中记录来源。")
    table([
        ["数据项目", "本次运行记录"],
        ["训练集行数", data_summary.get("train_rows", final_result.get("train_rows"))],
        ["测试集行数", data_summary.get("test_rows", final_result.get("test_rows"))],
        ["训练集欺诈比例", data_summary.get("positive_rate")],
        ["最终特征数", final_result.get("feature_count")],
        ["随机种子", final_result.get("seed")],
        ["最终模型", final_result.get("model")],
        ["最终候选方案", final_result.get("candidate")],
        ["数据指纹", data_summary.get("data_fingerprint")],
    ])
    paragraph("数据特征：" + _text(data_summary.get("features")))
    paragraph("实验比较原始特征（raw）与构造特征（engineered）方案；每个候选的具体配置和是否实际运行以以下实验记录及随附代码为准。")
    final_config = final_result.get("config") or {}
    table([
        ["最终训练配置", "实际记录"],
        ["model_params（覆盖代码默认参数）", final_config.get("model_params", {})],
        ["feature_transform", final_config.get("feature_transform") or ("无（raw）" if "feature_transform" in final_config else "未记录")],
        ["全量分层CV折数", final_config.get("folds")],
        ["训练线程数", final_config.get("n_jobs")],
        ["outer holdout比例", final_config.get("holdout_size")],
        ["开发数据中selection比例", final_config.get("validation_size")],
    ])
    paragraph("以上 model_params 为对随附训练代码默认值的覆盖；n_estimators、iterations 或 max_iter 等配置项表示迭代预算上限，不能当作本次实际拟合轮数。采用训练分区内部 early stopping 的方案，以每次 fit 记录的 best_iteration 为准；其余默认设置见源码。")
    derived_features = data_summary.get("derived_features") or []
    if derived_features:
        paragraph(f"特征工程对照新增 {len(derived_features)} 个字段，只使用同一交易行的源字段，不读取标签、id、跨行分组统计、测试集分布或外部数据。原始字段保留；无效输入按特征代码规则记为缺失。")
        table([["新增对照特征", "逐行定义"]] + [[name, _derived_description(name, data_summary)] for name in derived_features])
        if "feature_transform" in final_config and not final_config["feature_transform"]:
            paragraph("本次最终选择为 raw 方案，以上派生字段仅用于 engineered 候选对照，没有进入最终提交模型。不能因为设计了这些字段就声称它们改善了结果。")
    else:
        paragraph("本次数据摘要没有记录新增派生字段，不能声称完成了某种具体特征改进。")

    paragraph("四、实验步骤", heading=True)
    for step in [
        "1. 从本赛官方数据入口读取 train.csv、test.csv 和 sample_submission.csv，检查目标列、样本数、重复/缺失ID、缺失值及类别比例，并记录数据指纹。",
        "2. 按固定随机种子建立分层验证划分；先保留 outer holdout，再在其余开发数据中建立候选模型使用的 selection 划分。所有需要拟合的预处理与统计特征只使用相应训练折。",
        "3. 训练候选模型并记录 selection ROC-AUC、Average Precision、Log Loss 及耗时，使用 selection 结果选择最终方案。",
        "4. 固定模型和特征方案后，仅对该方案执行一次 outer holdout 评估，并绘制 ROC、PR 等结果图。",
        "5. 使用全量训练数据作分层交叉验证，各模型在对应训练折拟合，记录 OOF 估计，再平均官方测试集概率作为提交预测；核验提交文件的行数、id 对齐、列名及概率范围。",
        "6. 由本人在 Kaggle 提交实际生成的 CSV；待平台评分后记录提交编号、分数、名次、队伍数和时间，并保存本人提交页及排行榜截图。未提交时不填写分数或推测名次。",
    ]:
        paragraph(step)
    if final_result.get("fits"):
        paragraph("最终方案各次拟合的实际记录如下。split 标识开发集拟合或全量CV训练折；训练行数与评估行数不同。迭代预算与实际采用轮数分开列示，未记录的轮数不作推断。")
        table([["拟合分区（split）", "训练行数", "实际采用轮数（best_iteration）", "耗时（秒）"]] + [
            [fit.get("split"), fit.get("training_rows", fit.get("rows")), fit.get("best_iteration"), fit.get("seconds")]
            for fit in final_result["fits"]
        ])
    paragraph("以上为实验流程说明；实际完成情况应结合下表、运行日志和输出文件核查。缺失项显示为“未记录”，不能视为已经完成。")

    paragraph("五、实验结果", heading=True)
    paragraph("5.1 候选方案的 selection 结果", heading=True)
    rows = [["候选 / 模型", "特征方案", "ROC-AUC", "AP", "Log Loss", "耗时（秒）"]]
    for experiment in experiments:
        metrics = experiment.get("selection_metrics") or {}
        rows.append([
            str(experiment.get("candidate", "未记录")) + " / " + str(experiment.get("model", "未记录")),
            experiment.get("features"), metrics.get("roc_auc"),
            metrics.get("average_precision"), metrics.get("log_loss"),
            experiment.get("total_seconds", metrics.get("total_seconds")),
        ])
    table(rows)
    if not experiments:
        paragraph("尚无候选实验记录，不能作模型优劣结论。")
    for experiment in experiments:
        metrics = experiment.get("selection_metrics") or {}
        paragraph(
            f"候选 {_text(experiment.get('candidate'))}：selection 评估样本数 {_text(metrics.get('rows'))}，"
            f"欺诈样本比例 {_text(metrics.get('positive_rate'))}。"
        )
    paragraph("5.2 选定模型的 outer holdout 结果（一次评估）", heading=True)
    table([["指标", "结果"]] + _metric_values(final_result.get("holdout_metrics")))
    paragraph("5.3 选定模型的全量交叉验证／OOF 结果", heading=True)
    table([["指标", "结果"]] + _metric_values(final_result.get("cv_metrics")))
    paragraph("此处 OOF 与前述独立保留集的用途不同，不与 selection 或 outer holdout 混称为独立测试结果。")
    paragraph("5.4 运行图表与输出文件", heading=True)
    figures_dir = output / "figures"
    for image_path in sorted(figures_dir.glob("*.png")):
        image_data = image_path.read_bytes()
        if len(image_data) < 24 or image_data[:8] != b"\x89PNG\r\n\x1a\n" or image_data[12:16] != b"IHDR":
            image_warnings.append(f"PNG 格式无法识别，未嵌入：{image_path.name}")
            continue
        width, height = struct.unpack(">II", image_data[16:24])
        if not width or not height:
            image_warnings.append(f"PNG 尺寸无效，未嵌入：{image_path.name}")
            continue
        images.append((image_path, image_data, width, height))
        index = len(images)
        blocks.append(_image_paragraph(index, f"rIdImage{index}", width, height, image_path.name))
        paragraph(f"图 {index}：{image_path.name}（来自本次输出目录；阅读图内标题确认评估数据划分）")
        text_lines.append(f"图文件：{image_path}")
    if not images:
        paragraph("本次输出目录中没有可嵌入的 PNG 图表。请在运行绘图后重新生成报告，并补充实际运行截图。")
    for warning in image_warnings:
        paragraph(warning)
    paths = final_result.get("paths") or {}
    if paths:
        for key, value in paths.items():
            paragraph(f"{key}：{_text(value)}")
    else:
        paragraph("输出文件路径：未记录。")
    threshold_path = output / "threshold_analysis.csv"
    if threshold_path.is_file():
        paragraph("5.5 预设阈值下的实际经营权衡", heading=True)
        threshold_values = _threshold_rows(threshold_path)
        if threshold_values:
            table([["阈值", "Precision", "Recall", "误报FP", "漏报FN"]] + threshold_values)
            paragraph("上表按 threshold_analysis.csv 的原始顺序列出至多六个预设阈值，是选定模型在 outer holdout 上的描述性结果。没有据此调整阈值、重新选择模型或声称某个阈值最优；若要实际选经营阈值，应在开发数据上另行确定成本假设与阈值，再进行独立评估。")
        else:
            paragraph("阈值文件存在，但没有可展示的数据行。")
    paragraph("5.6 Kaggle 实际提交与排行榜记录" if threshold_path.is_file() else "5.5 Kaggle 实际提交与排行榜记录", heading=True)
    table([
        ["项目", "平台实际记录"], ["记录状态", ranking["status"]],
        ["提交编号", ranking["submission_id"]], ["Public 分数", ranking["public_score"]],
        ["Public 名次", ranking["public_rank"]], ["Private 分数", ranking["private_score"]],
        ["Private 名次", ranking["private_rank"]], ["参赛队伍数", ranking["total_teams"]],
        ["实际提交时间", ranking["submitted_at"]], ["截图路径", ranking["evidence_path"]],
    ])
    paragraph(ranking["note"])
    paragraph("排行榜地址：" + ranking["leaderboard_url"])
    if not leaderboard:
        paragraph("当前没有传入本人实际提交的证据，Kaggle 分数和排名保持空值。请本人提交后补录，并附提交结果与排行榜截图；此草稿不声称已经获得任何比赛名次。")

    paragraph("六、实验分析", heading=True)
    candidates_with_auc = [
        exp for exp in experiments
        if isinstance((exp.get("selection_metrics") or {}).get("roc_auc"), (int, float))
    ]
    if candidates_with_auc:
        best = max(candidates_with_auc, key=lambda exp: exp["selection_metrics"]["roc_auc"])
        paragraph(
            f"已记录候选中，selection ROC-AUC 最高的方案为 {_text(best.get('candidate'))}，"
            f"对应分数 {_text(best['selection_metrics']['roc_auc'])}。"
            "该结果只说明候选在本次选择划分上的相对表现，不能直接推出排行榜名次。"
        )
    else:
        paragraph("缺少可比较的 selection ROC-AUC，暂不对候选优劣作结论。")
    feature_pairs = _feature_pairs(experiments)
    if feature_pairs:
        paragraph("同模型、同参数覆盖、同随机种子与相同验证划分的 raw / engineered 配对如下；ΔAUC = engineered selection AUC − raw selection AUC，正负号分别表示本次选择划分上上升或下降。")
        table([["raw候选", "engineered候选", "raw AUC", "engineered AUC", "ΔAUC"]] + feature_pairs)
        paragraph("这些差值来自同一次 selection 划分；尤其很小的差异，不能当作统计显著或跨随机划分稳定的改进。这里没有进行显著性检验，也没有用 outer holdout 在各特征方案之间再次选择。最终 raw 方案入选并不表示特征工程有效；个别 engineered 分数略升也不能证明它普遍有效。")
    else:
        paragraph("当前记录中没有同模型、同参数与相同验证划分的完整 raw / engineered 配对，不把不同配置的分差解释为特征工程收益。")
    paragraph("请结合实际结果比较 raw 与 engineered 方案的收益、训练成本及稳定性。若构造特征没有改善，应如实记录；如某个候选没有运行完成，不能将其列为失败或劣于其他模型的实验证据。")
    paragraph("分析时重点检查 selection 与 outer holdout 的差异、PR 曲线对少数类识别能力的反映、预测概率质量和业务误报成本。ROC-AUC 高并不保证某个固定阈值下的查准率或召回率满足业务需求；如选择业务阈值，应使用开发数据并报告相应成本假设。")
    paragraph("竞赛公开榜仅使用部分测试样本，模型排序可能随隐藏测试集改变；OOF 和本地验证仍与真实业务部署存在数据分布差异。所有关于实际排名、特征贡献和模型改进的结论，均须对应本次输出或平台证据。")

    paragraph("七、个人心得", heading=True)
    paragraph("【待本人根据实际学习、操作与理解填写，不由程序代写为本人经历】")
    paragraph("建议本人回答：本实验中实际解决了什么问题；为何选择当前验证划分；哪些特征或模型改动得到数据支持；遇到过什么报错并如何定位；如何理解误报与漏报的经贸成本；哪些结论仍存在局限；本人能够独立解释并复现哪些代码。")
    paragraph("本人实际完成的工作：________________________________________________")
    paragraph("本人遇到的问题及处理：________________________________________________")
    paragraph("本人对结果的理解与后续改进：__________________________________________")
    paragraph("AI 辅助使用说明（请本人据实补充）：本项目允许使用 AI 辅助。请说明 AI 参与的代码或文字范围、本人核查与修改的内容，以及能够独立复现和解释的工作。")

    docx_name = "credit_card_fraud_report_draft.docx"
    if student_name and student_number:
        # Preserve the requested naming convention without allowing path syntax.
        def filename_part(value):
            return ''.join('_' if c in '\\/:*?"<>|' or ord(c) < 32 else c for c in value).strip(' .')

        docx_name = f"{filename_part(student_name)}_{filename_part(student_number)}_（信用卡欺诈识别）实验报告.docx"
    docx_path = output / docx_name
    text_path = output / "credit_card_fraud_report_draft.txt"
    _write_docx(docx_path, blocks, images, title, created_at)
    text_path.write_text("\n".join(text_lines) + "\n", encoding="utf-8")
    return {
        "docx": str(docx_path), "docx_path": str(docx_path),
        "rank_record": str(rank_path), "rank_record_path": str(rank_path),
        "report_text": str(text_path), "report_text_path": str(text_path),
        "figures": [str(item[0]) for item in images],
        "warnings": image_warnings,
    }
