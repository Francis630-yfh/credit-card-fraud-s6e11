# 第三轮：数字结构、目标编码与浅层残差提升

> 历史轮次说明。运行与输入准备见仓库首页。文中提到的实验结果材料包、预测与验证附件保存在原实验记录中。

针对用户提出“继续优化到0.95”的要求，本轮重新检查特征策略。前两版真实Public由用户报告：浅层LightGBM为 **0.94763**，EBM为 **0.94830**。这些成绩分别对应旧CSV，新版成绩需另行提交确认。

本轮新增了更充分训练的神经网络、精确值频率、不同平滑与交互的EBM、数字GLM和残差树。有效方向是改变数字特征表达：相同开发数据划分上，旧EBM的ROC-AUC为0.94379710，数字GLM为0.94615860，最终两组件固定等权组合为 **0.94644216**。神经网络、更大EBM和简单频率单模型未胜出。完整候选表是 `outputs/round3/development_comparison.csv`，失败尝试也保留。

## 上传与课程材料

- 只向Kaggle上传 `outputs/round3/submission_round3.csv`，共299,984行，列为 `id,is_fraud`。
- 最终五折OOF诊断、逐折值和文件哈希：`outputs/round3/round3_result.json`。
- 中文七部分Word草稿：`outputs/round3/fraud_round3_report_draft.docx`。身份、本人心得和最新排名截图由本人据实补充。
- 验证记录：`outputs/round3/validation.json`；全部12次拟合记录：`outputs/round3/cv/*/*/metrics.json`。
- 原Notebook为首轮基线。本轮对应服务器源码为 `src/fraud_digit.py`、`src/fraud_digit_boost.py`，一键重现入口是 `scripts/run_round3_final.py`。

2026-11-28 用户报告本版 Public 为 **0.95131**，当前第 **1213** 名，记录见 `outputs/round3/public_result.json`；未独立登录核验，名次会随榜单更新而改变。原始CSV与安全下载CSV具有相同排序，用户未指定上传变体。本地OOF不能替代线上成绩；新五折比旧三折每次使用更多训练样本，两者差异同时包含方法和训练量变化。开发比较采用同一447,974/111,994划分，能够更直接比较特征策略，但它也已被反复用于选型。旧outer已经看过，新OOF属于选型后诊断，不包装成全新的独立测试。

## 模型与证据边界

所有模型只使用本人提供的官方train/test；排除ID和target。数字keys覆盖精确取值、舍入尺度、小数尾数、有效数字前缀、字符串长度，第二组件另加固定联合键和频次。词典、分位边界及频次只从当前训练分区拟合。目标编码使用训练分区内部五折 `TargetEncoder.fit_transform`，预测使用 `.transform`。训练缓存与预测映射不同，不能用后者代替训练缓存，否则会引入自身标签统计。

GLM使用平滑率的logit、类别OneHot、风险标志和8结点分位数样条，经标准化后L2逻辑回归（C=0.01）。LightGBM用GLM训练logit作为init_score，再学习残差；预测显式相加 `sigmoid(GLM logit + tree raw_score)`。

冻结于 `outputs/round3/final_recipe.json`，在新CV训练启动前写入：

1. m=20编码的GLM＋800轮4叶LightGBM。
2. m=5/20/100编码＋联合键/频次的GLM＋400轮4叶LightGBM。

两组件等权logit组合。每组件官方测试概率先取 `q = 0.5 * mean(五折概率) + 0.5 * 全量重训概率`，最后 `p = sigmoid(0.5*logit(q1) + 0.5*logit(q2))`。OOF仅用各行对应验证折的两个预测作等权logit组合，不含全量重训分支。聚合权重不根据新CV分数调整。

方法参考MIT公开项目 [kabartay/playground-series-s6e11](https://github.com/kabartay/playground-series-s6e11)，固定源码版本和许可见 `THIRD_PARTY_NOTICES.md`。这是独立重训实现，没有使用他人预测、权重、测试标签或外部原始数据。来源作者的分数不计作本项目成绩。

## 重现

解压结果包后进入 `source/`。使用Python3.13，安装 `python -m pip install -r requirements-round3.txt`，再把本人下载的三张官方CSV放到 `data/`。脚本会核对它们与上传数据的SHA256。

材料包保留了完成的指标与预测，可直接执行 `python scripts/aggregate_round3.py` 刷新CSV、图表、报告，无需重训。要重新训练全部模型，先把 `outputs/round3/cv/` 移到备份位置，再运行：

```bash
python scripts/run_round3_final.py --workers 2 --n-jobs 8
python scripts/package_round3.py
```

服务器64核可用 `--workers 6` 并行；普通机器调低workers/n-jobs。全部训练使用CPU，无需GPU。每组件五折加一次全量，共12次拟合。已经完成且recipe哈希匹配的拟合会被复用；更改方法应使用新输出目录和新配方，避免覆盖已有提交证据。

可选重跑开发候选：`scripts/optimize_digit.py`、`scripts/optimize_digit_boost.py`，实际参数见各候选metrics.json。仅复现最终配方无需重做选型或失败候选。材料包不含原始比赛CSV和模型权重，服务器训练目录另保留权重。
