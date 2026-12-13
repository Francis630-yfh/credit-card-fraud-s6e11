# 第二轮优化与新提交

> 历史轮次说明。运行与输入准备见仓库首页。文中提到的实验结果材料包、预测与验证附件保存在原实验记录中。

本轮在服务器真实比赛数据上增加了15个候选，与上一轮浅层LightGBM作同划分比较，共覆盖6类模型。最优开发候选为带12个交互的ExplainableBoostingClassifier（EBM）。已完成三折重训及全量重训，生成 `outputs/optimization/submission_optimized.csv`，无需再训练即可上传该CSV。

| 证据 | 上一版 | 本轮EBM |
| --- | ---: | ---: |
| 固定开发selection ROC-AUC | 0.94191850 | 0.94379710 |
| 三折pooled OOF ROC-AUC | 0.94634085 | 0.94739733 |
| 三折pooled OOF Average Precision | 0.50882521 | 0.51718607 |
| Kaggle Public ROC-AUC | 0.94763（用户报告） | 0.94830（用户报告） |

**本轮尚未达到0.96，不能保证新CSV达到0.96。** 开发数据已多次用于选择，旧outer已在首轮查看，新OOF为选型后的诊断；不能用它换算Public分数或排名。OOF只衡量CV部分，最终CSV另含全量重训分支。

## 文件与提交

- 上传：`outputs/optimization/submission_optimized.csv`。299,984行，列为 `id,is_fraud`，与官方sample顺序相同。
- 旧版CSV：`outputs/optimization/submission_baseline.csv`，保留用户已报告0.94763所对应的原文件。
- Word补充草稿：`outputs/optimization/credit_card_fraud_optimization_report_draft.docx`。首轮完整报告另保留在 `outputs/server_run/`。姓名、学号、本人心得及新成绩截图需本人据实补充。
- 新指标与CSV哈希：`outputs/optimization/optimized_model_result.json`；冻结配方：`final_recipe.json`；比较表：`optimization_comparison.csv`；逐折记录：`cv/ebm_interactions/*/metrics.json`。
- `credit_card_fraud_s6e11.ipynb`是首轮Notebook；本轮EBM的可复现实现位于 `scripts/cross_validate_optimization.py` 和 `src/fraud_boosting.py`。

用户提供的“最多选择2篇提交计入最终成绩”指最终提交选择数量。日上传额度以比赛网页显示为准；本项目没有登录或代替用户提交。第二轮CSV的Public现已由用户报告为0.94830，记录见public_result.json；Private和排名未知。optimized_model_result.json和本轮初始Word属于提交前快照。

## 冻结模型

参数：`interactions=12, outer_bags=4, max_bins=256, max_interaction_bins=32, max_rounds=4000, learning_rate=0.03, min_samples_leaf=20, reg_lambda=5.0`，另有 `inner_bags=0, early_stopping_rounds=100, random_state=42, n_jobs=8`。ID与target不进入特征。EBM在每个训练分区内部完成分箱、交互选择与停止；实际停止记录见各折JSON，不把4000轮预算当成实际迭代数。

三折使用 `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`。最终测试概率为 `0.5 * mean(三折测试概率) + 0.5 * 全量重训测试概率`。该聚合在查看新CV指标前记录，不根据新CV调权。其他模型的固定融合最高开发增益只有0.00000666，未采用。配对OOF差值区间仅为有选择复用和重叠训练集限制的近似描述。

## 复现

解压材料包后进入 `source/`；该目录保持src、scripts、outputs的项目布局。新建Python 3.13环境，执行 `python -m pip install -r requirements-optimization.txt`。把本人下载的官方 `train.csv`、`test.csv`、`sample_submission.csv` 放在 `data/`，原始比赛数据不打入材料包。

材料已附完成的预测与指标。要重新训练，请先将 `outputs/optimization/cv/ebm_interactions/` 移到另一个备份位置，避免脚本复用已有结果；保留 `cv_specs/ebm_interactions.json` 与 `final_recipe.json`。依次执行：

```bash
python scripts/cross_validate_optimization.py --candidate ebm_interactions --fold 0 --n-jobs 8
python scripts/cross_validate_optimization.py --candidate ebm_interactions --fold 1 --n-jobs 8
python scripts/cross_validate_optimization.py --candidate ebm_interactions --fold 2 --n-jobs 8
python scripts/cross_validate_optimization.py --candidate ebm_interactions --fold full --n-jobs 8
python scripts/aggregate_optimization.py
```

服务器单个CV折约4分钟，全量约6分钟；运行速度随环境变化。EBM采用CPU，无需GPU。汇总脚本读取材料包内的首轮OOF、开发比较与冻结配方，重新生成新CSV、图表和报告。若只刷新文档与验证，可复用现有预测运行汇总，不会重训。

比较实验代码为 `scripts/optimize_*.py`，需要额外安装 `requirements-experiments-optional.txt`；各候选实际参数记录在 `outputs/optimization/experiments/*/metrics.json`，这是失败尝试与选型的可审查证据。不要把开发诊断写成独立测试，也不要把上一版线上成绩写到新文件上。
