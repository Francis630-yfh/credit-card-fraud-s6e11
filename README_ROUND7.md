# 第七轮：在 0.95758 基线上调整排名外推

> 历史轮次说明。运行与输入准备见仓库首页。文中提到的实验结果材料包、预测与验证附件保存在原实验记录中。

第六轮 `submission_round6.csv` 已由用户实测 Public **0.95758**，当时约 **110 名**。本轮先尝试 `outputs/round7/final/submission_round7_a165.zip`，解压后上传其中的 CSV。`submission_round7_b205.zip` 是更强外推的后备实验，建议取得 A 的实际分数后再决定是否使用。两个候选均未提交，当前没有它们的 Public 或 CV 成绩，不能保证进入前 100。

## 本次改动

沿用已验证的公开 AG/AC 预测、四个低风险区域与裁剪规则，将外推强度从 alpha=1.28 改为 A=1.65、B=2.05。alpha=1.28 和公开来源 alpha=1.35 的排名均已独立复现；后者来源记录的 Public 是 0.95760，不能写成本轮候选成绩。

```text
U(v) = (average_rank(v)-0.5)/N
L(v) = logit(U(v))
gap = L(AG)-L(AC)
cap = quantile(abs(gap[非zone行]), 0.99)
raw = L(AG)+alpha*clip(gap,-cap,cap)
prediction = U(U(raw)-2*zone_mask)
```

最终按 average_rank/(N+1) 输出 15 位小数，保持完整排名与并列关系。每份 CSV 都有 299,984 行，ID 与比赛样例顺序一致，无空值，附带 SHA-256 和 ZIP CRC 校验。

本路线完全确定，不使用随机种子。更改一个未参与计算的 seed 不会产生新排名。现有公开多种子预测检查保留在 `outputs/round7/diagnostics/public_seed_audit.json`；不能用模型文件名或来源标题里的分数来选择“最佳种子”。完整高分链路缺少配对 OOF，因此本轮是等待真实提交反馈的两组固定参数实验，未把它们包装成本地 CV 提升。

## 来源与材料

- AG/AC 数值输入：[goodpjw2008 v50](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373761556)。
- 已实测的基线路线：[daoviet v20](https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100?scriptVersionId=374878420)，保留上游 wenimohamed、areebbb、malyshevdanil 等贡献者署名。
- alpha=1.35 对照：[mzishran v13](https://www.kaggle.com/code/mzishran/credit-card-fraud-tuning-step-ag-continuation?scriptVersionId=375068655)。
- 区域辅助代码：[kabartay](https://github.com/kabartay/playground-series-s6e11/blob/7e7e6be6a4c9d82e51b32d3dbe2f73a0d1a6ce9b/src/zones.py)，MIT 声明随包保留。

材料明确使用第三方公开预测，不冒称全部自行训练。保留来源版本、数值文件 SHA、公式审计与用户实测基线。公开 Notebook 的具体许可证未从可读元数据核实，因此不附带其完整 Notebook 或提取源码。公共榜反馈驱动的参数探索不能替代独立 CV，也不证明私榜表现。

## 离线重建

安装 numpy、pandas、scipy。把本人已取得的比赛 `test.csv`、`sample_submission.csv` 放入 `data/`，在项目根目录运行：

```bash
python scripts/build_round7_continuations.py
python scripts/package_round7.py
```

材料包含自己的脚本、必要的三份外部数值 CSV、已实测的第六轮基线、两份候选及校验元数据，不含比赛原始数据、训练模型、大型预测池或上游完整源码。打包时会实际解包到临时目录，仅链接官方 test/sample 数据，重新执行 builder，并核对两份候选的 CSV 字节 SHA 完全一致。验收记录见 `outputs/round7/independent_audit.json` 和 `outputs/round7/package_rebuild_validation.json`。

另有通用确定性融合工具 `scripts/prepare_round7.py`，可执行固定权重 rank/logit_rank 融合，以及 `--residual-clip-quantile 0.985 --rank-convention midpoint` 的裁剪残差实验；它不自动选择参数、不自动提交。种子诊断脚本需要原始历史预测池才能重跑，不是重建这两份候选的依赖。
