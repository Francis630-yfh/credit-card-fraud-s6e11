# Round 13：继续考察已测有效的 rate 残差方向

> 历史轮次说明。运行与输入准备见仓库首页。文中提到的实验结果材料包、预测与验证附件保存在原实验记录中。

用户反馈：Round 12 的 `rate_residual100` 为 **0.95803**，`rate_residual075` 为 **0.95802**；此前权重 0.50 为 **0.95801**。本轮以已测 1.00 版本为比较基准，固定生成 1.50 与 2.00 两档，继续探索能否接近前 50 名。用户未报告本次新排名，以下另列官方榜单快照。

2026-11-30 北京时间 **15:25** 的[官方公开榜单](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard)显示 本项目参赛队 为 **0.95803、第 63 名**，第 50 名为 **0.95814**，第 60 名为 **0.95804**。该快照单独保存在 `outputs/round13/references/leaderboard_snapshot.json`；名次和门槛会变化，同显示分数也可能对应不同排名。

## 提交顺序

1. 优先试 `outputs/round13/final/submission_round13_rate_residual150.zip`，总残差权重 **1.50**。
2. 备选 `outputs/round13/final/submission_round13_rate_residual200.zip`，总残差权重 **2.00**。

解压后上传里面的 CSV。两份均为 299,984 行，列名为 `id,is_fraud`，按官方样例 ID 顺序保存；ZIP 中另含 SHA-256 校验文本。

**1.50 和 2.00 均指原始 `s032` 上同一原始残差的总权重。** 每份都从原始基准及固定原始输入重建，不在已经重新排序的 1.00 文件上累计修正。

## 固定公式与保护区域

所有向量和点积仅在活跃行上计算：

```text
U(x) = (average_rank(x) - 0.5) / length(x)
step = logit(U(rate_w100)) - logit(U(rate_w050))
plateau = logit(U(s064)) - logit(U(s032))
cap = quantile(abs(step), 0.985)
clipped = clip(step, -cap, cap)
beta = dot(clipped, plateau) / dot(plateau, plateau)
residual = clipped - beta * plateau
raw = logit(U(s032)) + weight * residual
```

`n32_exact.csv` 分数不高于 0.105 的 **31,498 行**继续作为冻结底部前缀，保留成员、内部顺序和完整弱序。其余 **268,486 行**按新分数重排并偏移到前缀之后。导出采用 `average_rank/(N+1)` 和固定 15 位小数，保留排序及相同分值关系。

只有总权重变化，固定截断、投影、基准和风险区域保持。该过程是确定性的，没有随机种子。既往显示分数的小幅上升不能证明更大权重仍会提高 AUC，也无法提供完整提交链的可信本地 CV。两份新 Public/CV 均待提交确认。

## 复现与校验

材料包只保留 **7 份必要输入 CSV**、本项目构建和独立审核代码、说明、反馈、结果及 SHA 清单；不包含训练集、OOF、校准模型、大型预测池或第三方 Notebook 源码。

依赖 Python、NumPy、pandas、SciPy。将比赛官方 `sample_submission.csv` 放到 `data/`，在材料解压目录运行：

```bash
python scripts/build_round13.py
python scripts/package_round13.py --check
```

独立审核使用 pandas 排名及 Python CSV 格式化，交叉核对构建中的 SciPy 排名及 pandas 导出。先回放已实测的 **0.50 与 1.00**，同时核对完整排序和 CSV 字节 SHA；再核对新 1.50/2.00 公式、冻结前缀、ID、空值、数值范围、ASCII/CRLF、ZIP CRC 和解压字节。

材料包已实际解压到临时目录，仅补入官方样例并完成重建，两份 CSV 的字节 SHA 与交付文件完全一致。

## 来源

高分基础预测包含公开模型融合与低风险规则贡献，沿用 [Areeb V34](https://www.kaggle.com/code/areebbb/s6e11-the-small-rank-shift-that-hit-0-95799?scriptVersionId=375927806)、[Rishabh V7](https://www.kaggle.com/code/rishabhbafnaiiitd/s6e11-minimal-essential-sota-pipeline?scriptVersionId=375776692)，以及此前记录的 [goodpjw2008 V50](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373761556) 与 [daoviet V20](https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100?scriptVersionId=374878420) 方向。第三方预测贡献保持明确；本轮不能作为从零独立训练模型的成绩。

所有数值输入通过 SHA-256 固定。没有读取训练标签、账号凭据或隐藏测试标签，没有网络请求或自动提交；新线上成绩由用户提交后反馈。
