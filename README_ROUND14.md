# Round 14：继续延长已测有效的 rate 残差

> 历史轮次说明。运行与输入准备见仓库首页。文中提到的实验结果材料包、预测与验证附件保存在原实验记录中。

用户反馈：Round 13 的总权重 **1.50 为 0.95805，2.00 为 0.95807**。本轮以已测 2.00 版本作为比较基准，固定生成 3.00 与 4.00 两档，继续探索能否向前 50 名推进。新排名尚未报告；两份新分数需要提交确认。

2026-11-30 北京时间 **15:37:50** 的[官方公开榜单](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard)显示 本项目参赛队 为 **0.95807、第 56 名**，第 50 名为 **0.95814**，第 60 名为 **0.95805**。这是单独取得的官方快照，保存在 `outputs/round14/references/leaderboard_snapshot.json`；用户反馈中的未报排名保持空值。门槛和名次会变化，同显示分数也可能对应不同排名。

## 提交顺序

1. 优先试 `outputs/round14/final/submission_round14_rate_residual300.zip`，总权重 **3.00**。
2. 备选 `outputs/round14/final/submission_round14_rate_residual400.zip`，总权重 **4.00**。

解压后上传里面的 CSV。每份共 299,984 行，列名为 `id,is_fraud`，按官方样例 ID 顺序保存；ZIP 另含 SHA-256 文本用于检查下载完整性。

**3.00 和 4.00 均指原始 `s032` 上固定原始残差的总权重。** 每份直接从原始输入重建，不在已重排的 2.00 预测上累计修正。此前连续几档得分上升不保证更大权重仍会涨分。

## 固定公式

仅对活跃行计算以下向量和点积：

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

`n32_exact.csv` 分数不高于 0.105 的 **31,498 行**继续作为冻结底部前缀，成员、内部顺序和完整弱序保持。其余 **268,486 行**按新分数重排，再偏移到前缀之后。导出采用 `average_rank/(N+1)`，固定 15 位小数，保持排序与相同分值关系。

只改变总权重，基准、截断、投影、原始残差和风险区域均保持。本步骤确定性执行，没有随机种子，没有重新训练模型。完整高分参考缺少匹配的 OOF，因此未声明新完整链路 CV；新 Public/CV 均为未测状态。

## 复现与校验

材料包仅含 **7 份必要输入 CSV**、本项目构建和独立审核代码、说明、反馈、结果及 SHA 清单。不需要训练数据、OOF、校准模型、大型预测池或网络。

依赖 Python、NumPy、pandas、SciPy。将官方 `sample_submission.csv` 放入 `data/`，在材料包解压目录运行：

```bash
python scripts/build_round14.py
python scripts/package_round14.py --check
```

独立审核使用 pandas 排名和 Python CSV 格式化，与构建中的 SciPy 排名、pandas 导出交叉核对。先重放已测 **0.50 和 2.00** 两版，核对完整排序及 CSV 字节 SHA；随后核对新 3.00/4.00 公式、冻结前缀、ID、空值、数值范围、ASCII/CRLF、ZIP CRC 和解压字节。

材料包已实际解压到临时目录，仅补入官方样例并完成重建，两份 CSV 的字节 SHA 与交付文件完全一致。

## 来源

高分基础预测包含公开模型融合及低风险规则贡献，沿用 [Areeb V34](https://www.kaggle.com/code/areebbb/s6e11-the-small-rank-shift-that-hit-0-95799?scriptVersionId=375927806)、[Rishabh V7](https://www.kaggle.com/code/rishabhbafnaiiitd/s6e11-minimal-essential-sota-pipeline?scriptVersionId=375776692)，以及已记录的 [goodpjw2008 V50](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373761556) 与 [daoviet V20](https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100?scriptVersionId=374878420) 方向。第三方贡献保持明确，本轮不能作为从零独立训练模型的成绩。

所有数值输入通过 SHA-256 固定。没有读取训练标签、凭据或隐藏测试标签，没有网络请求或自动提交。
