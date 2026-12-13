# Round 12：延长实测有效的 rate 残差方向

> 历史轮次说明。运行与输入准备见仓库首页。文中提到的实验结果材料包、预测与验证附件保存在原实验记录中。

用户报告 Round 11 的 `rate_residual050` 取得 **0.95801、第 70 名**。这是本轮使用的已测基准；排名为反馈时的快照。本轮继续考察同一个有效方向，固定生成两份新系数，目标是向前 50 名推进，实际成绩仍需提交确认。

同轮 `agreement035` 用户实测为 **0.95799**，因此本轮仅沿 rate 残差方向扩展。

## 提交顺序

1. 优先试 `outputs/round12/final/submission_round12_rate_residual075.zip`，残差权重 **0.75**。
2. 备选 `outputs/round12/final/submission_round12_rate_residual100.zip`，残差权重 **1.00**。

解压后上传 CSV。两份均为 299,984 行，列名为 `id,is_fraud`，按官方样例 ID 顺序保存。单份 ZIP 另含 SHA-256 文件，方便核对下载是否完整。

## 固定公式

使用已实测为 0.95799 的 `s032` 作为基础，在活跃行内计算早期有效增量：

```text
U(x) = (average_rank(x) - 0.5) / length(x)
step = logit(U(rate_w100)) - logit(U(rate_w050))
plateau = logit(U(s064)) - logit(U(s032))
clipped = clip(step, ±quantile(abs(step), 0.985))
beta = dot(clipped, plateau) / dot(plateau, plateau)
residual = clipped - beta * plateau
raw = logit(U(s032)) + weight * residual
```

所有向量和点积仅在活跃行上计算。截断值、残差、投影及基准保持相同，只把已经实测的 `weight=0.50` 扩展到 `0.75` 和 `1.00`。没有重新混入完整较弱旧模型，没有更改风险规则，也没有加入一致性门控。

**0.75 和 1.00 均指原始 `s032` 上同一残差的总权重。**

`n32_exact.csv` 分数不高于 0.105 的 **31,498 行**继续作为冻结底部前缀，其成员、内部顺序与完整弱序保持。活跃行重新排序后偏移到前缀之后。导出采用 `average_rank/(N+1)`，固定 15 位小数；概率尺度重新编码，排序和相同分值关系保持。

这是一条确定性的数值修正，没有随机种子。更大权重可能涨分、持平或降分；几何位移与旧 Public 增益不能证明新的权重更优。本轮两份新 Public/CV 均未测。

## 复现与校验

材料包仅保留本轮推理需要的 **6 份输入 CSV**、本项目代码、说明、反馈、结果和 SHA 清单。不需要训练数据、OOF、校准模型、旧大型预测池或网络。

依赖 Python、NumPy、pandas、SciPy。将比赛官方 `sample_submission.csv` 放入 `data/`，在解压目录执行：

```bash
python scripts/build_round12.py
python scripts/package_round12.py --check
```

独立审核使用 pandas 排名和 Python CSV 格式化，与构建中的 SciPy 排名及 pandas 导出交叉检查。首先完整回放已实测的 0.50 版本并核对其 CSV 字节 SHA，再核对两份新公式、冻结前缀、样例 ID、空值、数值范围、CRLF、ZIP CRC、解压字节和所有 SHA。

材料包已实际解压到临时目录，仅补入官方样例并完成重建，两份 CSV 的字节 SHA 与交付文件完全一致。

## 来源

当前基础预测含第三方公开模型融合与低风险规则贡献，来源包括 [Areeb V34](https://www.kaggle.com/code/areebbb/s6e11-the-small-rank-shift-that-hit-0-95799?scriptVersionId=375927806)、[Rishabh V7](https://www.kaggle.com/code/rishabhbafnaiiitd/s6e11-minimal-essential-sota-pipeline?scriptVersionId=375776692)，以及此前记录的 [goodpjw2008 V50](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373761556) 与 [daoviet V20](https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100?scriptVersionId=374878420) 方向。本轮记录这些来源贡献，不能作为从零独立训练的模型成绩。

完整高分参考缺少匹配的 OOF，无法给新候选提供可信的完整链路本地 CV。旧文件和本轮输入均用 SHA-256 固定；来源代码、RPC blob、账号配置和官方原始数据不在材料包内。本轮没有自动登录、读取凭据或提交。
