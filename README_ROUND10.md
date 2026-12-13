# Round 10：公开高分参考上的中间区间收缩

> 历史轮次说明。运行与输入准备见仓库首页。文中提到的实验结果材料包、预测与验证附件保存在原实验记录中。

2026-11-30，用户已确认 Round 9 的 `w1.00` 得分为 **0.95777**。当天公开榜单快照显示该提交排第 220，第 60 名的显示分数为 **0.95801**，第 50 名为 **0.95806**。排名会变化；0.95800 本身不保证进入前 60。

本轮采用新的公开预测参考。Areeb Ali 的 V34 Notebook 默认文件保留了其已评分的 V32 获胜结果，来源声明得分 **0.95799**。下载文件的 SHA-256 为 `f161437d63aec7acbcbd87556bc8d6018cbb99456530b64b84fdd0411cf974ff`，与来源锁定的获胜文件一致，且已用两个更早的数值参考独立复现。**0.95799 是来源成绩；本轮两个新参数的分数仍待用户提交确认。**

## 提交文件

- 优先试 `outputs/round10/final/submission_round10_middle_s032.zip`：收缩系数从来源的 0.16 提高到 **0.32**。
- 备选 `outputs/round10/final/submission_round10_middle_s064.zip`：系数 **0.64**，用于考察更强的同方向调整。

每个 ZIP 包含一份 CSV 和 SHA-256 校验文件。解压后上传 CSV。两份候选均为 299,984 行，列名为 `id,is_fraud`，按照官方样例 ID 顺序保存。

## 实现方法

以公开 `n32_exact.csv` 为锚点，将分数不高于 0.105 的 **31,498** 行冻结在排名底部。仅对其余 **268,486** 行计算锚点与 `n30_lm20.csv` 的 logit 排名差，在绝对差的第 98.5 百分位截断，并按来源公开的中间区间权重曲线收缩差异。固定截断值为 `0.07719767696877214`。

本轮仅改变预先确定的两个系数。冻结区域的成员、内部顺序、完整弱序和其位于所有活跃行之前的关系均保持。导出时统一转换为 `average_rank/(N+1)`，概率数值会重新编码，AUC 所需的排序和相同分值关系保持不变。

该步骤使用第三方公开预测，具有来源中的模型融合、排序和低风险规则贡献；不能作为本项目独立训练出的模型成绩。新候选没有对应的完整 OOF，未声明新 CV 或 Public 得分。没有访问账号密钥、训练或测试隐藏标签，也没有自动提交。

## 来源与复现

- [Areeb Ali：The Small Rank Shift That Hit 0.95799，V34](https://www.kaggle.com/code/areebbb/s6e11-the-small-rank-shift-that-hit-0-95799?scriptVersionId=375927806)：默认获胜预测与两个数值参考。
- [Rishabh Bafna：Minimal Essential SOTA Pipeline，V7](https://www.kaggle.com/code/rishabhbafnaiiitd/s6e11-minimal-essential-sota-pipeline?scriptVersionId=375776692)：`n32_exact.csv` 的原始 0.95798 参考，包含上游模型和规则贡献。
- 完整来源链、文件指纹和来源成绩区分见 `outputs/round10/references/research/round10_public_method_notes.json`。

依赖 Python、NumPy、pandas、SciPy。将官方比赛 `sample_submission.csv` 放入 `data/` 后，在材料包解压目录执行：

```bash
python scripts/build_round10.py
python scripts/package_round10.py --check
```

构建仅需要三份随包附带的数值参考和官方样例，不需要训练数据、旧轮次预测、模型权重或网络。独立审核使用 pandas 排名，构建使用 SciPy 排名；核对来源 0.16 公式、两份新参数的完整排序、冻结前缀、CSV 行数、空值、ID、SHA、ZIP CRC 和解压字节。正式材料包会实际解压到临时目录并重建，两份 CSV 的字节 SHA 必须与交付文件一致。

材料包仅包含白名单中的本项目代码、说明、精简证据和公开数值参考，不包含第三方完整 Notebook 源码、RPC 源码 blob、大型预测池或官方原始数据。
