# 第九轮：沿已实测改善的同一个方向增加强度

> 历史轮次说明。运行与输入准备见仓库首页。文中提到的实验结果材料包、预测与验证附件保存在原实验记录中。

用户反馈第八轮 `rate_orth050` 的 Public 为 **0.95771**，相比此前 A/B 的 **0.95763** 提高 **0.00008**；`tail_plus` 为 **0.95760**。2026 年 11 月 28 日北京时间 14:26 的[官方公开榜](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard)快照确认 本项目参赛队 **第 49 名**，已进入前 50；排名会随后续提交变化。本轮继续沿用已得到正反馈的正交残差方向，准备权重 **1.00** 与 **1.50** 两份固定候选。两份新文件尚未提交，没有新的 Public 或完整链路 CV 分数。

先尝试 `outputs/round9/final/submission_round9_rate_w100.zip`（权重 1.00），再根据真实提交结果决定是否使用 `submission_round9_rate_w150.zip`（权重 1.50）。解压后上传其中的 CSV。提高权重会改变更多样本对的排序，过去一次正向改善不能证明后续仍然单调提升；已实测 0.95771 的文件保留作为基线。

## 完整公式

统一定义 `U(v)=(average_rank(v)-0.5)/N`、`L(v)=logit(U(v))`，`Zr(v)=U(U(v)-2*zone_mask)`。四个低风险区域与第八轮一致。

```text
q = L(AC)
qc = clip(q, curve_x_min, curve_x_max)
prior = expit(PCHIP(curve_x, curve_y)(qc)+0.5*(q-qc))
T1 = Zr(prior+direction_AG)
a = L(A165)
d = L(B205)-a
r = L(T1)-a
cap = quantile(abs(r[非 zone 行]), 0.99)
r_clip = clip(r, -cap, cap)
beta = dot(r_clip[非 zone 行], d[非 zone 行]) / dot(d[非 zone 行], d[非 zone 行])
orth = r_clip-beta*d
prediction = Zr(a+w*orth)
```

本轮分别取 `w=1.00` 和 `w=1.50`，而已实测的第八轮文件为 `w=0.50`。每次都从 AG/AC、A/B 和原始固定数组重建同一个未经最终排名变换的 `orth`；不能把已导出的第八轮排名文件直接乘倍数，当作相同的外推。

最终按 average_rank/(N+1) 输出 15 位小数，保留完整排名与并列关系。每份 CSV 都有 299,984 行，ID 与官方样例顺序一致，无空值，并附有 SHA-256 和 ZIP CRC 校验。

## 来源与方法边界

- AG/AC、固定的风险曲线和逐行方向来自 [goodpjw2008 v50](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373761556) 与 [固定输入数据集](https://www.kaggle.com/datasets/goodpjw2008/s6e11-board-model-pinned-inputs)。
- 原高分外推路线来自 [daoviet v20](https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100?scriptVersionId=374878420)，保留上游 wenimohamed、areebbb、malyshevdanil 等贡献者署名。
- 区域辅助代码来自 [kabartay](https://github.com/kabartay/playground-series-s6e11/blob/7e7e6be6a4c9d82e51b32d3dbe2f73a0d1a6ce9b/src/zones.py)，MIT 声明随包保留。

本轮使用第三方公开数值预测，计算是确定性的，不涉及重新训练或新增随机种子。上游 AG 使用公共榜反馈拟合方向，完整的 244 文件评分表和离线拟合器未公开。不能把参数延伸包装成独立 CV 提升或预测必然涨分，也没有私榜表现结论。材料不附带许可证未核实的上游完整 Notebook、提取源码或包含源码的 RPC blob。

## 离线复现

安装 numpy、pandas、scipy。将本人取得的官方 `test.csv`、`sample_submission.csv` 放入 `data/`，在项目根目录运行：

```bash
python scripts/build_round9.py
python scripts/package_round9.py
```

材料仅保留自写脚本、必要的公开数值 CSV/NPY、已实测第八轮基线、反馈、候选和审计记录，不含原始比赛数据、训练模型、大预测池或上游完整源码。打包时实际解包到临时目录，仅链接官方 test/sample，再执行 builder，核对两份新 CSV 的字节 SHA 完全一致。

独立审计重写排名与区域表达式，检查 AG、A/B、`w=0.50` 已实测基线以及两个新候选的完整排序与并列关系。记录见 `outputs/round9/independent_audit.json`、`outputs/round9/package_rebuild_validation.json`、`outputs/round9/package_validation.json`。
