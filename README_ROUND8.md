# 第八轮：在 0.95763、73 名的实测基线上尝试两个新方向

> 历史轮次说明。运行与输入准备见仓库首页。文中提到的实验结果材料包、预测与验证附件保存在原实验记录中。

用户反馈第七轮 A（alpha=1.65）和 B（alpha=2.05）均为 Public **0.95763**，当时排名 **73**。本轮保留这两份实测基线，准备两个固定候选；新候选尚未提交，没有新 Public 或完整链路 CV 分数，不能保证进入前 50。

提交文件见 `outputs/round8/final/`：先尝试 `submission_round8_rate_orth050.zip` 主候选，再根据实际结果决定是否尝试 `submission_round8_tail_plus.zip`。解压各自的小 ZIP 后，上传其中的 CSV。每份有 299,984 行，ID 与官方样例顺序一致，无空值；附有 SHA-256，ZIP 已检查 CRC 和解压后的原始字节。

## 两个固定实验

统一定义 `U(v)=(average_rank(v)-0.5)/N`、`L(v)=logit(U(v))`，`Zr(v)=U(U(v)-2*zone_mask)`。沿用原四个低风险区域，最终把这些区域置底，同时保留区域内的排序。

主候选使用作者公开固定的排名到风险曲线，以及 AG 的逐行方向。按 `T1=Zr(rate(U(AC))+1.0*direction_AG)` 形成一个与现有全局 alpha 不同的方向，再相对 A 提取裁剪残差，去掉其与 A→B 方向的线性重合部分，只添加一半：

```text
r = L(T1)-L(A)
d = L(B)-L(A)
cap = quantile(abs(r[非 zone 行]), 0.99)
r_clip = clip(r, -cap, cap)
beta = dot(r_clip[非 zone 行], d[非 zone 行]) / dot(d[非 zone 行], d[非 zone 行])
orth = r_clip-beta*d
main = Zr(L(A)+0.50*orth)
```

第二候选保留 AG/AC 原有 q=0.99 裁剪，主体 alpha=1.85；在 A 的最高 20% 排名区域内，把 alpha 平滑增加，最多增加 0.30。它用于检验高分尾部是否仍受益于较强外推。两个方向均按事先固定的参数输出，没有根据未知测试标签或虚构 CV 选优。

## 来源与边界

- AG/AC 和固定的风险曲线、逐行方向来自 [goodpjw2008 的公开方法](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373761556) 与 [固定输入数据集](https://www.kaggle.com/datasets/goodpjw2008/s6e11-board-model-pinned-inputs)，逐文件 SHA 固定。
- 原高分外推路线来自 [daoviet v20](https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100?scriptVersionId=374878420)。保留上游 wenimohamed、areebbb、malyshevdanil 等贡献者署名。
- 区域辅助代码来自 [kabartay](https://github.com/kabartay/playground-series-s6e11/blob/7e7e6be6a4c9d82e51b32d3dbe2f73a0d1a6ce9b/src/zones.py)，MIT 声明随包保留。

AG 的上游方向曾使用 244 份已评分文件离线拟合。作者未发布完整评分表和拟合器；固定数组可以精确重建 AG 的已公开动作，不能据此声称复现了作者的评分预测器。软风险分析仅是同源敏感性分析，不能视为 Public 预测、独立验证或实际分数。

材料使用第三方公开数值预测，并明确署名；本轮不是重新训练模型或新增随机种子。完整高分链路缺少配对 OOF，公共榜反馈指导的探索也不能证明私榜表现。公开 Notebook 的具体许可证未从可读元数据核实，材料不附带其完整 Notebook、提取源码或包含源码的 RPC blob。

## 复现与验收

安装 numpy、pandas、scipy。将本人取得的官方 `test.csv`、`sample_submission.csv` 放入 `data/`，在项目根目录执行：

```bash
python scripts/build_round8.py
python scripts/package_round8.py
```

材料只包含自写脚本、必要的公开数值 CSV/NPY、实测反馈、来源说明、候选文件和校验记录，不含比赛原始数据、训练模型、200 MB 大预测池或上游完整源码。打包时实际解包到临时目录，仅链接官方 test/sample，重新执行 builder，核对两份候选 CSV 的字节 SHA 完全一致。独立审计另外重写排名与区域表达式，核对 AG、A/B 和两份候选的完整排序及并列关系。

验收结果见 `outputs/round8/independent_audit.json`、`outputs/round8/package_rebuild_validation.json`，来源分析见 `outputs/round8/diagnostics/board_model_audit.json`。
