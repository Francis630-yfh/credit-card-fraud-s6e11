# 第六轮提交与复现材料

> 历史轮次说明。运行与输入准备见仓库首页。文中提到的实验结果材料包、预测与验证附件保存在原实验记录中。

下载 `outputs/round6/final/submission_round6.zip`，完整解压后上传其中的 `submission_round6.csv` 到 Kaggle。不要直接上传 ZIP，也不要复制网页预览里的部分行。主文件 alpha=1.28；`submission_round6_alpha078.zip` 是 alpha=0.78 的备选。

本轮使用第三方公开预测和已发表的排名延伸公式。来源 Notebook 的官方 **bestPublicScore=0.95758**；这是来源最佳成绩，不能记作本文件的实测成绩。当前本轮 Public、CV、排名均未取得；没有自动提交。主文件与 daoviet v20 输出的全部排名和并列关系一致。

两个最终 CSV 均为 299,984 行，ID 顺序匹配样例，无空值，ASCII/CRLF、15位小数。主文件 7,799,597 字节，SHA-256 `65fe5db529749db97937fe1dafb798f23d4e8b75b506f403553b437811fbaae3`；备选 SHA-256 `224080745b48bb16cbe0eb4705aad23e92d3d41cb3d0a4a79f2aa32d44a8cc75`。ZIP 已做 CRC 和解压内容校验，详细证据见 `final/validation.json`、`recipe.json`、`result.json`。

## 来源与公式

数值输入 AG/AC 来自 [goodpjw2008 v50](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373761556)。复现方法来自 [daoviet v20](https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100?scriptVersionId=374878420)，并保留 wenimohamed、areebbb、malyshevdanil 等上游署名。

```text
AG SHA256  5a2c6e7bacb74249d4c1ffce8f17195e2ba7f767cc898eeb54776863b6969f6a
AC SHA256  f3acc736909177529f34d3d314d0077d1eb0f31d392cdf2a0132fb4c377bd484
U(v) = (average_rank(v)-0.5)/N
L(v) = logit(U(v))
gap = L(AG)-L(AC)
cap = quantile(abs(gap[非zone行]), 0.99)
score = L(AG)+alpha*clip(gap,-cap,cap)
pred = U(U(score)-2*zone_mask)
```

本次 cap=0.28407398725844896，采用来源公开的四个区域，共 16,730 个测试行；定义见 recipe。固定复现 alpha=1.28 和0.78，没有搜索新系数。最终按 `average_rank/(N+1)` 导出，保持排名及并列关系，改变概率标度。完整方法没有配对 OOF；Public 驱动的系数与区域不构成独立 CV 证据。

## 本地重建

将本人已取得的比赛 `test.csv`、`sample_submission.csv` 放入 `data/`，安装 numpy、pandas、scipy，在项目根目录运行：

```bash
python scripts/build_round6.py
python scripts/package_round6.py
```

材料包保留 AG/AC 和 daoviet 的数值 CSV、自己编写的脚本、来源元数据与校验记录；不含原始比赛数据、模型、大型预测池或上游完整 Notebook/提取源码。上游 Notebook 的精确许可证未从可读元数据核实，不声明为已核实 Apache2。[kabartay 的区域辅助方法](https://github.com/kabartay/playground-series-s6e11/blob/7e7e6be6a4c9d82e51b32d3dbe2f73a0d1a6ce9b/src/zones.py)用于 `src/fraud_rank_v6.py`；代码版权声明及 `outputs/round6/rank_experiments/kabartay_LICENSE` 一并保留。

打包脚本会将白名单 ZIP 解压至临时目录，仅链接已有 test/sample 数据，在不含上游源码和大型池的环境重跑 build，并核对两个最终 CSV 的字节 SHA。验收结果见 `outputs/round6/package_rebuild_validation.json`。

原自行训练的前三至五轮材料保持原样。本轮不能冒称全部自行训练，课程自训过程仍引用原材料。重建或重新打包不会替你提交比赛。
