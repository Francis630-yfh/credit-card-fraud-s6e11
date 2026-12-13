# 信用卡交易欺诈识别

本项目记录 Kaggle Playground Series S6E11 信用卡欺诈识别任务的 14 轮实验。第 1–5 轮在官方有标签数据上训练和比较模型。第 6–14 轮使用已注明出处的公开预测，重建固定的排序融合、规则与残差变换。第 11 轮还包含公开组件的校准实现。比赛数据与任务说明见 [Kaggle 竞赛页](https://www.kaggle.com/competitions/playground-series-s6e11)。

## 公开榜成绩

截图记录的 ROC-AUC 为 **0.95812**，排名 **第 83 名**。

![FuhanYu 的 Kaggle 公开榜排名截图](assets/public-leaderboard.png)

## 轮次与代码

| 轮次 | 实验内容 | 代码入口 | 实验记录 |
| --- | --- | --- | --- |
| 1 | 原始与衍生特征基线，选择浅层 LightGBM | [run_server.py](scripts/run_server.py)、[Notebook](credit_card_fraud_s6e11.ipynb) | [首轮运行说明](#运行首轮) |
| 2 | EBM 主效应和交互，三折训练与全量重训 | [cross_validate_optimization.py](scripts/cross_validate_optimization.py)、[aggregate_optimization.py](scripts/aggregate_optimization.py) | [轮次说明](README_OPTIMIZATION.md)、[配方](outputs/optimization/final_recipe.json) |
| 3 | 数字结构目标编码、GLM 和浅层残差树 | [run_round3_final.py](scripts/run_round3_final.py)、[cross_validate_round3.py](scripts/cross_validate_round3.py) | [轮次说明](README_ROUND3.md)、[配方](outputs/round3/final_recipe.json) |
| 4 | 尺度编码、GLM offset 与冻结的三组件融合 | [run_round4_final.py](scripts/run_round4_final.py)、[cross_validate_round4.py](scripts/cross_validate_round4.py) | [轮次说明](README_ROUND4.md)、[配方](outputs/round4/final_recipe.json) |
| 5 | 多袋编码、字符网络、邻近频率和表格神经网络的开发集比较 | [分析](scripts/analyze_round5.py)、[多袋编码](scripts/optimize_bagged_v5.py)、[字符网络](scripts/optimize_char_v5.py)、[邻近频率](scripts/optimize_neighbor_v5.py)、[神经网络](scripts/optimize_neural_v5.py) | [轮次说明](README_ROUND5.md) |
| 6 | 重建 AG/AC 公开预测的排序外推和低风险区处理 | [build_round6.py](scripts/build_round6.py) | [轮次说明](README_ROUND6.md)、[配方](outputs/round6/final/recipe.json) |
| 7 | 固定 α 值的排序外推 | [build_round7_continuations.py](scripts/build_round7_continuations.py)、[prepare_round7.py](scripts/prepare_round7.py) | [轮次说明](README_ROUND7.md)、[配方](outputs/round7/final/recipe.json) |
| 8 | 正交 rate 残差和尾部方向 | [build_round8.py](scripts/build_round8.py) | [轮次说明](README_ROUND8.md)、[配方](outputs/round8/final/recipe.json) |
| 9 | 固定原始 rate 残差并调整权重 | [build_round9.py](scripts/build_round9.py) | [轮次说明](README_ROUND9.md)、[配方](outputs/round9/final/recipe.json) |
| 10 | 公开高分排序基准与中段收缩 | [build_round10.py](scripts/build_round10.py) | [轮次说明](README_ROUND10.md)、[配方](outputs/round10/final/recipe.json) |
| 11 | 一致性门控与 rate 残差融合 | [fit_round11_calibration.py](scripts/fit_round11_calibration.py)、[build_round11.py](scripts/build_round11.py) | [轮次说明](README_ROUND11.md)、[配方](outputs/round11/final/recipe.json) |
| 12 | rate 残差权重 0.75 与 1.00 | [build_round12.py](scripts/build_round12.py) | [轮次说明](README_ROUND12.md)、[配方](outputs/round12/final/recipe.json) |
| 13 | rate 残差权重 1.50 与 2.00 | [build_round13.py](scripts/build_round13.py) | [轮次说明](README_ROUND13.md)、[配方](outputs/round13/final/recipe.json) |
| 14 | rate 残差权重 3.00 与 4.00 | [build_round14.py](scripts/build_round14.py) | [轮次说明](README_ROUND14.md)、[配方](outputs/round14/final/recipe.json) |

`src/` 包含特征、模型、校准、融合和导出模块。`scripts/` 还收录开发集比较、训练、汇总与校验脚本。`outputs/` 中已跟踪的文件主要是冻结参数、汇总指标和第三方署名。历史轮次说明中的输入、验证文件和打包结果指向对应轮次的原始实验材料。

## 运行首轮

从 Kaggle 获取比赛文件后，将 `train.csv`、`test.csv` 和 `sample_submission.csv` 放到仓库根目录下的 `data/`。服务器训练记录使用 Python 3.13。以下命令训练原始特征的浅层 LightGBM 候选，再拟合选定方案并导出判分文件。需要重做首轮候选比较时，可按同一入口添加其他模型和参数。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/run_server.py compare --model lightgbm --candidate shallow_raw \
  --model-params '{"num_leaves":7,"max_depth":3,"learning_rate":0.03,"n_estimators":1800,"min_child_samples":120,"reg_lambda":10,"colsample_bytree":1,"subsample":1}'
python scripts/run_server.py finalize --n-jobs 8 --folds 3
```

第 2–4 轮的依赖版本分别见 `requirements-optimization.txt`、`requirements-round3.txt` 和 `requirements-round4.txt`。训练和聚合按轮次顺序运行，后续聚合阶段会读取此前生成的 OOF、结果指标或提交文件。第 4 轮冻结配方还校验第 3 轮参考工件与 GPT-2 分词词表的 SHA-256。词表来源见 [第三方说明](THIRD_PARTY_NOTICES.md)。第 5 轮各训练分支的可选依赖包含 `pytabkit` 和 `torch`，具体设置见 [第五轮说明](README_ROUND5.md)。

第 6–14 轮需要各配方和脚本所列的公开预测输入及前轮工件。按其中的相对路径放入适用版本的输入，再运行对应的 `build_round*.py`。例如，第 6 轮只需 `data/` 中的 `test.csv` 和 `sample_submission.csv` 与配方所列的三个公开预测 CSV。脚本核对输入指纹、ID 顺序和输出格式。完整训练与排序重建依赖各轮对应的数值文件，这些输入需按比赛规则和来源许可取得。

## 评价与来源

ROC-AUC 为主要指标，Average Precision 与 Log Loss 用于补充分析。开发集、OOF 和 Kaggle 公开榜反映不同的评估范围。仓库中的候选表汇总的是开发集比较。第 5 轮为诊断实验，第 6 轮起的公开排序后处理需要对应提交反馈才能获得该文件的线上实测成绩。

上游仓库、公开 Notebook 版本与适用的著作权声明见 [第三方说明](THIRD_PARTY_NOTICES.md)、[第五轮说明](THIRD_PARTY_NOTICES_ROUND5.md) 和各轮配方。比赛数据、逐条预测、模型权重和个人报告均保留在各自的本地材料中。
