# 本轮公开方法来源

第三轮数字特征与GLM残差提升的思路参考了GitHub作者 **kabartay** 的公开项目：

- 仓库：https://github.com/kabartay/playground-series-s6e11
- 研究时固定版本：`7e7e6be6a4c9d82e51b32d3dbe2f73a0d1a6ce9b`
- 上游代码许可：MIT，原许可全文保存在 `outputs/round3/references/kabartay_s6e11/LICENSE`。
- 所下载源码及文档的SHA256记录在同目录 `source_manifest.json`。

本项目据此实现训练分区内的数字取值词典、分位数联合键、内部交叉拟合目标编码、GLM及浅层残差树，使用用户提供的官方比赛数据重新训练。没有下载、使用或融合其他选手的OOF、测试预测、模型权重，也没有使用原始外部数据集。参考项目报告的分数不作为本项目实测结果。

`src/fraud_digit.py` 与 `src/fraud_digit_boost.py` 是本项目的实现；与上游不同，取值词典、分位数边界及频次只从对应训练分区拟合。研究副本仅作为来源留档，不自动执行其中脚本。

## 第四轮：尺度数字键和共享词元后验

- 作者：Rafael Augusto Belo Silva；仓库：https://github.com/rafaelbsdev/kaggle-slayer
- 研究版本：`4fe70b24866500b40b3633aaa23abbb3d621d49e`，MIT许可全文及源码哈希位于 `outputs/round4/references/slayer_source/` 和 `slayer_source_manifest.json`。
- `src/fraud_encoding_v4.py` 的尺度数字键、跨字段小数/词元后验参考其 `number_keys`、`_SharedTokens`。本地实现使用训练分区词典和内部交叉拟合，未复用其预测、权重或任何选手的测试结果。
- GPT-2分词词表来自 https://huggingface.co/openai-community/gpt2/resolve/main/tokenizer.json ，仅作数字字符串分组，不加载神经模型权重。词表、SHA256、来源和OpenAI GPT-2官方MIT许可保存在 `outputs/round4/references/gpt2_tokenizer/`。
- RealMLP比较使用 `pytabkit==1.8.0` 的官方独立实现（https://pytabkit.readthedocs.io/en/stable/pytabkit.models.realmlp.html），CPU预算配置，不等同于原Lightning版默认配置或完整调参。模型从官方训练数据重新训练；中断的PBLD尝试不计作完成候选。

本轮来源调研中的其他选手分数均为来源自报或网页索引，未计作本项目成绩，未作为新文件的预期线上成绩。
