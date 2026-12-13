# 第五轮方法来源与实现

本轮仍使用用户提供的比赛 train.csv、test.csv 重新训练。未使用其他参赛者的预测、模型权重或测试标签。公开项目中的分数均为作者自报，不计作本项目实测成绩。前几轮来源见 THIRD_PARTY_NOTICES.md。

- RealMLP：使用 pytabkit 1.8.0 原版 NNAlgInterface，pytabkit 采用 Apache-2.0；参数参考 kabartay 的 MIT 项目 https://github.com/kabartay/playground-series-s6e11 的 jobs/r12c.txt、jobs/r12d.txt。配置中的 plr_act_name 不代表实际激活，pytabkit 默认 pbld 路径会覆盖为 linear。此前第四轮 CPU 独立简化版不能代表本轮原版模型的结论。
- TabM：调用 pytabkit 随包提供的官方 Model 核心，模型来源 https://github.com/yandex-research/tabm 。本项目独立实现内层停止、训练分区预处理、每成员独立小批量及全 fit 重训流程；依赖源码的许可见 https://github.com/yandex-research/tabm/blob/main/LICENSE 。材料包不内嵌该依赖源码。
- 邻近频率：参考 Jace E. Roman 的 MIT 项目 https://github.com/z5rcnws7bz-eng/reading-the-generators-handwriting-machine-learning-research-JaceE.Roman ，src/feats3.py。42 个邻频、间距及比率特征在每个训练边界内重新拟合；改写和匹配检查见 src/fraud_neighbor_v5.py 与实验 validation.json。原 LICENSE 和 NOTICE.md 随材料包保留。
- 数值字符网络：研究参考 https://github.com/akmalkhaniub/kaggle-playground-s6e11-fraud 的字符卷积与字段注意力机制。该研究快照没有 LICENSE；src/fraud_char_v5.py 为独立编写的实现，架构、尺寸和训练流程不同。诊断材料包不包含该上游仓库缓存源码，也不包含其预测或权重；只保留来源 URL、源码哈希和研究说明。
- 多袋目标编码：src/fraud_bagged_v5.py 是本项目的交叉拟合编码实验。训练行在每个编码袋中均不使用自己的标签；没有通过验证标签拟合编码。

所有预处理、目标编码、停止轮数及融合比较的边界以各实验 metrics.json 与本轮比较脚本为准。本轮复用开发分区多次比较，因此开发分数与置信区间仅用于诊断，不是独立测试结论。
