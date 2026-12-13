# 第四轮：以0.95131线上成绩为基准的继续优化

> 历史轮次说明。运行与输入准备见仓库首页。文中提到的实验结果材料包、预测与验证附件保存在原实验记录中。

用户在2026-11-28报告第三轮Public为 **0.95131**，当时第 **1213** 名；记录为 `outputs/round3/public_result.json`。名次是该次用户反馈时的快照。本轮目标是探索接近0.956的方法。目标值不代表已经达到的成绩，新版Public必须由用户提交后确认。

本轮已实际完成17个候选比较、冻结配方与12次新拟合。最终五折OOF为 **0.9510066239786283**，旧版相同五折为 **0.9508418023400966**，差值 **+0.00016482163853170917**，五个验证折均小幅为正。AP从0.53300256提高到0.53391516，Log Loss从0.04413747降到0.04408083。该增益很小，不宣称统计显著；**尚未达到0.956，新Public未知**。新CSV只是值得进一步提交检验的候选，不保证线上提升。

已导出 `submission_round4.csv` 共299,984行、7,799,597字节；较小ZIP为2,989,764字节，CRC与解压字节已验证。CSV SHA256为 `28f01f61d93a397f7ed2f036d4c969b435307bd238060d7920f9aa168943b025`。下载后解压ZIP，上传其中CSV。

本轮实际比较XGBoost/CatBoost的GLM offset、层级编码、数字片段、尺度前缀、类别交互、跨字段共享小数/词元后验，以及残差MLP、低秩交互、排序损失和官方RealMLP的CPU预算配置。失败候选也保留，不把“更复杂”当作“更优”。RealMLP的结果只适用于本轮表示和预算配置，不能据此否定该算法所有设置。

## 验证方法

全部开发候选复用相同447,974行fit和111,994行selection，ID指纹为 `b87755cf05baeb7aeb596ecd9999481e2a85205d1094dd46e59a273519c9c2de`。这部分数据已被反复选型，属于开发诊断。原版固定等权融合在此AUC为0.9464421633。候选与有限固定融合的完整指标、对齐与哈希记录在 `outputs/round4/development_comparison.json`；不要将该开发分数与五折OOF或Public直接比较。

开发筛选完毕后又比较七个固定子集融合（含三个已比较组合），记录见 `outputs/round4/ensemble_selection.json`。冻结配方为50%旧anchor、25%尺度编码LightGBM800轮、25%CatBoost深度2/3200轮，开发AUC为0.9466121321。随后写入 `outputs/round4/final_recipe.json`，冻结组件、权重、树轮数、输入/源码哈希，再运行和第三轮相同的五折StratifiedKFold(seed42)。新旧OOF能逐行、逐折比较；权重不根据新OOF调整。新OOF仍为选型后诊断，不是新的独立测试。全量refit只预测官方无标签test，不进入OOF。

所有词典、分位边界和频次仅在当前fit学习；所有标签编码在fit内部交叉拟合。训练残差树使用交叉拟合的训练缓存，禁止把使用全fit标签映射的 `transform_features(train)` 冒充训练缓存。GLM offset在预测时只加一次。ID和目标标签不作为输入。

## 文件和复现

最终结果、逐折增益、组件指标及是否改善旧OOF以 `outputs/round4/round4_result.json` 为准。目标0.956是否达到需区分本地指标和真实Public；没有新Public时保留空值。`chosen_for_submission`仅表示本地OOF优于旧版，不是线上保证。

最终文件为 `outputs/round4/submission_round4.csv`；较小的 `submission_round4_safe.zip` 只包含该CSV及SHA256。下载ZIP后解压，把CSV上传Kaggle。不要把OOF、selection/test单组件预测、报告或整个源码包作为提交。CSV采用ASCII、CRLF、固定15位小数，落盘后重读核对299,984个样例ID顺序、无空值、有限概率、范围和排序，并核对ZIP CRC及解压字节一致。全部检查保存在 `outputs/round4/validation.json`。

课程草稿为 `outputs/round4/fraud_round4_report_draft.docx`，身份、本人心得、最新平台排名和截图需本人据实补充。源码与实测材料包为 `outputs/round4/fraud_round4_results.zip`，不含官方原始数据、模型权重、大型神经缓存和旧ZIP。来源代码、许可和词表随包保留。

解压材料包后进入 `source/`，安装 `python -m pip install -r requirements-round4.txt`，将官方train/test/sample_submission三张CSV放到data目录。已有预测可直接重新聚合，无需训练：

```bash
python scripts/aggregate_round4.py
python scripts/package_round4.py
```

重训先将 `outputs/round4/cv/` 移到备份位置，再执行：

```bash
python scripts/run_round4_final.py --workers 3 --n-jobs 8
python scripts/aggregate_round4.py
python scripts/package_round4.py
```

只复用recipe哈希匹配且文件完整的已完成拟合。普通机器降低workers/n-jobs；64核服务器可使用6个并行8线程任务。新配方不能覆盖已冻结的配方和结果。第三轮reference的OOF与提交随包保留；若需从零重建reference，使用 `scripts/run_round3_final.py` 和第三轮冻结配方，再核对指纹。

重跑开发候选使用 `scripts/optimize_encoding_v4.py`、`scripts/optimize_digit_boost.py --output-root outputs/round4/experiments`、`scripts/optimize_offset_v4.py`，参数记录在各候选metrics.json。开发选型不属于复现最终方案的必需步骤。神经失败候选另需torch、xgboost比较需xgboost-cpu，官方独立RealMLP来自pytabkit1.8.0（本机以`--no-deps`安装，只加载numpy/torch独立子包）。

方法与来源边界见 `THIRD_PARTY_NOTICES.md` 和 `outputs/round4/references/research_notes.json`。使用用户提供的官方训练/测试数据重新训练，没有借用其他选手预测、模型权重或测试标签。GPT-2仅用于分词词表，不是生成模型训练或预测。
