# 第五轮诊断材料

> 历史轮次说明。运行与输入准备见仓库首页。文中提到的实验结果材料包、预测与验证附件保存在原实验记录中。

状态：`diagnostic_non_submission`。没有生成或推荐第五轮新提交CSV。

最近用户反馈的第四轮Public为 **0.95137**；第三轮为0.95131，仅提高0.00006。目标0.956尚未达到。第五轮没有新Public或排名。

第三轮旧排名1213是2026-11-28用户反馈快照，不属于第四轮成绩或第五轮。

开发fit/selection为447974/111994行，selection含1870个欺诈样本。第四轮固定开发anchor AUC为0.946612132128。本快照包含10个完成候选、90个预设单体/融合case。

当前最佳开发case：`anchor+0.1*char_standalone:probability`，AUC=0.946750211769，ΔAUC=0.00013808；配对95%区间[-0.00003793, 0.00031409]。区间只作重复选型后的诊断，未校正选择偏差，不能视为独立验证或平台收益。

文档：`outputs/round5/fraud_round5_report_draft.docx`（课程七部分；宋体12磅正文、英文Times New Roman、14磅加粗标题）。完整比较及输入指纹见`development_comparison.json`和CSV。

## 复算当前诊断

在项目根目录运行：

```bash
PYTHONPATH=/tmp/fraud-competition-deps python scripts/analyze_round5.py
python scripts/report_round5.py
```

也可使用安装了requirements中依赖的普通Python环境，省略临时依赖路径。两个命令只读取保存的开发预测及元数据，不训练，也不读取旧outer/OOF预测。分析脚本只比较固定候选权重0.1/0.25/0.5/0.75与概率/logit两个空间；重新运行相同输入不增加独立试验。

复算需要各Round5候选的metrics.json和selection_predictions.csv，以及Round3的digit_boost_m20/digit_boost_multismooth、Round4的lgb_enc_scalecv3/cat_offset_d2_long同名文件。scripts/analyze_round4.py是严格对齐辅助模块，也需保留。

## 结果解释与复现限制

RealMLP采用原始数值与整数/小数类别嵌入，并非旧版弱TE网络；配置8成员、最多3轮。PBLD分支在pytabkit中覆盖激活为linear，传入plr_act_name=gelu不代表实际启用GELU。两个RealMLP弱候选预测是真实训练产物，但原权重因joblib序列化失败未保存；dill修复另有小样本验证。材料保留metrics中的重训命令及失败说明。

字符offset候选内部选择0轮时最终退化为GLM，不能当作字符残差成功增益。原始字符独立网络完整训练与checkpoint重载核验见char_review.json及character_checkpoint_validation.json。

材料包不含原始比赛数据、模型权重、大型日志、候选test_predictions.csv或任何新提交文件。输入数据由用户按比赛规则自行取得。完整重训依赖另外安装官方训练库和用户数据；诊断包只保证保存预测层面的复算，不声称包含所有训练中间状态。

外部来源见THIRD_PARTY_NOTICES_ROUND5.md及references/research_notes.json。无LICENSE的上游字符源码不打包，仅保留URL、SHA-256和机制说明；本项目实现独立编写。未下载或使用他人预测或模型权重。

报告数据快照UTC：2026-11-28T03:47:24.747160+00:00。后续新增候选后须顺序重跑分析、报告及打包，避免新旧快照混用。
