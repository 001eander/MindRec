MIND-small 第一题 baseline 交接包（2026-12-08）

从这里开始
这版包含实际训练结果。先读 FIRST_QUESTION_FINDINGS.txt，再看 runs/full384/validation_results.csv。
旧版 protocol_notes_before_training.txt 是历史方案记录，不代表当前完成状态。
原始 ZIP 不随包复制；同学需准备 MINDsmall_train.zip 和老师的 final-project-2026-data.zip。
交接 ZIP 是本地文件，不是网盘地址；请在电脑上取出 ZIP 后通过你自己的网盘/聊天/仓库发送。
本次没有替你上传、发布或联系同学。

一条命令复现（Windows / macOS / Linux，Python 3.13，先进入本包目录）
python -m pip install -r requirements.txt
python run_baseline.py --train "你的路径/MINDsmall_train.zip" --aux "你的路径/final-project-2026-data.zip" --out "runs/my_reproduction"
输出目录使用新名字，防止覆盖已完成运行。脚本读取 ZIP，不必手动解压。
Windows PowerShell 如需日志：在命令末尾加 > my_run.log 2>&1。
单独验证已交付权重与分数：
python verify_and_finalize.py --out "runs/full384" --train "你的路径/MINDsmall_train.zip" --aux "你的路径/final-project-2026-data.zip"
测试：python -m unittest discover -s . -p "test_*.py"
重新核验全部 development：
python audit_and_split.py --train "你的路径/MINDsmall_train.zip" --aux "你的路径/final-project-2026-data.zip" --out "audit_recheck"

训练、特征和损失
sample_split.csv 用 source=train、split=development 选记录，按 source+impression_id 对应原始行为。
11/9--11/12 训练，11/13 验证；11/14 的候选标签在训练入口中于解析前丢弃。
MINDsmall_dev.zip 不作为训练命令参数，从未在训练/分析/验证中打开，E1/E2 标签未用。
audit_and_split.py 会输出整个 development 的总体核验统计，包括较晚段计数；这不属于模型评价。
主模型 [e,h*e,z]，e=384维给定单位新闻向量；h=每次展示提供的历史新闻平均后单位化，空历史为零。
z=训练类别词表 one-hot（含 UNKNOWN 回退）+log1p(标题空白分词数)。不使用候选原始位置、发布时间、用户ID参数。
内容模型 [e,z] 不含个性化辅助特征。历史不会通过训练期间其他点击自动扩充。
每列标准化的均值和标准差来自训练候选行；常量列 scale=1；验证只 transform。
未知类别列在训练全零，系数受正则化保持为零；UNKNOWN 回退不表示已学得未知类别规律。
训练目标：mean BCE + lambda/2 * sum(nonintercept coefficients squared)。无负采样，无类别重加权。
候选记录等权，候选较多的展示贡献较大；评价对展示等权，二者目标存在区别。
L-BFGS-B 优化完整数据目标，批内矩阵乘法；不是随机小批量 SGD。
float32 特征与乘法，float64 目标归约/优化器状态；训练矩阵放入磁盘 memmap 缓存。
网格 lambda=1e-6,...,1；按验证 nDCG@10 选。gtol=1e-5，最终梯度无穷范数<=3e-5才进入候选。
热度基线=(训练点击数+100*训练全局CTR)/(训练曝光数+100)，新新闻回退训练全局CTR。
热度只作独立参照，不进入学习模型的训练特征，避免自身标签泄露。

评价与分数文件
runs/full384/validation_results.csv：四模型整体指标与最终 lambda。
validation_predictions.csv.gz：249408条验证候选，含source/impression_id/user_id/news_id/label、分层字段和四个score列。
Ridge 的 score 是 logit，热度 score 是 CTR，cosine score 是相似度；各自只在一次展示内部排序，不跨模型比较数值大小。
impression_metrics.csv：每个模型每次展示的 AUC、MRR、nDCG@5/10，用来配对比较。
stratified_metrics.csv、stratified_paired_intervals.csv：见过/未见过、历史长度及交叉分层。
paired_intervals.csv：主模型分别减去三个参照的配对bootstrap区间。
MRR=展示中所有点击候选倒数名次的平均，再对展示平均；不是只看第一个点击。
AUC同分半分；单类别展示不计AUC；无正例不计MRR/nDCG，并需报告排除数。本次验证没有上述异常展示。
MRR/nDCG同分用seed+source:impression_id+news_id哈希打破，不使用原列表顺序或标签。
tie_seed_sensitivity.csv 检查热度/余弦在三个同分种子下的变化。
Bootstrap 2000次，95% percentile；同一次重采样直接计算模型差值。
按读者聚类重采样保留其全部展示，仍估计展示加权均值。
重要：验证集既调参又报告分数，区间是探索性/条件性结果，不包含选择偏差或模型训练不确定性。
11/14仍需在方法冻结后独立检验；时间外推检验也不是“保证无偏”的证明。

模型产物
ridge_content.npz、ridge_interaction.npz：coef、intercept、mean、scale、lambda_、categories、feature_names、dimension、history_k。
ridge_*_feature_names.json：列名；ridge_*_tuning.csv：每个lambda的目标值、梯度、收敛、用时、验证指标。
popularity.npz：news_ids、exposures、clicks、global_ctr、tau；cosine_config.npz：历史配置。
run_info.json：Python/库版本、数据哈希、线程数、运行时间、进程峰值工作集；包含memmap驻留页，不等同于整个机器峰值。
verification_results.json：重载模型重算预测、由落盘预测重算四指标的检查结果。
reproduction_check.json：修复Windows内存记录接口后完整复跑，与首次训练数值的比较。
训练先完成后，第一次收尾因Windows ctypes句柄类型报错；已修复并完整复跑，未修改实验网格或按分数改模型。

第二题接口（未在本次运行第二题实验）
python run_baseline.py --train "..." --aux "..." --out "runs/pca64_last5" --pca-dim 64 --history-k 5
省略 --history-k 为完整历史；省略 --pca-dim 为原始384维。
history[-5:] 取文件列表右端的5条，先截取再处理缺失，不从更早项补齐；测试确认截取方向。
官方说明历史按时间排列，但文件没有逐条点击时间戳，无法独立核验每个用户的时间方向。
本实现按作业“末5条”解释为右端5条；没有把官方某个iterator的截取代码当作时间方向证据。
PCA只拟合当前训练展示的候选/完整历史中出现过的去重新闻；验证专属新闻不参与拟合。
先以同一训练均值和PCA基投影所有候选与历史新闻，逐新闻L2单位化；再聚合历史并单位化，最后在d维空间逐元素相乘。
这不同于直接投影已单位化的原始历史均值；非线性归一化的顺序已明确固定。z保持原定义。
建议d=32/64/128/256/384，保留PCA384对照以区分中心化/旋转/归一化与降维的作用。
protocol.json与runs/full384/preregistered_expectations.json保存了第二题训练前的预期、UTC时间和协议哈希。
本地时间/哈希是审计记录，不冒充第三方时间戳或不存在的git提交。第二题结果尚未计算。
原假设允许被第一题结果修正，但任何新预期都应另存版本与时间，不覆盖原记录。

第三题接口（未在本次运行第三题实验）
python run_baseline.py --train "..." --aux "..." --out "runs/seed20261208_frac15" --fraction .15 --subset-seed 20261208
同seed下15%包含于35%包含于100%；按展示抽样，保留整次展示全部候选。
子集大小floor(f*N)，至少1条；19321条训练展示对应2898、6762、19321条。
problem3_nested_subsets.csv.gz 给出种子20261208/20261209/20261210的三组嵌套划分。
每次调用重新拟合当前子集的PCA、类别词表、标准化、热度与模型，并在固定验证集重新选lambda。
seen-user按实际保留的训练子集重算；如另需原训练集口径，可由audit清单联结并分别命名。
三种子只生成了划分，尚未训练九组模型；不要把接口或清单当作第三题完成结果。

内容分析和失败案例
runs/full384/analysis/：类别/子类别表、标题长度及类别内比较、相似度统计、三张PNG图。
validation_cases.csv按交互相对内容模型nDCG@10最差/最好各5次展示选择，提供全部候选标题、标签、分数和历史类别摘要。
它们是透明规则选择的示例，不是典型样本，也不能证明读者的真实动机。
FIRST_QUESTION_FINDINGS.txt提供中文发现、局限、第二题替代解释；没有伪造论文复现或最终测试结果。

参考和使用工具声明
官方数据字段/历史说明：https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md
多点击MRR参考：https://microsoft-recommenders.readthedocs.io/en/latest/_modules/recommenders/models/deeprec/deeprec_utils.html
本项目使用Python、NumPy、SciPy、pandas、Matplotlib；方案与实现由Codex辅助生成，并运行测试和数据核验。
组员应理解和复核代码，按课程要求注明资料与工具。
最终正文限20页，末尾附全部代码。本包code_appendix.txt为可复制代码汇总；是否计入页数应遵循老师口径。
cache/和原始数据不打包。原始数据路径只作配置，组员无需使用作者机器的C盘路径。
