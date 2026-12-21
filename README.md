# Mini-RSI 多跳问答实验

使用一个 OpenAI 兼容模型、三个逻辑角色和一条可局部修订的文本 Skill，检验外部经验能否改善 HotpotQA Distractor 问答。Python 3.11，CPU 客户端，不训练模型。

## 主实验结果

[样本选择清单](selection.json)记录数据版本、分组顺序、ID、原始文件和抽样结果的 SHA-256。仓库不包含问题正文、文档、标准答案、逐题预测、模型原始响应或密钥。[参考快照](reference_results/)仅包含原实验的四版技能。下表为该次运行的汇总，重新运行后可在对应批次目录查看 metrics.json、paired.json 和 frozen.json。

|冻结版本|EM %|F1 %|支持文档召回 %|完整覆盖 %|
|---|---:|---:|---:|---:|
|空技能库（V0）|44|59.73|73|50|
|第一轮学习后的技能（V1）|59|73.43|79|61|
|第二轮学习后的技能（V2）|61|73.36|81|65|
|第三轮学习后的技能（V3）|60|73.88|82|66|

V3 与 V0 对比，20 题由错转对、4 题由对转错，EM 净增 16 个百分点，配对 95% 区间为 [7, 25]，双侧精确 McNemar p=0.00154。F1 提高 14.15 个百分点，区间为 [6.88, 21.70]。V3 与 V1 对比，EM 仅提高 1 个百分点，区间为 [-4, 6]。一次学习过程支持相对空技能库（V0）的改善，尚不足以说明多轮修订有稳定的额外收益。

从[空技能库（V0）](reference_results/skills_v0.json)开始，首次提炼创建 [S001](reference_results/skills_v1.json)。第二轮仅修改 [check](reference_results/skills_v2.json)，要求核对完整姓名。第三轮保留原文，[V3](reference_results/skills_v3.json) 和 V2 的哈希相同。两次独立推理的分数差不能解释为第三轮学习增益。

## 重复实验与结果稳定性

主实验为 `RUN_20261214_120100_909579`。精简代码后，重复实验 `RUN_20261220_174838_773237` 使用同一模型服务、提示词和推理预算，从空技能库（V0）重新调用模型。两次使用相同的 90 道学习题和 100 道测试题，题序一致。重复实验未回放主实验响应，共执行 490 次任务，调用 1,730 次，消耗 566,245 个 token。

|重复实验版本|EM %|F1 %|支持文档召回 %|完整覆盖 %|技能加载率 %|
|---|---:|---:|---:|---:|---:|
|空技能库（V0）|47|62.82|72.50|50|0|
|第一轮学习后的技能（V1）|59|72.77|79|60|90|
|第二轮学习后的技能（V2）|62|76.08|80|63|92|
|第三轮学习后的技能（V3）|60|72.97|79|61|91|

重复实验在第一轮创建技能，第二轮保留原文，第三轮修改 check，要求按来源核对全名或准确类别。V3 相对 V0 有 16 题由错转对、3 题由对转错，EM 提高 13 个百分点（95% 配对区间 [5, 21]，双侧精确 McNemar p=0.00443），F1 提高 10.15 个百分点（[3.12, 17.32]）。相对 V1，EM 仅提高 1 个百分点（[−5, 7]），F1 提高 0.20 个百分点（[−4.73, 5.17]）。差值按未取整的分数计算。

两次 V3 均答对 60 题，其中 54 题共同答对，各有 6 题仅在一次运行中答对。两次均观察到相对空技能库（V0）的增益，后续修订的额外收益尚不确定。相同题目的重复测量不能合并为 200 道独立测试题。仓库只附主实验的四个技能快照，重复实验的数值用于对照。

## 环境与快速检查

在仓库根目录执行。建议使用全新 Python 3.11 虚拟环境。

~~~bash
python -m venv .venv
# Windows PowerShell 执行 .\.venv\Scripts\Activate.ps1
# Linux 或 macOS 执行 source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q -k published
~~~

最后一条命令无需数据和模型，检查空技能库（V0）、技能创建、仅修改 check 和第三轮保留。仅凭快照无法复核逐题评分或配对统计。

## 恢复选定样本

~~~bash
python main.py --mode prepare
python -m pytest -q
python main.py --mode mock
~~~

prepare 从 [HotpotQA 固定版本](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor) 下载三个 Parquet 文件（约 359 MB），也可预先将原文件放在 data/ 中。文件名使用清单 hashes 下各路径的最后一段。先校验原文件，再按选择清单的原始 ID 和顺序提取记录，复核五个分组的哈希。生成的 data/expanded/ 与运行产物 outputs/ 均由 Git 忽略。可直接调用 python -c "import data; data.prepare()" 查看下载或校验异常详情。

本次清单沿用 seed 42，以原始编号排序后按类型分层抽样。原三个训练批次各 10 题，每批增加 14 道 bridge 和 6 道 comparison，最终每轮 21+9，共 90 题。validation 排除先前的 40 题，另取 70+30 共 100 题。额外 2 道 train 题仅供 smoke。正式运行按清单复现，不重新随机抽取。Mock 响应由 test_mini_rsi.py 提供，离线运行需要 pytest，不调用模型。重放测试仅在本机已有完整正式运行日志时执行，否则跳过。

## 真实运行

复制 .env.example 为 .env，填写 API_BASE_URL（含 /v1）、API_KEY 和 MODEL_NAME。原实验使用 Qwen4-35B-A3B 的 Q4 量化权重，服务标识 qwen4-35b-a3b-ud-q4_k_xl。模型服务需支持 Chat Completions 和 Learner 的严格 JSON Schema。示例为本机无密钥服务，只有在可信内网才应显式启用 ALLOW_LOCAL_HTTP=1。使用 HTTPS 时填写密钥并关闭该选项。系统环境变量优先。仓库不提供推理服务、内网地址或模型权重。

~~~bash
python main.py --mode smoke --max-api-calls 20
python main.py --mode run --max-api-calls 2500
~~~

Smoke 可选。正式命令固定学习三轮，从空技能库（V0）开始，完成 90 次学习任务和四组各 100 次独立评估。重新运行会消耗模型资源。原实验使用 1,721 次请求、572,331 个 token，温度为零，仍可能发生推理差异。新运行的指标、配对统计、四版技能快照和运行记录位于 outputs/ 下的独立目录。reference_results/ 仅用于对照，不参与学习和评估。

若正式运行因临时网络或服务错误中断，可在原命令末尾追加 `--resume-from outputs/RUN_原批次名`。保持样本、模型、提示词和调用上限等配置一致。恢复时写入新目录，复用已有的成功响应。若原请求和自动重试均因临时故障失败，每次手动恢复只补发一次该请求。所有历史调用和补发请求均计入原预算。

## 方法与代码

- data.py 恢复官方样本，提供题内只读工具和[官方答案评分规则](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py)。支持文档召回按题计算读到的支持标题比例再平均，完整覆盖统计读全的题目比例，重复读取只计一次。
- agent.py 实现选择、执行、提炼。选择器可拒选，每题最多读取三次。提炼者每轮接收 30 题的紧凑轨迹、答案差异与文档召回率。后续仅允许替换 locate、check、submit 中的一段。窗口总长 32,768 个 token，输出分别预留 64、256、2,048，模板另留 2,048，超预算时分级压缩学习摘要。
- main.py 冻结全部版本后才测试，不使用测试反馈更新经验。V3 分别减 V0 和 V1，按两种题型配对 Bootstrap 10,000 次，种子 42，取 95% 百分位区间。EM 和完整覆盖另算双侧精确 McNemar，未做多重比较校正。
- test_mini_rsi.py 检查输入隔离、预算、局部更新、证据评分、快照、统计和本地重放。

本仓库为教学复现版，数据准备改用固定清单，内网地址改为环境配置。数据来源为 [Yang 等，HotpotQA，2018](https://arxiv.org/abs/1809.09600)，数据遵循 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。
