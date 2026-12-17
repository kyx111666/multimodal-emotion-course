# 短视频情绪识别中的多模态互补性与融合方法研究

本课程项目考察全局画面何时能补充声音和表情。代码从冻结特征出发，比较七种输入组合，并通过逐条配对的折外预测，检验按双模态分类间隔选择三模态输出的效果。

## 快速复查

使用 Python 3.13 和独立虚拟环境，在本 README 所在目录执行以下命令。

```sh
python -m pip install -r requirements.txt
python test.py
python extra.py
python diagnostics.py
python probability.py
python subgroups.py
```

五项检查均可使用 CPU。第一项随机生成七类数据，执行五折拟合、内层选择、预测汇总与断点恢复。第二项改变留出标签，核对选参和预测是否保持一致，检查实际网络尺寸、初始化和临界间隔。第三项验证分组损失分解与事后配平对照。后两项检查概率调整和子组统计，具体方法见下文。合成测试只用于验证流程。

## 比较方法

按已知来源组划分五折。每次留出一折，将其循环下一折用作内层验证折，另三折用于拟合，选定配置后用四折重拟合。主实验神经分类头训练 30 轮，批量大小为 128。条件融合先在训练侧选择阈值，再按留出视频的双模态预测决定是否采用三模态输出。两套输出均已离线计算，采用率只描述输出选择。

## 实现索引

- src/engine.py 的 check 与 split 检查组隔离和折成员。mock 在 test.py 中展示数据格式。y、source、group、fold 均为一维整数数组。g、a、f 依次为全局画面、音频和人脸特征，形状为样本数 × 位置数 × 特征维数，后缀 m 和 t 分别表示有效位与时间。
- classic 与 Neural.run 负责线性分类、神经网络训练和选参。choose_rules 和 combine 只使用固定配置的预测构造晚融合与条件融合。
- summarize 与 interval 汇总折外预测并在折内按来源组配对重采样。合成流程使用较小的网络和计算预算。正式模式校验项目的特征维度、类别及组划分，需要授权数据和相应计算环境。

本目录不包含课题组数据、冻结特征、模型参数、逐条预测或实测结果。可复核算法与验证逻辑，无法仅靠合成样本复现报告中的实测分数。

## 概率融合的事后对照

运行 `python probability.py` 检查阈值边界与配对抽样。每个外折将固定配置下的 AF、GAF、G 概率及该折内层选定的阈值传给 alternatives，返回原条件融合、均匀平滑、全局概率融合及保留组掩码。按原索引合并后分别评分。将每条视频的负对数损失差在各训练种子间取均值，再用 paired_intervals 按折内来源组重采样。该分析不参与原方法选参。

## 六章报告复查指南

| 报告内容 | 可复查入口 |
| --- | --- |
| 第 2 章的来源与轨迹统计、来源组五折 | `subgroups.py` 的 track_table 与 `src/engine.py` 的 check、split |
| 第 3 章的神经分类头与融合规则 | `src/engine.py` 的 Neural、combine、choose_rules |
| 第 4 章的线性对照、容量匹配、缺失轨迹子组 | `src/engine.py` 的 classic、Neural.network 及 `subgroups.py` 的 changes |
| 第 5 章的改判、间隔分组、条件融合 | `diagnostics.py`、`subgroups.py` 和 `src/engine.py` 的 summarize |
| 第 6 章与附录的辅助比较及概率平滑 | `probability.py`、`extra.py` 和 `diagnostics.py` |

运行 `python subgroups.py` 执行补充分析的合成检查。changes 和 net_by_gap 接受已按同一视频顺序对齐的折外概率，维度为种子 × 视频 × 类别。前者传入未检出有效轨迹的布尔掩码即可计算各次改对和改错数。后者对每套权重分别按其双模态概率分组，同一来源组的各条视频和各次种子重复共用抽样权重。输入必须是独立于该折拟合过程的留出预测。历史权重只用于复核分组结果，不参加主实验的阈值选择。
