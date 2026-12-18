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

## 按报告章节复查

| 报告内容 | 代码入口 |
| --- | --- |
| 第 2 章　人脸轨迹统计与分组五折划分 | [subgroups.py](subgroups.py) 的 `track_table` 统计轨迹数。[engine.py](src/engine.py) 的 `check` 和 `split` 检查来源组划分并确定各折用途。 |
| 第 3 章　分类模型与融合方法 | [engine.py](src/engine.py) 的 `classic` 和 `Neural` 实现分类模型，`combine` 和 `choose_rules` 实现融合与规则选择。[extra.py](extra.py) 检查晚融合的改判边界。 |
| 第 4.1 节　输入组合与人脸轨迹缺失 | [engine.py](src/engine.py) 的 `summarize` 汇总各输入组合的得分。[subgroups.py](subgroups.py) 的 `changes` 可单独统计未检出有效人脸轨迹的视频。 |
| 第 4.2 节　网络容量与学习率 | [engine.py](src/engine.py) 的 `Neural.network` 构建 AF、WideAF 和 GAF，`Neural.run` 负责选参和重新训练。[extra.py](extra.py) 检查参数量及初始预测。 |
| 第 4.3 节　三种融合方法的改判情况 | [engine.py](src/engine.py) 的 `summarize` 以 AF 为参照，统计预测类别变化、纠正的误判和新增的错误。 |
| 第 5.1–5.3 节　逐类结果、分类间隔与条件融合 | [engine.py](src/engine.py) 的 `summarize` 汇总逐类指标与混淆矩阵。[subgroups.py](subgroups.py) 的 `net_by_gap` 比较不同间隔组的收益。[diagnostics.py](diagnostics.py) 的 `compare` 在每折选取相同数量的视频，比较 Margin 与 Confidence 的预测。 |
| 第 5.4 节　概率预测质量与平滑对照 | [engine.py](src/engine.py) 的 `prob_stats` 计算 NLL、Brier 分数和 ECE。[diagnostics.py](diagnostics.py) 的 `compare` 按预测正误拆分损失差。[probability.py](probability.py) 的 `alternatives` 和 `paired_intervals` 实现概率调整与配对区间估计。 |

运行 `python subgroups.py` 执行补充分析的合成检查。changes 和 net_by_gap 接受已按同一视频顺序对齐的折外概率，维度为种子 × 视频 × 类别。前者传入未检出有效轨迹的布尔掩码即可计算各次改对和改错数。后者对每套权重分别按其双模态概率分组，同一来源组的各条视频和各次种子重复共用抽样权重。输入必须是独立于该折拟合过程的留出预测。历史权重只用于复核分组结果，不参加主实验的阈值选择。
