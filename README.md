# 短视频情绪识别中的多模态互补性与融合方法研究

当声音和表情已经能帮助判断人物情绪时，加入完整画面有时会纠正误判，也会把原来正确的判断改错。本项目在同一组留出视频上追踪这些变化，考察能否根据双模态模型前两类的概率差，选择适合采用三模态预测的视频。

**当前六章报告对应 [course 目录](course/)。** [复查指南](course/README.md) 按章节列出实现和输入格式。合成检查可在 CPU 上运行，使用 Python 3.13 和独立虚拟环境，从仓库根目录执行以下命令。

```sh
cd course
python -m pip install -r requirements.txt
python test.py
python extra.py
python diagnostics.py
python probability.py
python subgroups.py
```

[分类与融合](course/src/engine.py) 在来源组隔离的五折中完成折内选参和留出预测。[预测转移分析](course/diagnostics.py) 与 [子组统计](course/subgroups.py) 分别检查改判得失和不同分类间隔下的收益。[概率对照](course/probability.py) 检查保留首选类别时对概率分布的调整。

公开材料只提供独立课程实现、依赖和合成检查。复现实测分数需要获得授权的语料和冻结特征。根目录的 emotion、tests 与 requirements.txt 属于早期版本，其[原说明](https://github.com/kyx111666/multimodal-emotion-course/blob/20b7cbdf4ad3baa38391e834755899a815d76ec6/README.md)单独保留。
