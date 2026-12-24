# 五次 Newton–Schulz Muon 的 CPU 仿真

在 Python 3.11 或更新环境运行。

```bash
python -m pip install -r requirements.txt
python 01_quadratic/quadratic.py
python 02_spectral/spectral.py
python 03_tail/tail.py
```

三项实验分别在脚本所在目录的 results/ 生成结果。重跑会覆盖各自的同名文件。

- 01_quadratic：整数迭代次数 1、3、5 均使用原始 Muon 的五次多项式系数 (3.4445, −4.7750, 2.0315)。固定步长实验沿用旧版的候选网格和种子，对各变体重新调步长。理论预算扫描固定内层 5 步，使用 η = h/√T。
- 02_spectral：记录固定矩阵 diag(9,1,0.1) 的 0–5 步奇异值。另附三次和五次多项式的单步及五步映射对照，可用于报告原理部分。
- CPU 版本使用确定性全梯度、普通矩阵动量与无 epsilon 的 Frobenius 归一化，零动量返回零。与原始 Muon 对齐的是五次多项式系数和主配置的内层 5 步。训练框架的 Nesterov 混合、权重衰减和形状缩放分别由实际应用设置决定。
- 03_tail：长尾关联记忆实验比较高频与低频项的学习表现，Muon 对照采用精确 SVD 极因子。

图 9.6.3 的版式参考《动手学深度学习》第 9.6 节
https://zh.d2l.ai/chapter_optimization/muon.html
本项目从公式重新计算曲线，绘制经典三次与原作者五次多项式，不含 Polar Express。
