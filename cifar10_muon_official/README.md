# CIFAR-10 官方 PyTorch Muon 实验

训练调用 torch.optim.SGD、torch.optim.AdamW 和 torch.optim.Muon。三组卷积均以相同的二维叶参数存储权重，前向通过 PyTorch parametrization 恢复卷积核形状。Muon 只作用于卷积核；AdamW 对照与 Muon 组对其他参数使用相同的固定辅助学习率。权重衰减为零，Muon 使用 match_rms_adamw、Nesterov、0.95 动量和 5 步迭代。

PyTorch 2.9.1 / torchvision 0.24.1 的 cu126 是服务器上的候选组合，安装在独立环境。请先确认官方 Muon 能在 GTX 1080 Ti 上执行一次卷积核更新；驱动、wheel 与 BF16 运算均可能影响运行。

```bash
conda create -n muon_official python=3.12 -y
conda activate muon_official
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
export CUDA_VISIBLE_DEVICES=0
python train.py probe
```

probe 成功后运行以下命令。已有数据可在每条训练命令上加 --data 指向同一数据目录。

```bash
python train.py smoke --download --workers 0
python train.py pilot
python train.py tune --epochs 30
python train.py final --epochs 30
python summary.py
```

汇总需要 NumPy 和 Matplotlib。结果写进 runs_official，含配对种子、版本、验证曲线与末轮测试结果。

使用仓库附带的正式训练记录重新绘制图表：

```bash
python -m pip install numpy matplotlib
python summary.py
python plot_loss.py
```
