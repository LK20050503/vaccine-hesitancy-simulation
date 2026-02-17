# 农村地区疫苗犹豫信息的仿真研究：基于元胞自动机的分析
(Simulation of Vaccine Hesitancy in Rural Areas: A Cellular Automata Approach)

## 📌 项目简介 (Project Overview)
本项目采用元胞自动机 (Cellular Automata, CA) 方法构建农村地区疫苗犹豫信息传播的仿真模型。
研究重点在于探讨**关键节点**（如村卫生室、村医）的密度、空间分布策略及干预时机对疫苗犹豫信息传播和最终接种率的影响。

模型结合了**差序格局**理论，模拟了基于亲疏远近的信息传播特征，并引入了**信任度**作为调节干预效果的核心变量。

## 📂 项目结构 (Project Structure)

```
.
├── CODE/               # 仿真源代码 (Source Code)
│   ├── ca_model.py     # 元胞自动机核心模型定义 (Core Model)
│   ├── experiment1.py  # 实验1: 关键节点密度的影响
│   ├── experiment2.py  # 实验2: 空间分布策略的比较
│   ├── experiment3.py  # 实验3: 干预时机的影响
│   ├── experiment4.py  # 实验4: 模型稳健性检验 (Difference Weights vs Uniform)
│   ├── plot_utils.py   # 绘图工具 (Plotting Utils)
│   └── debug_check.py  # 调试脚本
├── base/               # 研究设计文档 (Research Design & Docs)
│   ├── 完整研究设计.md  # 详细的模型设计说明
│   └── ...
├── fronts/             # 字体文件 (Fonts for plotting)
│   ├── simhei.ttf      # 中文黑体
│   └── simsun.ttc      # 中文宋体
└── results/            # 实验结果输出目录 (Output Figures & Data)
    └── (生成的图表和数据汇总)
```

## 🚀 快速开始 (Getting Started)

### 1. 环境依赖 (Dependencies)
本项目基于 Python 开发，依赖以下库：
- numpy
- matplotlib
- scipy (可能需要)
- tqdm (可能需要)

安装建议：
```bash
pip install numpy matplotlib scipy tqdm
```

### 2. 运行实验 (Running Experiments)
所有实验脚本位于 `CODE/` 目录下。

**运行实验1 (关键节点密度影响):**
```bash
python CODE/experiment1.py
```

**运行实验2 (空间分布策略):**
```bash
python CODE/experiment2.py
```

以此类推。运行完成后，结果图表 (.png, .pdf) 和统计表格 (.md) 将自动保存到 `results/` 目录。

## 🧪 核心机制 (Core Mechanisms)

1.  **意见更新**: 基于邻居的影响和关键节点的干预。
2.  **信任度更新**: 信任受到已接种者的正面影响（建立）和强犹豫者的负面影响（侵蚀）。
3.  **接种行为**: 当意见值低且信任度高时，触发不可逆接种。
4.  **差序格局**: 邻居影响力随距离衰减 (权重 $w_1=1.0, w_2=0.5$)。

## 🤝 贡献与发布 (Contributing)
本项目由 **sdulk** 维护。
GitHub Email: `sdulk@foxmail`

---
*Created for the study of information diffusion dynamics in rural social networks.*
