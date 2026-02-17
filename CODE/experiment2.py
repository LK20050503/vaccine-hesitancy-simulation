"""
实验2: 关键节点空间分布策略的比较
考察不同分布策略对干预效果的影响

自变量: 空间分布策略
  - 随机分布: 25个节点随机放置
  - 聚集分布: 25个节点集中在中心15×15区域内随机放置
  - 均匀分布: 5×5网格等距放置

控制变量: 25个关键节点, 其他参数基准值
Monte Carlo: 30次/组

输出: 图4 (时间序列对比), 图5 (空间热力图对比), 表2
"""

import sys
import os
import time
import numpy as np
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ca_model import run_monte_carlo, aggregate_time_series, aggregate_final_metrics
from plot_utils import (
    setup_style, get_font_properties, save_figure,
    plot_time_series_comparison, plot_spatial_heatmap,
    COLORS, OPINION_CMAP, TRUST_CMAP, RESULTS_DIR,
)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run_experiment2():
    print("=" * 60)
    print("实验2: 关键节点空间分布策略的比较")
    print("=" * 60)

    dist_configs = [
        {'label': '随机分布', 'distribution': 'random',    'color': COLORS['blue_dark']},
        {'label': '聚集分布', 'distribution': 'clustered', 'color': COLORS['coral']},
        {'label': '均匀分布', 'distribution': 'uniform',   'color': COLORS['gold']},
    ]

    all_results = {}
    all_agg_ts = {}
    all_agg_final = {}

    start_time = time.time()

    for config in dist_configs:
        label = config['label']
        dist = config['distribution']
        print(f"\n--- {label} (distribution={dist}) ---")

        results = run_monte_carlo(
            n_runs=30,
            num_keys=25,
            distribution=dist,
            t_activation=0,
            t_max=500,
            use_differential_weights=True,
            base_seed=42,
            record_spatial_at=[0, 100, 250, 500],
            verbose=True,
        )

        agg_ts = aggregate_time_series(results)
        agg_final = aggregate_final_metrics(results)

        all_results[label] = results
        all_agg_ts[label] = agg_ts
        all_agg_final[label] = agg_final

        print(f"  最终犹豫率: {agg_final['hr_mean']:.4f} ± {agg_final['hr_std']:.4f}")
        print(f"  最终接种率: {agg_final['vr_mean']:.4f} ± {agg_final['vr_std']:.4f}")
        print(f"  最终信任度: {agg_final['trust_mean']:.4f} ± {agg_final['trust_std']:.4f}")
        print(f"  Moran's I:  {agg_final['morans_mean']:.4f} ± {agg_final['morans_std']:.4f}")

    elapsed = time.time() - start_time
    print(f"\n仿真完成, 总耗时: {elapsed:.1f}秒")

    # ============================
    # 绘图
    # ============================
    print("\n开始绘图...")

    labels = [c['label'] for c in dist_configs]
    colors = [c['color'] for c in dist_configs]
    agg_list = [all_agg_ts[l] for l in labels]

    # ----- 图4: 时间序列对比 -----
    print("\n绘制图4...")
    plot_time_series_comparison(
        agg_data_list=agg_list,
        labels=labels,
        colors=colors,
        filename='图4 不同空间分布策略下的时间序列变化',
    )

    # ----- 图5: 空间热力图对比 (3种策略的t=500意见值和接种状态) -----
    print("\n绘制图5...")
    setup_style()
    fp = get_font_properties()

    fig5, axes5 = plt.subplots(2, 3, figsize=(18, 11))

    for col_idx, config in enumerate(dist_configs):
        label = config['label']
        snapshot = all_results[label][0]['spatial_snapshots'][500]
        opinion_grid = snapshot[0]
        trust_grid = snapshot[1]

        # 上行: 意见值
        plot_spatial_heatmap(
            opinion_grid,
            title=f'{label} - 意见值分布',
            cmap=OPINION_CMAP, vmin=0, vmax=1,
            colorbar_label='意见值',
            ax=axes5[0, col_idx],
        )

        # 下行: 信任度
        plot_spatial_heatmap(
            trust_grid,
            title=f'{label} - 信任度分布',
            cmap=TRUST_CMAP, vmin=0, vmax=1,
            colorbar_label='信任度',
            ax=axes5[1, col_idx],
        )

    plt.tight_layout()
    save_figure(fig5, '图5 不同空间分布策略的稳态空间分布对比')

    # ----- 表2 -----
    print("\n生成表2...")
    generate_table2(dist_configs, all_agg_final)

    print("\n实验2全部完成!")
    return all_results, all_agg_ts, all_agg_final


def generate_table2(dist_configs, all_agg_final):
    table_path = os.path.join(RESULTS_DIR, '表2 各分布策略描述性统计汇总.md')
    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(table_path, 'w', encoding='utf-8') as f:
        f.write("# 表2 各分布策略描述性统计汇总\n\n")
        f.write("| 分布策略 | 最终犹豫率 | 最终接种率 | 未接种者平均信任度 | Moran's I | 稳态时间 |\n")
        f.write("|----------|-----------|-----------|------------------|-----------|----------|\n")

        for config in dist_configs:
            label = config['label']
            agg = all_agg_final[label]

            steady_str = (
                f"{agg['steady_mean']:.1f}±{agg['steady_std']:.1f} ({agg['steady_count']}/30)"
                if not np.isnan(agg['steady_mean'])
                else "未达稳态"
            )

            f.write(
                f"| {label} | "
                f"{agg['hr_mean']:.4f}±{agg['hr_std']:.4f} | "
                f"{agg['vr_mean']:.4f}±{agg['vr_std']:.4f} | "
                f"{agg['trust_mean']:.4f}±{agg['trust_std']:.4f} | "
                f"{agg['morans_mean']:.4f}±{agg['morans_std']:.4f} | "
                f"{steady_str} |\n"
            )

        f.write("\n*注: 均值±标准差, 基于30次Monte Carlo模拟, 25个关键节点*\n")
        f.write(f"*模型参数: α=0.05, β=0.03, ε=0.002, μ+=0.005, μ-=0.05*\n")

    print(f"  表格已保存: {table_path}")


if __name__ == '__main__':
    run_experiment2()
