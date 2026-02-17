"""
实验3: 干预时机的影响
考察关键节点激活时间对干预效果的影响, 以及是否存在"时间窗口"效应

自变量: 关键节点激活时间 t_activation
  - 立即介入: t=0
  - 早期介入: t=50
  - 中期介入: t=100
  - 晚期介入: t=200

控制变量: 25个关键节点, 随机分布, 其他参数基准值
Monte Carlo: 30次/组

输出: 图6 (时间序列对比), 图7 (时机vs最终指标), 表3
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


def run_experiment3():
    print("=" * 60)
    print("实验3: 干预时机的影响")
    print("=" * 60)

    timing_configs = [
        {'label': '立即介入 (t=0)',   't_act': 0,   'color': COLORS['blue_dark']},
        {'label': '早期介入 (t=50)',  't_act': 50,  'color': COLORS['teal']},
        {'label': '中期介入 (t=100)', 't_act': 100, 'color': COLORS['gold']},
        {'label': '晚期介入 (t=200)', 't_act': 200, 'color': COLORS['coral']},
    ]

    all_results = {}
    all_agg_ts = {}
    all_agg_final = {}

    start_time = time.time()

    for config in timing_configs:
        label = config['label']
        t_act = config['t_act']
        print(f"\n--- {label} ---")

        results = run_monte_carlo(
            n_runs=30,
            num_keys=25,
            distribution='random',
            t_activation=t_act,
            t_max=500,
            use_differential_weights=True,
            base_seed=42,
            record_spatial_at=[0, 250, 500],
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

    labels = [c['label'] for c in timing_configs]
    colors = [c['color'] for c in timing_configs]
    agg_list = [all_agg_ts[l] for l in labels]

    # ----- 图6: 时间序列对比 -----
    print("\n绘制图6...")
    plot_time_series_comparison(
        agg_data_list=agg_list,
        labels=labels,
        colors=colors,
        filename='图6 不同干预时机下的时间序列变化',
    )

    # ----- 图7: 干预时机 vs 最终指标 (误差棒图) -----
    print("\n绘制图7...")
    setup_style()
    fp = get_font_properties()

    t_acts = [c['t_act'] for c in timing_configs]
    hr_means = [all_agg_final[c['label']]['hr_mean'] for c in timing_configs]
    hr_stds = [all_agg_final[c['label']]['hr_std'] for c in timing_configs]
    vr_means = [all_agg_final[c['label']]['vr_mean'] for c in timing_configs]
    vr_stds = [all_agg_final[c['label']]['vr_std'] for c in timing_configs]
    trust_means = [all_agg_final[c['label']]['trust_mean'] for c in timing_configs]
    trust_stds = [all_agg_final[c['label']]['trust_std'] for c in timing_configs]

    fig7, axes7 = plt.subplots(1, 3, figsize=(15, 5))

    # 犹豫率
    ax = axes7[0]
    ax.errorbar(t_acts, hr_means, yerr=hr_stds, fmt='o-',
                color=COLORS['coral'], capsize=5, capthick=1.5,
                linewidth=2.0, markersize=8, elinewidth=1.5)
    ax.set_xlabel('干预激活时间 (步)', fontproperties=fp, fontsize=12)
    ax.set_ylabel('最终疫苗犹豫率', fontproperties=fp, fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(t_acts)

    # 接种率
    ax = axes7[1]
    ax.errorbar(t_acts, vr_means, yerr=vr_stds, fmt='s-',
                color=COLORS['blue_dark'], capsize=5, capthick=1.5,
                linewidth=2.0, markersize=8, elinewidth=1.5)
    ax.set_xlabel('干预激活时间 (步)', fontproperties=fp, fontsize=12)
    ax.set_ylabel('最终接种率', fontproperties=fp, fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(t_acts)

    # 信任度
    ax = axes7[2]
    ax.errorbar(t_acts, trust_means, yerr=trust_stds, fmt='D-',
                color=COLORS['teal'], capsize=5, capthick=1.5,
                linewidth=2.0, markersize=8, elinewidth=1.5)
    ax.set_xlabel('干预激活时间 (步)', fontproperties=fp, fontsize=12)
    ax.set_ylabel('最终未接种者平均信任度', fontproperties=fp, fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(t_acts)

    plt.tight_layout()
    save_figure(fig7, '图7 干预时机与最终指标的关系')

    # ----- 表3 -----
    print("\n生成表3...")
    generate_table3(timing_configs, all_agg_final)

    print("\n实验3全部完成!")
    return all_results, all_agg_ts, all_agg_final


def generate_table3(timing_configs, all_agg_final):
    table_path = os.path.join(RESULTS_DIR, '表3 各干预时机描述性统计汇总.md')
    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(table_path, 'w', encoding='utf-8') as f:
        f.write("# 表3 各干预时机描述性统计汇总\n\n")
        f.write("| 干预时机 | 激活时间 | 最终犹豫率 | 最终接种率 | 未接种者平均信任度 | Moran's I | 稳态时间 |\n")
        f.write("|----------|---------|-----------|-----------|------------------|-----------|----------|\n")

        for config in timing_configs:
            label = config['label']
            t_act = config['t_act']
            agg = all_agg_final[label]

            steady_str = (
                f"{agg['steady_mean']:.1f}±{agg['steady_std']:.1f} ({agg['steady_count']}/30)"
                if not np.isnan(agg['steady_mean'])
                else "未达稳态"
            )

            f.write(
                f"| {label} | t={t_act} | "
                f"{agg['hr_mean']:.4f}±{agg['hr_std']:.4f} | "
                f"{agg['vr_mean']:.4f}±{agg['vr_std']:.4f} | "
                f"{agg['trust_mean']:.4f}±{agg['trust_std']:.4f} | "
                f"{agg['morans_mean']:.4f}±{agg['morans_std']:.4f} | "
                f"{steady_str} |\n"
            )

        f.write("\n*注: 均值±标准差, 基于30次Monte Carlo模拟, 25个关键节点, 随机分布*\n")
        f.write(f"*模型参数: α=0.05, β=0.03, ε=0.002, μ+=0.005, μ-=0.05*\n")

    print(f"  表格已保存: {table_path}")


if __name__ == '__main__':
    run_experiment3()
