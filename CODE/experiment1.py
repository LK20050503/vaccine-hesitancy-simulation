"""
实验1: 关键节点密度的影响
考察关键节点数量与干预效果之间的关系, 以及是否存在边际效益递减的特征

自变量: 关键节点占总人口比例 ρ_key
  - 对照组: 0% (0个)
  - 低密度: 0.2% (10个)
  - 中密度: 0.5% (25个)
  - 高密度: 1.0% (50个)
  - 极高密度: 2.0% (100个)

控制变量: 随机分布, 其他参数基准值
Monte Carlo: 30次/组

当前参数: α=0.05, β=0.03, ε=0.002, μ+=0.005, μ-=0.05
初始分布: Beta(2,2), U(0.3,0.7)

输出: 图1 (时间序列), 图2 (密度vs最终指标), 图3 (空间热力图对比), 表1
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
    COLORS, LINE_COLORS_5, OPINION_CMAP, TRUST_CMAP, RESULTS_DIR,
)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run_experiment1():
    """运行实验1的所有仿真"""
    
    print("=" * 60)
    print("实验1: 关键节点密度的影响")
    print("=" * 60)
    
    density_configs = [
        {'label': '对照组 (0%)',    'num_keys': 0,   'density': 0.0},
        {'label': '低密度 (0.2%)',  'num_keys': 10,  'density': 0.2},
        {'label': '中密度 (0.5%)',  'num_keys': 25,  'density': 0.5},
        {'label': '高密度 (1.0%)',  'num_keys': 50,  'density': 1.0},
        {'label': '极高密度 (2.0%)', 'num_keys': 100, 'density': 2.0},
    ]
    
    all_results = {}
    all_agg_ts = {}
    all_agg_final = {}
    
    start_time = time.time()
    
    for config in density_configs:
        label = config['label']
        num_keys = config['num_keys']
        print(f"\n--- {label} (n={num_keys}) ---")
        
        record_spatial = [0, 250, 500]
        
        results = run_monte_carlo(
            n_runs=30,
            num_keys=num_keys,
            distribution='random',
            t_activation=0,
            t_max=500,
            use_differential_weights=True,
            base_seed=42,
            record_spatial_at=record_spatial,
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
    
    labels = [c['label'] for c in density_configs]
    agg_list = [all_agg_ts[l] for l in labels]
    
    # ----- 图1: 时间序列曲线 -----
    print("\n绘制图1...")
    plot_time_series_comparison(
        agg_data_list=agg_list,
        labels=labels,
        colors=LINE_COLORS_5,
        filename='图1 不同关键节点密度下的时间序列变化',
    )
    
    # ----- 图2: 最终结果与密度的关系 (误差棒图) -----
    print("\n绘制图2...")
    setup_style()
    fp = get_font_properties()
    
    densities = [c['density'] for c in density_configs]
    hr_means = [all_agg_final[c['label']]['hr_mean'] for c in density_configs]
    hr_stds = [all_agg_final[c['label']]['hr_std'] for c in density_configs]
    vr_means = [all_agg_final[c['label']]['vr_mean'] for c in density_configs]
    vr_stds = [all_agg_final[c['label']]['vr_std'] for c in density_configs]
    trust_means = [all_agg_final[c['label']]['trust_mean'] for c in density_configs]
    trust_stds = [all_agg_final[c['label']]['trust_std'] for c in density_configs]
    
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
    
    # 犹豫率
    ax = axes2[0]
    ax.errorbar(densities, hr_means, yerr=hr_stds, fmt='o-',
                color=COLORS['coral'], capsize=5, capthick=1.5,
                linewidth=2.0, markersize=8, elinewidth=1.5)
    ax.set_xlabel('关键节点密度 (%)', fontproperties=fp, fontsize=12)
    ax.set_ylabel('最终疫苗犹豫率', fontproperties=fp, fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    
    # 接种率
    ax = axes2[1]
    ax.errorbar(densities, vr_means, yerr=vr_stds, fmt='s-',
                color=COLORS['blue_dark'], capsize=5, capthick=1.5,
                linewidth=2.0, markersize=8, elinewidth=1.5)
    ax.set_xlabel('关键节点密度 (%)', fontproperties=fp, fontsize=12)
    ax.set_ylabel('最终接种率', fontproperties=fp, fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    
    # 平均信任度
    ax = axes2[2]
    ax.errorbar(densities, trust_means, yerr=trust_stds, fmt='D-',
                color=COLORS['teal'], capsize=5, capthick=1.5,
                linewidth=2.0, markersize=8, elinewidth=1.5)
    ax.set_xlabel('关键节点密度 (%)', fontproperties=fp, fontsize=12)
    ax.set_ylabel('最终未接种者平均信任度', fontproperties=fp, fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    save_figure(fig2, '图2 关键节点密度与最终指标的关系')
    
    # ----- 图3: 空间热力图对比 (对照组 vs 中密度组) -----
    print("\n绘制图3...")
    setup_style()
    
    fig3, axes3 = plt.subplots(2, 2, figsize=(12, 10))
    
    control_label = labels[0]
    medium_label = labels[2]
    
    # 对照组 - 意见值
    opinion_control = all_results[control_label][0]['spatial_snapshots'][500][0]
    plot_spatial_heatmap(
        opinion_control, 
        title='对照组 (0%) - 意见值分布',
        cmap=OPINION_CMAP, vmin=0, vmax=1,
        colorbar_label='意见值',
        ax=axes3[0, 0],
    )
    
    # 对照组 - 信任度
    trust_control = all_results[control_label][0]['spatial_snapshots'][500][1]
    plot_spatial_heatmap(
        trust_control,
        title='对照组 (0%) - 信任度分布',
        cmap=TRUST_CMAP, vmin=0, vmax=1,
        colorbar_label='信任度',
        ax=axes3[0, 1],
    )
    
    # 中密度组 - 意见值
    opinion_medium = all_results[medium_label][0]['spatial_snapshots'][500][0]
    plot_spatial_heatmap(
        opinion_medium,
        title='中密度 (0.5%) - 意见值分布',
        cmap=OPINION_CMAP, vmin=0, vmax=1,
        colorbar_label='意见值',
        ax=axes3[1, 0],
    )
    
    # 中密度组 - 信任度
    trust_medium = all_results[medium_label][0]['spatial_snapshots'][500][1]
    plot_spatial_heatmap(
        trust_medium,
        title='中密度 (0.5%) - 信任度分布',
        cmap=TRUST_CMAP, vmin=0, vmax=1,
        colorbar_label='信任度',
        ax=axes3[1, 1],
    )
    
    plt.tight_layout()
    save_figure(fig3, '图3 对照组与中密度组的稳态空间分布对比')
    
    # ----- 表1: 描述性统计汇总 -----
    print("\n生成表1...")
    generate_table1(density_configs, all_agg_final)
    
    print("\n实验1全部完成!")
    return all_results, all_agg_ts, all_agg_final


def generate_table1(density_configs, all_agg_final):
    """生成表1: 各组描述性统计汇总 (Markdown格式)"""
    
    table_path = os.path.join(RESULTS_DIR, '表1 各密度组描述性统计汇总.md')
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    with open(table_path, 'w', encoding='utf-8') as f:
        f.write("# 表1 各密度组描述性统计汇总\n\n")
        f.write("| 组别 | 密度 | 最终犹豫率 | 最终接种率 | 未接种者平均信任度 | Moran's I | 收敛时间 ($T_{95}$) |\n")
        f.write("|------|------|-----------|-----------|------------------|-----------|----------|\n")
        
        for config in density_configs:
            label = config['label']
            density = config['density']
            agg = all_agg_final[label]
            
            steady_str = (
                f"{agg['steady_mean']:.1f}±{agg['steady_std']:.1f} ({agg['steady_count']}/30)"
                if not np.isnan(agg['steady_mean'])
                else "未达稳态"
            )
            
            f.write(
                f"| {label} | {density}% | "
                f"{agg['hr_mean']:.4f}±{agg['hr_std']:.4f} | "
                f"{agg['vr_mean']:.4f}±{agg['vr_std']:.4f} | "
                f"{agg['trust_mean']:.4f}±{agg['trust_std']:.4f} | "
                f"{agg['morans_mean']:.4f}±{agg['morans_std']:.4f} | "
                f"{steady_str} |\n"
            )
        
        f.write("\n*注: 均值±标准差, 基于30次Monte Carlo模拟*\n")
        f.write(f"\n*模型参数: α=0.05, β=0.03, ε=0.002, μ+=0.005, μ-=0.05*\n")
        f.write(f"*初始分布: opinion~Beta(2,2), trust~U(0.3,0.7)*\n")
    
    print(f"  表格已保存: {table_path}")


if __name__ == '__main__':
    run_experiment1()
