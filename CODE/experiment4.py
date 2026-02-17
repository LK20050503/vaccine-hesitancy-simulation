"""
实验4: 模型稳健性检验
在均匀权重条件下重跑实验1-3的关键条件,
检验差序格局权重假设是否影响主要结论方向

折中方案 (共9组×30次=270次):
  实验1: 对照组(0%), 中密度(0.5%), 高密度(1.0%)
  实验2: 随机/聚集/均匀分布 (各25节点)
  实验3: 立即(t=0), 中期(t=100), 晚期(t=200)

输出: 表4 (差序格局 vs 均匀权重对比表)
"""

import sys
import os
import time
import numpy as np
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ca_model import run_monte_carlo, aggregate_time_series, aggregate_final_metrics
from plot_utils import RESULTS_DIR

import matplotlib
matplotlib.use('Agg')


def run_experiment4():
    print("=" * 60)
    print("实验4: 模型稳健性检验 (均匀权重)")
    print("=" * 60)

    # =============================================
    # 第一部分: 均匀权重条件下的仿真
    # =============================================

    # --- 实验1关键条件 (密度) ---
    exp1_configs = [
        {'label': '对照组 (0%)',  'num_keys': 0,  'dist': 'random', 't_act': 0},
        {'label': '中密度 (0.5%)', 'num_keys': 25, 'dist': 'random', 't_act': 0},
        {'label': '高密度 (1.0%)', 'num_keys': 50, 'dist': 'random', 't_act': 0},
    ]

    # --- 实验2关键条件 (空间分布) ---
    exp2_configs = [
        {'label': '随机分布', 'num_keys': 25, 'dist': 'random',    't_act': 0},
        {'label': '聚集分布', 'num_keys': 25, 'dist': 'clustered', 't_act': 0},
        {'label': '均匀分布', 'num_keys': 25, 'dist': 'uniform',   't_act': 0},
    ]

    # --- 实验3关键条件 (时机) ---
    exp3_configs = [
        {'label': '立即介入 (t=0)',   'num_keys': 25, 'dist': 'random', 't_act': 0},
        {'label': '中期介入 (t=100)', 'num_keys': 25, 'dist': 'random', 't_act': 100},
        {'label': '晚期介入 (t=200)', 'num_keys': 25, 'dist': 'random', 't_act': 200},
    ]

    # 合并所有配置, 注意实验1的中密度和实验2的随机分布以及实验3的立即介入
    # 都是 num_keys=25, random, t=0, 可以共享结果
    all_configs = {
        '实验1': exp1_configs,
        '实验2': exp2_configs,
        '实验3': exp3_configs,
    }

    uniform_results = {}  # label -> agg_final
    start_time = time.time()

    # 去重: 找出所有唯一的 (num_keys, dist, t_act) 组合
    unique_runs = {}
    for exp_name, configs in all_configs.items():
        for config in configs:
            key = (config['num_keys'], config['dist'], config['t_act'])
            if key not in unique_runs:
                unique_runs[key] = config['label']

    print(f"\n共 {len(unique_runs)} 个唯一条件, 每个30次 = {len(unique_runs)*30} 次仿真")

    for (num_keys, dist, t_act), label in unique_runs.items():
        print(f"\n--- [{label}] keys={num_keys}, dist={dist}, t_act={t_act}, 均匀权重 ---")

        results = run_monte_carlo(
            n_runs=30,
            num_keys=num_keys,
            distribution=dist,
            t_activation=t_act,
            t_max=500,
            use_differential_weights=False,  # 均匀权重!
            base_seed=42,
            record_spatial_at=None,
            verbose=True,
        )

        agg_final = aggregate_final_metrics(results)
        uniform_results[(num_keys, dist, t_act)] = agg_final

        print(f"  最终犹豫率: {agg_final['hr_mean']:.4f} ± {agg_final['hr_std']:.4f}")
        print(f"  最终接种率: {agg_final['vr_mean']:.4f} ± {agg_final['vr_std']:.4f}")
        print(f"  最终信任度: {agg_final['trust_mean']:.4f} ± {agg_final['trust_std']:.4f}")

    elapsed = time.time() - start_time
    print(f"\n均匀权重仿真完成, 总耗时: {elapsed:.1f}秒")

    # =============================================
    # 第二部分: 差序格局权重条件下的仿真 (同参数)
    # =============================================
    print("\n" + "=" * 60)
    print("运行差序格局权重条件 (对照)")
    print("=" * 60)

    diff_results = {}
    start_time2 = time.time()

    for (num_keys, dist, t_act), label in unique_runs.items():
        print(f"\n--- [{label}] keys={num_keys}, dist={dist}, t_act={t_act}, 差序格局权重 ---")

        results = run_monte_carlo(
            n_runs=30,
            num_keys=num_keys,
            distribution=dist,
            t_activation=t_act,
            t_max=500,
            use_differential_weights=True,  # 差序格局权重
            base_seed=42,
            record_spatial_at=None,
            verbose=True,
        )

        agg_final = aggregate_final_metrics(results)
        diff_results[(num_keys, dist, t_act)] = agg_final

        print(f"  最终犹豫率: {agg_final['hr_mean']:.4f} ± {agg_final['hr_std']:.4f}")
        print(f"  最终接种率: {agg_final['vr_mean']:.4f} ± {agg_final['vr_std']:.4f}")
        print(f"  最终信任度: {agg_final['trust_mean']:.4f} ± {agg_final['trust_std']:.4f}")

    elapsed2 = time.time() - start_time2
    print(f"\n差序格局权重仿真完成, 总耗时: {elapsed2:.1f}秒")

    # =============================================
    # 第三部分: 生成表4
    # =============================================
    print("\n生成表4...")
    generate_table4(all_configs, unique_runs, diff_results, uniform_results)

    print("\n实验4全部完成!")


def generate_table4(all_configs, unique_runs, diff_results, uniform_results):
    table_path = os.path.join(RESULTS_DIR, '表4 差序格局权重与均匀权重稳健性对比.md')
    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(table_path, 'w', encoding='utf-8') as f:
        f.write("# 表4 差序格局权重与均匀权重稳健性对比\n\n")

        for exp_name, configs in all_configs.items():
            f.write(f"## {exp_name} 关键条件\n\n")
            f.write("| 条件 | 权重结构 | 最终犹豫率 | 最终接种率 | 未接种者平均信任度 | Moran's I |\n")
            f.write("|------|---------|-----------|-----------|------------------|----------|\n")

            for config in configs:
                key = (config['num_keys'], config['dist'], config['t_act'])
                label = config['label']

                # 差序格局
                d = diff_results[key]
                f.write(
                    f"| {label} | 差序格局 | "
                    f"{d['hr_mean']:.4f}±{d['hr_std']:.4f} | "
                    f"{d['vr_mean']:.4f}±{d['vr_std']:.4f} | "
                    f"{d['trust_mean']:.4f}±{d['trust_std']:.4f} | "
                    f"{d['morans_mean']:.4f}±{d['morans_std']:.4f} |\n"
                )

                # 均匀权重
                u = uniform_results[key]
                f.write(
                    f"| {label} | 均匀权重 | "
                    f"{u['hr_mean']:.4f}±{u['hr_std']:.4f} | "
                    f"{u['vr_mean']:.4f}±{u['vr_std']:.4f} | "
                    f"{u['trust_mean']:.4f}±{u['trust_std']:.4f} | "
                    f"{u['morans_mean']:.4f}±{u['morans_std']:.4f} |\n"
                )

            f.write("\n")

        # 结论方向一致性分析
        f.write("## 结论方向一致性分析\n\n")

        # 实验1: 密度增加 → 犹豫率下降?
        exp1 = all_configs['实验1']
        key_ctrl = (exp1[0]['num_keys'], exp1[0]['dist'], exp1[0]['t_act'])
        key_mid = (exp1[1]['num_keys'], exp1[1]['dist'], exp1[1]['t_act'])
        key_high = (exp1[2]['num_keys'], exp1[2]['dist'], exp1[2]['t_act'])

        d_consistent_1 = (diff_results[key_ctrl]['hr_mean'] > diff_results[key_mid]['hr_mean'] >
                          diff_results[key_high]['hr_mean'])
        u_consistent_1 = (uniform_results[key_ctrl]['hr_mean'] > uniform_results[key_mid]['hr_mean'] >
                          uniform_results[key_high]['hr_mean'])

        f.write(f"| 结论 | 差序格局 | 均匀权重 | 一致性 |\n")
        f.write(f"|------|---------|---------|--------|\n")
        f.write(f"| 实验1: 密度↑ → 犹豫↓ | {'✓' if d_consistent_1 else '✗'} | "
                f"{'✓' if u_consistent_1 else '✗'} | "
                f"{'**一致** ✓' if d_consistent_1 == u_consistent_1 else '**不一致** ✗'} |\n")

        # 实验2: 均匀分布 > 随机 > 聚集?
        exp2 = all_configs['实验2']
        key_rand = (exp2[0]['num_keys'], exp2[0]['dist'], exp2[0]['t_act'])
        key_clst = (exp2[1]['num_keys'], exp2[1]['dist'], exp2[1]['t_act'])
        key_unif = (exp2[2]['num_keys'], exp2[2]['dist'], exp2[2]['t_act'])

        d_consistent_2 = (diff_results[key_unif]['vr_mean'] > diff_results[key_rand]['vr_mean'] >
                          diff_results[key_clst]['vr_mean'])
        u_consistent_2 = (uniform_results[key_unif]['vr_mean'] > uniform_results[key_rand]['vr_mean'] >
                          uniform_results[key_clst]['vr_mean'])

        f.write(f"| 实验2: 均匀 > 随机 > 聚集 | {'✓' if d_consistent_2 else '✗'} | "
                f"{'✓' if u_consistent_2 else '✗'} | "
                f"{'**一致** ✓' if d_consistent_2 == u_consistent_2 else '**不一致** ✗'} |\n")

        # 实验3: 立即 > 中期 > 晚期?
        exp3 = all_configs['实验3']
        key_imm = (exp3[0]['num_keys'], exp3[0]['dist'], exp3[0]['t_act'])
        key_mid3 = (exp3[1]['num_keys'], exp3[1]['dist'], exp3[1]['t_act'])
        key_late = (exp3[2]['num_keys'], exp3[2]['dist'], exp3[2]['t_act'])

        d_consistent_3 = (diff_results[key_imm]['vr_mean'] > diff_results[key_mid3]['vr_mean'] >
                          diff_results[key_late]['vr_mean'])
        u_consistent_3 = (uniform_results[key_imm]['vr_mean'] > uniform_results[key_mid3]['vr_mean'] >
                          uniform_results[key_late]['vr_mean'])

        f.write(f"| 实验3: 立即 > 中期 > 晚期 | {'✓' if d_consistent_3 else '✗'} | "
                f"{'✓' if u_consistent_3 else '✗'} | "
                f"{'**一致** ✓' if d_consistent_3 == u_consistent_3 else '**不一致** ✗'} |\n")

        f.write("\n*注: 均值±标准差, 基于30次Monte Carlo模拟*\n")
        f.write("*差序格局权重: d=1→w=1.0, d=2→w=0.5; 均匀权重: 所有邻居w=1.0*\n")
        f.write(f"*模型参数: α=0.05, β=0.03, ε=0.002, μ+=0.005, μ-=0.05*\n")

    print(f"  表格已保存: {table_path}")


if __name__ == '__main__':
    run_experiment4()
