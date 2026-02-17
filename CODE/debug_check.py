"""
参数调整验证脚本 (第三轮)
α=0.05, β=0.03, ε=0.005, μ+=0.005, μ-=0.05
Beta(2,2), U(0.3,0.7)
对照组和中密度组各跑1次
"""
import sys
import os
import warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ca_model import VaccineHesitancyCA, generate_key_positions_random
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

def run_diagnostic(label, num_keys, seed=42):
    rng = np.random.RandomState(seed)
    model = VaccineHesitancyCA(seed=seed)
    L = model.L
    
    if num_keys > 0:
        key_pos = generate_key_positions_random(L, num_keys, rng)
    else:
        key_pos = None
    
    model.initialize(key_node_positions=key_pos, t_activation=0)
    
    is_ordinary = model.role == 0
    
    lines = []
    lines.append(f"=== {label} ===")
    lines.append(f"参数: α={model.alpha}, β={model.beta}, ε={model.epsilon}, "
                 f"μ+={model.mu_plus}, μ-={model.mu_minus}")
    lines.append(f"num_keys={num_keys}, seed={seed}")
    lines.append(f"初始分布: opinion~Beta(2,2), trust~U(0.3,0.7)")
    lines.append(f"初始 Mean O={np.mean(model.opinion[is_ordinary]):.4f}, "
                 f"Mean τ={np.mean(model.trust[is_ordinary]):.4f}")
    lines.append(f"初始 强犹豫者(O≥0.6) = {np.sum(model.opinion[is_ordinary] >= 0.6)}")
    lines.append(f"初始 犹豫者(O≥0.3)   = {np.sum(model.opinion[is_ordinary] >= 0.3)}")
    lines.append(f"初始 接受者(O<0.3)    = {np.sum(model.opinion[is_ordinary] < 0.3)}")
    lines.append(f"初始 信任足(τ>0.5)    = {np.sum(model.trust[is_ordinary] > 0.5)}")
    can_vac = np.sum((model.opinion[is_ordinary] < 0.3) & (model.trust[is_ordinary] > 0.5))
    lines.append(f"初始 可接种(O<0.3且τ>0.5) = {can_vac}")
    lines.append("")
    
    header = (f"{'t':>4s} | {'HR':>7s} | {'VR':>7s} | {'AvgT':>7s} | "
              f"{'O>=0.6':>6s} | {'O>=0.3':>6s} | {'Vac':>5s} | "
              f"{'MnO_uv':>7s} | {'MnT_uv':>7s}")
    lines.append(header)
    lines.append("-" * len(header))
    
    checkpoints = list(range(0, 51, 5)) + list(range(60, 101, 10)) + \
                  list(range(125, 251, 25)) + list(range(300, 501, 50))
    checkpoints = sorted(set(checkpoints))
    
    for target_t in checkpoints:
        while model.t < target_t:
            model.step()
        
        met = model.compute_metrics()
        unvac_ordinary = is_ordinary & (model.vaccinated == 0)
        n_unvac = np.sum(unvac_ordinary)
        
        if n_unvac > 0:
            mean_o_uv = np.mean(model.opinion[unvac_ordinary])
            mean_t_uv = np.mean(model.trust[unvac_ordinary])
            n_strong_h = np.sum(model.opinion[unvac_ordinary] >= 0.6)
            n_hesitant = np.sum(model.opinion[unvac_ordinary] >= 0.3)
        else:
            mean_o_uv = float('nan')
            mean_t_uv = float('nan')
            n_strong_h = 0
            n_hesitant = 0
        
        def fmt(v):
            return f"{v:.4f}" if not np.isnan(v) else "    NaN"
        
        line = (f"{target_t:4d} | {met['hesitancy_rate']:7.4f} | {met['vaccination_rate']:7.4f} | "
                f"{fmt(met['avg_trust_unvaccinated']):>7s} | {n_strong_h:6d} | {n_hesitant:6d} | "
                f"{np.sum(model.vaccinated):5d} | {fmt(mean_o_uv):>7s} | {fmt(mean_t_uv):>7s}")
        lines.append(line)
    
    morans = model.compute_morans_i()
    lines.append(f"\n最终 Moran's I = {morans:.4f}")
    
    return lines


print("=" * 60)
print("第三轮诊断: α=0.05, β=0.03, ε=0.005, μ+=0.005")
print("=" * 60)

print("\n运行对照组...")
lines_control = run_diagnostic("对照组 (无关键节点)", num_keys=0, seed=42)
print("  完成")

print("运行中密度组...")
lines_medium = run_diagnostic("中密度组 (25个随机节点)", num_keys=25, seed=42)
print("  完成")

all_lines = lines_control + ["", "=" * 100, ""] + lines_medium

output_path = os.path.join(RESULTS_DIR, 'diagnostic_v3_with_epsilon.txt')
with open(output_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(all_lines))

print(f"\n结果已保存到: {output_path}")
