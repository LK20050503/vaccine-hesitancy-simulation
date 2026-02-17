"""
农村地区疫苗犹豫信息传播仿真模型 - 基于元胞自动机
核心模型模块

依赖库版本:
  - Python 3.11.9
  - NumPy 1.25.2
  - SciPy 1.9.3
  - Matplotlib 3.10.1
"""

import numpy as np
from scipy import stats


class VaccineHesitancyCA:
    """
    疫苗犹豫元胞自动机模型
    
    空间: 71x71 二维网格, 周期性边界条件
    邻域: 扩展 Moore 邻域, r=2, 差序格局距离衰减权重
    状态: 意见值 O, 信任度 tau, 角色 R, 接种状态 V
    规则: 意见更新 -> 信任更新 -> 接种锁定 -> 已接种者持续影响
    """

    def __init__(
        self,
        grid_size=71,
        r_neighbor=2,
        r_key=5,
        w1=1.0,
        w2=0.5,
        alpha=0.05,
        beta=0.03,
        mu_plus=0.005,
        mu_minus=0.05,
        epsilon=0.002,
        opinion_threshold_accept=0.3,
        opinion_threshold_hesitant=0.6,
        trust_threshold_vaccinate=0.5,
        vaccinated_opinion_lock=0.1,
        use_differential_weights=True,
        seed=None,
    ):
        """
        初始化模型参数
        
        Parameters
        ----------
        grid_size : int
            网格边长, 默认71 (共5041个元胞)
        r_neighbor : int
            邻域半径, 默认2
        r_key : int
            关键节点辐射半径, 默认5
        w1 : float
            核心圈层权重 (切比雪夫距离=1), 默认1.0
        w2 : float
            中间圈层权重 (切比雪夫距离=2), 默认0.5
        alpha : float
            社会影响系数, 默认0.05
        beta : float
            干预系数, 默认0.03
        mu_plus : float
            信任建立速率, 默认0.005
        mu_minus : float
            信任衰减速率, 默认0.05
        epsilon : float
            背景犹豫噪声, 代表外部信息环境的持续犹豫推力, 默认0.005
        opinion_threshold_accept : float
            接种意见阈值 (O < 此值可触发接种), 默认0.3
        opinion_threshold_hesitant : float
            强犹豫者阈值 (O >= 此值为强犹豫者), 默认0.6
        trust_threshold_vaccinate : float
            接种信任阈值 (tau > 此值才可接种), 默认0.5
        vaccinated_opinion_lock : float
            接种后锁定意见值, 默认0.1
        use_differential_weights : bool
            是否使用差序格局权重, False则所有邻居权重均为1.0
        seed : int or None
            随机种子
        """
        self.L = grid_size
        self.N = grid_size * grid_size
        self.r_neighbor = r_neighbor
        self.r_key = r_key
        self.w1 = w1
        self.w2 = w2
        self.alpha = alpha
        self.beta = beta
        self.mu_plus = mu_plus
        self.mu_minus = mu_minus
        self.epsilon = epsilon
        self.theta_accept = opinion_threshold_accept
        self.theta_hesitant = opinion_threshold_hesitant
        self.theta_trust = trust_threshold_vaccinate
        self.O_lock = vaccinated_opinion_lock
        self.use_differential_weights = use_differential_weights
        
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        else:
            self.rng = np.random.RandomState()
        
        # 状态变量
        self.opinion = None        # O_i(t), shape=(L, L)
        self.trust = None          # tau_i(t), shape=(L, L)
        self.role = None           # R_i, shape=(L, L), 0=普通, 1=关键节点
        self.vaccinated = None     # V_i, shape=(L, L), 0=未接种, 1=已接种
        
        # 预计算邻域偏移和权重
        self._precompute_neighborhood()
        
    def _precompute_neighborhood(self):
        """预计算邻域相对偏移量和权重"""
        r = self.r_neighbor
        offsets = []
        weights = []
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx == 0 and dy == 0:
                    continue
                d = max(abs(dx), abs(dy))  # 切比雪夫距离
                offsets.append((dx, dy))
                if self.use_differential_weights:
                    if d == 1:
                        weights.append(self.w1)
                    else:
                        weights.append(self.w2)
                else:
                    weights.append(1.0)
        
        self.neighbor_offsets = np.array(offsets, dtype=int)  # (24, 2)
        self.neighbor_weights = np.array(weights, dtype=float)  # (24,)
        self.num_neighbors = len(offsets)  # 24
        
        # 预计算关键节点辐射范围的偏移量
        r_k = self.r_key
        key_offsets = []
        key_distances = []
        for dx in range(-r_k, r_k + 1):
            for dy in range(-r_k, r_k + 1):
                if dx == 0 and dy == 0:
                    continue
                d = max(abs(dx), abs(dy))
                key_offsets.append((dx, dy))
                key_distances.append(d)
        
        self.key_offsets = np.array(key_offsets, dtype=int)
        self.key_distances = np.array(key_distances, dtype=float)
        
    def initialize(self, key_node_positions=None, t_activation=0):
        """
        初始化所有元胞状态
        
        Parameters
        ----------
        key_node_positions : list of (x, y) or None
            关键节点位置列表. 如果为None则无关键节点
        t_activation : int
            关键节点干预激活时间, 默认0 (立即生效)
        """
        L = self.L
        self.t_activation = t_activation
        
        # 初始化普通村民
        self.opinion = self.rng.beta(2, 2, size=(L, L))
        self.trust = self.rng.uniform(0.3, 0.7, size=(L, L))
        self.role = np.zeros((L, L), dtype=int)
        self.vaccinated = np.zeros((L, L), dtype=int)
        
        # 设置关键节点
        self.key_positions = []
        if key_node_positions is not None:
            for (x, y) in key_node_positions:
                self.role[x, y] = 1
                self.opinion[x, y] = self.rng.uniform(0.1, 0.3)
                self.trust[x, y] = 1.0
                self.vaccinated[x, y] = 1
                self.key_positions.append((x, y))
        
        # 当前时间步
        self.t = 0
        
    def _get_neighbor_values(self, grid):
        """
        获取所有元胞的邻居值 (使用周期性边界)

        Parameters
        ----------
        grid : ndarray, shape=(L, L)

        Returns
        -------
        neighbor_vals : ndarray, shape=(L, L, num_neighbors)
        """
        L = self.L
        result = np.empty((L, L, self.num_neighbors), dtype=grid.dtype)
        for idx, (dx, dy) in enumerate(self.neighbor_offsets):
            result[:, :, idx] = np.roll(np.roll(grid, -dx, axis=0), -dy, axis=1)
        return result
    
    def step(self):
        """执行一个时间步的演化"""
        L = self.L
        
        # 标记: 未接种的普通村民
        active = (self.vaccinated == 0) & (self.role == 0)
        
        # =============================================
        # 规则1: 意见更新
        # =============================================
        # 获取所有邻居的意见值
        neighbor_opinions = self._get_neighbor_values(self.opinion)  # (L, L, 24)
        weights = self.neighbor_weights  # (24,)
        
        # 社会影响项: I_social = sum(w_ij * (O_j - O_i)) / sum(w_ij)
        opinion_diff = neighbor_opinions - self.opinion[:, :, np.newaxis]  # (L, L, 24)
        weighted_diff = opinion_diff * weights[np.newaxis, np.newaxis, :]  # (L, L, 24)
        sum_weights = np.sum(weights)
        I_social = np.sum(weighted_diff, axis=2) / sum_weights  # (L, L)
        
        # 干预项: I_intervention
        I_intervention = np.zeros((L, L), dtype=float)
        
        if len(self.key_positions) > 0 and self.t >= self.t_activation:
            # 对每个关键节点计算其辐射范围内元胞的干预影响
            # 为了效率, 先构建一个累加器
            intervention_numerator = np.zeros((L, L), dtype=float)
            intervention_denominator = np.zeros((L, L), dtype=float)
            
            for (kx, ky) in self.key_positions:
                O_k = self.opinion[kx, ky]
                for idx in range(len(self.key_offsets)):
                    dx, dy = self.key_offsets[idx]
                    d = self.key_distances[idx]
                    # 周期性边界
                    ix = (kx + dx) % L
                    iy = (ky + dy) % L
                    intervention_numerator[ix, iy] += (self.opinion[ix, iy] - O_k) / d
                    intervention_denominator[ix, iy] += 1.0 / d
            
            # 避免除零
            mask_has_key = intervention_denominator > 0
            I_intervention[mask_has_key] = (
                intervention_numerator[mask_has_key] / intervention_denominator[mask_has_key]
            )
        
        # 更新意见值 (含背景犹豫噪声 epsilon)
        delta_O = (self.alpha * I_social 
                   - self.beta * self.trust * I_intervention 
                   + self.epsilon)
        new_opinion = self.opinion + delta_O
        new_opinion = np.clip(new_opinion, 0.0, 1.0)
        
        # 只更新未接种的普通村民
        self.opinion = np.where(active, new_opinion, self.opinion)
        
        # =============================================
        # 规则2: 信任度更新
        # =============================================
        neighbor_vaccinated = self._get_neighbor_values(self.vaccinated)  # (L, L, 24)
        neighbor_opinion_vals = self._get_neighbor_values(self.opinion)   # (L, L, 24)
        
        # n_i^v(t): 邻居中已接种者数量
        n_v = np.sum(neighbor_vaccinated, axis=2).astype(float)  # (L, L)
        
        # n_i^h(t): 邻居中强犹豫者数量 (O_j >= 0.6)
        neighbor_is_hesitant = neighbor_opinion_vals >= self.theta_hesitant  # (L, L, 24)
        n_h = np.sum(neighbor_is_hesitant, axis=2).astype(float)  # (L, L)
        
        N_i = float(self.num_neighbors)  # 24
        
        delta_tau = self.mu_plus * (n_v / N_i) - self.mu_minus * (n_h / N_i)
        new_trust = self.trust + delta_tau
        new_trust = np.clip(new_trust, 0.0, 1.0)
        
        # 只更新未接种的普通村民
        self.trust = np.where(active, new_trust, self.trust)
        
        # =============================================
        # 规则3: 接种行为锁定
        # =============================================
        can_vaccinate = (
            active
            & (self.opinion < self.theta_accept)
            & (self.trust > self.theta_trust)
        )
        
        # 接种概率 p_v = (1 - O_i) * tau_i
        p_v = (1.0 - self.opinion) * self.trust
        random_draw = self.rng.random(size=(L, L))
        do_vaccinate = can_vaccinate & (random_draw < p_v)
        
        # 执行接种
        self.vaccinated[do_vaccinate] = 1
        self.opinion[do_vaccinate] = self.O_lock
        
        # 规则4: 已接种者的持续影响已隐含在上述计算中
        # (已接种者的 O=0.1 和 V=1 持续参与邻居的社会影响项和信任建立项)
        
        self.t += 1
    
    def compute_metrics(self):
        """
        计算当前时间步的测量指标
        
        Returns
        -------
        dict with keys:
            'hesitancy_rate': 疫苗犹豫率
            'vaccination_rate': 接种率
            'avg_trust_unvaccinated': 未接种者平均信任度
            'morans_i': Moran's I 空间聚类指数
        """
        # 排除关键节点,只统计普通村民
        is_ordinary = self.role == 0
        N_ordinary = np.sum(is_ordinary)
        
        # 犹豫率: O >= 0.3 且未接种的普通村民
        hesitant = is_ordinary & (self.opinion >= self.theta_accept) & (self.vaccinated == 0)
        HR = np.sum(hesitant) / N_ordinary
        
        # 接种率: 已接种的普通村民 (不含关键节点)
        vaccinated_ordinary = is_ordinary & (self.vaccinated == 1)
        VR = np.sum(vaccinated_ordinary) / N_ordinary
        
        # 未接种者平均信任度
        unvaccinated = is_ordinary & (self.vaccinated == 0)
        n_unvac = np.sum(unvaccinated)
        if n_unvac > 0:
            avg_trust = np.sum(self.trust[unvaccinated]) / n_unvac
        else:
            avg_trust = np.nan
        
        return {
            'hesitancy_rate': float(HR),
            'vaccination_rate': float(VR),
            'avg_trust_unvaccinated': float(avg_trust),
        }
    
    def compute_morans_i(self):
        """
        计算 Moran's I 空间聚类指数
        使用标准邻接矩阵 (r=2内邻居=1, 其余=0), 独立于差序格局权重
        
        Returns
        -------
        float : Moran's I 值
        """
        O = self.opinion.flatten()
        N = self.N
        O_bar = np.mean(O)
        O_dev = O - O_bar
        
        # 构建邻接关系并计算
        # 向量化: 使用 np.roll 获取邻居值
        L = self.L
        numerator = 0.0
        W_total = 0.0
        
        r = self.r_neighbor
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx == 0 and dy == 0:
                    continue
                # 邻接权重=1 (标准邻接矩阵)
                shifted = np.roll(np.roll(self.opinion, -dx, axis=0), -dy, axis=1)
                shifted_dev = shifted - O_bar
                numerator += np.sum(O_dev.reshape(L, L) * shifted_dev)
                W_total += N  # 每个元胞贡献1个邻居连接
        
        denominator = np.sum(O_dev ** 2)
        
        if denominator == 0 or W_total == 0:
            return 0.0
        
        morans_i = (N * numerator) / (W_total * denominator)
        return float(morans_i)


def generate_key_positions_random(L, num_keys, rng):
    """随机分布关键节点"""
    all_positions = [(i, j) for i in range(L) for j in range(L)]
    indices = rng.choice(len(all_positions), size=num_keys, replace=False)
    return [all_positions[idx] for idx in indices]


def generate_key_positions_clustered(L, num_keys, cluster_size=15, rng=None):
    """
    聚集分布关键节点: 在网格中心 cluster_size x cluster_size 区域内随机放置
    """
    if rng is None:
        rng = np.random.RandomState()
    center = L // 2
    half = cluster_size // 2
    positions = []
    candidates = [
        (center + dx, center + dy)
        for dx in range(-half, half + 1)
        for dy in range(-half, half + 1)
    ]
    indices = rng.choice(len(candidates), size=num_keys, replace=False)
    return [candidates[idx] for idx in indices]


def generate_key_positions_uniform(L, num_keys_per_side=5):
    """
    均匀分布关键节点: 将网格划分为 num_keys_per_side x num_keys_per_side 个子区域,
    每个子区域中心放置1个节点.
    total = num_keys_per_side^2 = 25
    """
    step = L // num_keys_per_side
    positions = []
    for i in range(num_keys_per_side):
        for j in range(num_keys_per_side):
            x = step // 2 + i * step
            y = step // 2 + j * step
            positions.append((x, y))
    return positions


def run_single_simulation(
    num_keys=25,
    distribution='random',
    t_activation=0,
    t_max=500,
    use_differential_weights=True,
    seed=None,
    record_interval=1,
    record_spatial_at=None,
):
    """
    运行一次单独的仿真

    Parameters
    ----------
    num_keys : int
        关键节点数量
    distribution : str
        分布策略: 'random', 'clustered', 'uniform'
    t_activation : int
        关键节点激活时间
    t_max : int
        最大仿真步数
    use_differential_weights : bool
        是否使用差序格局权重
    seed : int or None
        随机种子
    record_interval : int
        记录指标的间隔步数
    record_spatial_at : list of int or None
        在这些时间步记录空间分布

    Returns
    -------
    dict with:
        'time_series': dict of lists (hesitancy_rate, vaccination_rate, avg_trust, time_steps)
        'spatial_snapshots': dict mapping time -> (opinion_grid, trust_grid, vaccinated_grid)
        'steady_state_time': int or None
        'final_morans_i': float
        'final_metrics': dict
    """
    rng = np.random.RandomState(seed)
    
    model = VaccineHesitancyCA(
        use_differential_weights=use_differential_weights,
        seed=seed,
    )
    
    # 生成关键节点位置
    L = model.L
    if num_keys > 0:
        if distribution == 'random':
            key_pos = generate_key_positions_random(L, num_keys, rng)
        elif distribution == 'clustered':
            key_pos = generate_key_positions_clustered(L, num_keys, cluster_size=15, rng=rng)
        elif distribution == 'uniform':
            key_pos = generate_key_positions_uniform(L)
        else:
            raise ValueError(f"Unknown distribution: {distribution}")
    else:
        key_pos = None
    
    model.initialize(key_node_positions=key_pos, t_activation=t_activation)
    
    # 记录容器
    ts_hesitancy = []
    ts_vaccination = []
    ts_trust = []
    ts_time = []
    spatial_snapshots = {}
    
    if record_spatial_at is None:
        record_spatial_at = []
    record_spatial_set = set(record_spatial_at)
    
    # 初始状态记录
    metrics = model.compute_metrics()
    ts_hesitancy.append(metrics['hesitancy_rate'])
    ts_vaccination.append(metrics['vaccination_rate'])
    ts_trust.append(metrics['avg_trust_unvaccinated'])
    ts_time.append(0)
    
    if 0 in record_spatial_set:
        spatial_snapshots[0] = (
            model.opinion.copy(),
            model.trust.copy(),
            model.vaccinated.copy(),
        )
    
    
    for t in range(1, t_max + 1):
        model.step()
        
        if t % record_interval == 0:
            metrics = model.compute_metrics()
            ts_hesitancy.append(metrics['hesitancy_rate'])
            ts_vaccination.append(metrics['vaccination_rate'])
            ts_trust.append(metrics['avg_trust_unvaccinated'])
            ts_time.append(t)
        
        if t in record_spatial_set:
            spatial_snapshots[t] = (
                model.opinion.copy(),
                model.trust.copy(),
                model.vaccinated.copy(),
            )
        
    
    # 稳态时间计算: T95 = min{t | VR(t) >= 0.95 * VR(T_max)}
    # 定义为接种率首次达到其终态值95%的时间步
    vr_final = ts_vaccination[-1]
    target_vr = 0.95 * vr_final
    steady_state_time = 0
    
    for idx, val in enumerate(ts_vaccination):
        if val >= target_vr:
            steady_state_time = ts_time[idx]
            break
    
    # 最终 Moran's I
    final_morans_i = model.compute_morans_i()
    final_metrics = model.compute_metrics()
    
    return {
        'time_series': {
            'time_steps': ts_time,
            'hesitancy_rate': ts_hesitancy,
            'vaccination_rate': ts_vaccination,
            'avg_trust': ts_trust,
        },
        'spatial_snapshots': spatial_snapshots,
        'steady_state_time': steady_state_time,
        'final_morans_i': final_morans_i,
        'final_metrics': final_metrics,
    }


def run_monte_carlo(
    n_runs=30,
    num_keys=25,
    distribution='random',
    t_activation=0,
    t_max=500,
    use_differential_weights=True,
    base_seed=42,
    record_spatial_at=None,
    verbose=True,
):
    """
    运行 Monte Carlo 多次仿真
    
    Returns
    -------
    list of dict : 每次运行的结果
    """
    results = []
    for i in range(n_runs):
        if verbose:
            print(f"  Run {i+1}/{n_runs}...", end=" ", flush=True)
        seed = base_seed + i
        result = run_single_simulation(
            num_keys=num_keys,
            distribution=distribution,
            t_activation=t_activation,
            t_max=t_max,
            use_differential_weights=use_differential_weights,
            seed=seed,
            record_spatial_at=record_spatial_at,
        )
        if verbose:
            fm = result['final_metrics']
            print(
                f"HR={fm['hesitancy_rate']:.3f}, "
                f"VR={fm['vaccination_rate']:.3f}, "
                f"Trust={fm['avg_trust_unvaccinated']:.3f}"
            )
        results.append(result)
    return results


def aggregate_time_series(results):
    """
    聚合多次运行的时间序列, 计算均值和标准差
    
    Returns
    -------
    dict with keys: time_steps, mean_hr, std_hr, mean_vr, std_vr, mean_trust, std_trust
    """
    time_steps = results[0]['time_series']['time_steps']
    n_steps = len(time_steps)
    n_runs = len(results)
    
    hr_all = np.zeros((n_runs, n_steps))
    vr_all = np.zeros((n_runs, n_steps))
    trust_all = np.zeros((n_runs, n_steps))
    
    for i, res in enumerate(results):
        hr_all[i, :] = res['time_series']['hesitancy_rate']
        vr_all[i, :] = res['time_series']['vaccination_rate']
        trust_all[i, :] = res['time_series']['avg_trust']
    
    return {
        'time_steps': np.array(time_steps),
        'mean_hr': np.mean(hr_all, axis=0),
        'std_hr': np.std(hr_all, axis=0),
        'mean_vr': np.mean(vr_all, axis=0),
        'std_vr': np.std(vr_all, axis=0),
        'mean_trust': np.mean(trust_all, axis=0),
        'std_trust': np.std(trust_all, axis=0),
    }


def aggregate_final_metrics(results):
    """
    聚合多次运行的最终指标
    
    Returns
    -------
    dict with keys: hr_mean, hr_std, hr_min, hr_max,
                    vr_mean, vr_std, vr_min, vr_max,
                    trust_mean, trust_std, trust_min, trust_max,
                    morans_mean, morans_std,
                    steady_mean, steady_std
    """
    hrs = [r['final_metrics']['hesitancy_rate'] for r in results]
    vrs = [r['final_metrics']['vaccination_rate'] for r in results]
    trusts = [r['final_metrics']['avg_trust_unvaccinated'] for r in results]
    morans = [r['final_morans_i'] for r in results]
    steadys = [r['steady_state_time'] for r in results]
    
    return {
        'hr_mean': np.mean(hrs), 'hr_std': np.std(hrs),
        'hr_min': np.min(hrs), 'hr_max': np.max(hrs),
        'vr_mean': np.mean(vrs), 'vr_std': np.std(vrs),
        'vr_min': np.min(vrs), 'vr_max': np.max(vrs),
        'trust_mean': np.nanmean(trusts), 'trust_std': np.nanstd(trusts),
        'trust_min': np.nanmin(trusts), 'trust_max': np.nanmax(trusts),
        'morans_mean': np.mean(morans), 'morans_std': np.std(morans),
        'steady_mean': np.mean(steadys),
        'steady_std': np.std(steadys),
        'steady_count': len(steadys),
    }
