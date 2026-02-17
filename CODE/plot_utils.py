"""
绘图工具模块
配色风格参考: base/绘图配色与风格参考.jpg
- 主要色系: 蓝色系、珊瑚/橙色系、金黄色系
- 学术风格: 干净背景、清晰标签、适当留白
"""

import os
import matplotlib
matplotlib.use('Agg')  # 无GUI后端
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

# ============================
# 字体设置
# ============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT_DIR = os.path.join(BASE_DIR, 'fronts')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# 注册中文字体
SIMHEI_PATH = os.path.join(FONT_DIR, 'simhei.ttf')
SIMSUN_PATH = os.path.join(FONT_DIR, 'simsun.ttc')

# 使用 SimHei 作为主要中文字体
if os.path.exists(SIMHEI_PATH):
    fm.fontManager.addfont(SIMHEI_PATH)
    CHINESE_FONT = fm.FontProperties(fname=SIMHEI_PATH)
    CHINESE_FONT_NAME = CHINESE_FONT.get_name()
else:
    CHINESE_FONT = None
    CHINESE_FONT_NAME = 'SimHei'

# ============================
# 配色方案 (参考图片风格)
# ============================
# 主色调: 从参考图片提取的学术风格配色
COLORS = {
    'blue_dark':    '#3A6FB0',   # 深蓝
    'blue_medium':  '#5B9BD5',   # 中蓝
    'blue_light':   '#9DC3E6',   # 浅蓝
    'coral':        '#E8734A',   # 珊瑚橙
    'coral_light':  '#F4A582',   # 浅珊瑚
    'gold':         '#F5C242',   # 金黄
    'gold_light':   '#FFE08A',   # 浅金黄
    'red':          '#D94F4F',   # 红色
    'teal':         '#4DAF8B',   # 青绿
    'purple':       '#9B72AA',   # 紫色
    'gray_dark':    '#4A4A4A',   # 深灰
    'gray_medium':  '#7F7F7F',   # 中灰
    'gray_light':   '#D9D9D9',   # 浅灰
}

# 实验用色序列 (5条线)
LINE_COLORS_5 = [
    COLORS['blue_dark'],
    COLORS['blue_medium'],
    COLORS['gold'],
    COLORS['coral'],
    COLORS['red'],
]

# 实验用色序列 (3条线)
LINE_COLORS_3 = [
    COLORS['blue_dark'],
    COLORS['coral'],
    COLORS['gold'],
]

# 实验用色序列 (4条线)
LINE_COLORS_4 = [
    COLORS['blue_dark'],
    COLORS['blue_medium'],
    COLORS['coral'],
    COLORS['red'],
]

# 自定义热力图 colormap (蓝-白-红, 学术风格)
OPINION_CMAP = LinearSegmentedColormap.from_list(
    'opinion_cmap',
    ['#3A6FB0', '#9DC3E6', '#FFFFFF', '#F4A582', '#D94F4F'],
    N=256,
)

# 信任度热力图 colormap (白-蓝)
TRUST_CMAP = LinearSegmentedColormap.from_list(
    'trust_cmap',
    ['#FFFFFF', '#9DC3E6', '#3A6FB0', '#1A3A6B'],
    N=256,
)


def setup_style():
    """设置全局绘图风格"""
    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.edgecolor': COLORS['gray_dark'],
        'axes.linewidth': 0.8,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linewidth': 0.5,
        'grid.color': COLORS['gray_light'],
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'legend.fontsize': 10,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'lines.linewidth': 2.0,
        'lines.markersize': 6,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
    })
    
    # 设置中文字体
    if CHINESE_FONT:
        plt.rcParams['font.family'] = [CHINESE_FONT_NAME, 'sans-serif']
        plt.rcParams['axes.unicode_minus'] = False


def get_font_properties():
    """获取中文字体属性对象"""
    return CHINESE_FONT


def save_figure(fig, filename, results_dir=None):
    """
    保存图片为 PDF (矢量图) 和 PNG (高分辨率)
    
    Parameters
    ----------
    fig : matplotlib Figure
    filename : str
        文件名 (不含扩展名)
    results_dir : str or None
        保存目录, 默认为 results 文件夹
    """
    if results_dir is None:
        results_dir = RESULTS_DIR
    
    os.makedirs(results_dir, exist_ok=True)
    
    # 保存 PDF 矢量图
    pdf_path = os.path.join(results_dir, f"{filename}.pdf")
    fig.savefig(pdf_path, format='pdf', bbox_inches='tight', dpi=300)
    
    # 也保存 PNG 供预览
    png_path = os.path.join(results_dir, f"{filename}.png")
    fig.savefig(png_path, format='png', bbox_inches='tight', dpi=300)
    
    print(f"  图片已保存: {pdf_path}")
    print(f"  预览已保存: {png_path}")
    
    plt.close(fig)


def plot_time_series_comparison(
    agg_data_list,
    labels,
    colors=None,
    suptitle=None,
    filename=None,
):
    """
    绘制多组实验的时间序列对比图 (犹豫率、接种率、信任度 三行子图)
    
    Parameters
    ----------
    agg_data_list : list of dict
        每个 dict 来自 aggregate_time_series()
    labels : list of str
        每组实验的标签
    colors : list of str or None
        每组数据的颜色
    suptitle : str or None
        总标题
    filename : str or None
        保存文件名
    """
    setup_style()
    fp = get_font_properties()
    
    n_groups = len(agg_data_list)
    if colors is None:
        if n_groups <= 3:
            colors = LINE_COLORS_3[:n_groups]
        elif n_groups <= 4:
            colors = LINE_COLORS_4[:n_groups]
        else:
            colors = LINE_COLORS_5[:n_groups]
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    
    metrics = [
        ('mean_hr', 'std_hr', '疫苗犹豫率'),
        ('mean_vr', 'std_vr', '接种率'),
        ('mean_trust', 'std_trust', '未接种者平均信任度'),
    ]
    
    for row, (mean_key, std_key, ylabel) in enumerate(metrics):
        ax = axes[row]
        for i, (agg, label, color) in enumerate(zip(agg_data_list, labels, colors)):
            t = agg['time_steps']
            mean = agg[mean_key]
            std = agg[std_key]
            ax.plot(t, mean, color=color, label=label, linewidth=2.0)
            ax.fill_between(t, mean - std, mean + std, color=color, alpha=0.15)
        
        ax.set_ylabel(ylabel, fontproperties=fp, fontsize=12)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(prop=fp, loc='best', framealpha=0.9, edgecolor=COLORS['gray_light'])
    
    axes[-1].set_xlabel('时间步', fontproperties=fp, fontsize=12)
    
    if suptitle:
        fig.suptitle(suptitle, fontproperties=fp, fontsize=14, y=1.01)
    
    plt.tight_layout()
    
    if filename:
        save_figure(fig, filename)
    
    return fig


def plot_spatial_heatmap(
    grid_data,
    title=None,
    cmap=None,
    vmin=0, vmax=1,
    colorbar_label=None,
    ax=None,
    key_positions=None,
):
    """
    绘制空间分布热力图
    
    Parameters
    ----------
    grid_data : ndarray, shape=(L, L)
    title : str or None
    cmap : colormap
    vmin, vmax : float
    colorbar_label : str or None
    ax : matplotlib Axes or None
    key_positions : list of (x, y) or None
        关键节点位置, 用特殊标记显示
    """
    setup_style()
    fp = get_font_properties()
    
    if cmap is None:
        cmap = OPINION_CMAP
    
    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(7, 6))
        created_fig = True
    
    im = ax.imshow(grid_data, cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation='nearest', origin='lower')
    
    if key_positions:
        kx = [p[0] for p in key_positions]
        ky = [p[1] for p in key_positions]
        ax.scatter(ky, kx, c='black', marker='*', s=30, zorder=5, linewidths=0.5)
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if colorbar_label:
        cbar.set_label(colorbar_label, fontproperties=fp, fontsize=10)
    
    if title:
        ax.set_title(title, fontproperties=fp, fontsize=12)
    
    ax.set_xlabel('列', fontproperties=fp, fontsize=10)
    ax.set_ylabel('行', fontproperties=fp, fontsize=10)
    
    if created_fig:
        return fig
    return ax


def plot_error_bar_comparison(
    x_values,
    y_means,
    y_stds,
    x_label,
    y_label,
    color=None,
    ax=None,
    label=None,
    marker='o',
):
    """
    绘制带误差棒的比较图
    """
    setup_style()
    fp = get_font_properties()
    
    if color is None:
        color = COLORS['blue_dark']
    
    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        created_fig = True
    
    ax.errorbar(
        x_values, y_means, yerr=y_stds,
        fmt=f'{marker}-', color=color, capsize=5,
        capthick=1.5, linewidth=2.0, markersize=8,
        label=label, ecolor=color, elinewidth=1.5,
    )
    
    ax.set_xlabel(x_label, fontproperties=fp, fontsize=12)
    ax.set_ylabel(y_label, fontproperties=fp, fontsize=12)
    
    if label:
        ax.legend(prop=fp, framealpha=0.9, edgecolor=COLORS['gray_light'])
    
    if created_fig:
        return fig
    return ax
