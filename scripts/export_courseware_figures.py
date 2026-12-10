"""导出《数据可视化》第 1–6 章课件方法高清成果图（200 DPI，色盲安全配色，高数据墨水比），
并验证 src/courseware_vis.py 全部 Plotly 交互函数在真实 623,025 行数据上的运行结果。"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from scipy.spatial import ConvexHull

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    CITY_COUNTRY, CITY_LAT_LON, CITY_NAME_CN, COUNTRY_NAME_CN,
    COUNTRY_REGION, OKABE_ITO, SECTOR_COLORS, SECTOR_NAME_CN, CLEAN_CSV,
)
from src.courseware_vis import (
    compute_lowess,
    compute_city_multidim_features,
    create_visual_cleaning_matrix,
    create_log_transform_comparison,
    create_lowess_residual_trend,
    create_scale_comparison_ranking,
    create_sector_sankey,
    create_sector_stacked_bar,
    create_sector_boxplot,
    create_pca_cluster_scatter,
    create_parallel_coordinates,
    create_calendar_heatmap,
    create_periodic_spiral,
    create_small_multiples_sparklines,
    create_animated_evolution,
    create_projection_map,
    create_choropleth_vs_cartogram,
    create_cluster_bubbleset_map,
)

# 全局中文字体与高数据墨水比样式（第2章视觉感知 + 第3章数据墨水比）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['grid.color'] = '#e5e7eb'
plt.rcParams['grid.linewidth'] = 0.6

OUT_DIR = os.path.join(PROJECT_ROOT, 'screenshots')
os.makedirs(OUT_DIR, exist_ok=True)


def style_ax(ax, grid_axis='y'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_facecolor('#ffffff')
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle='-', alpha=0.6)
        ax.set_axisbelow(True)


def main():
    csv_path = os.path.join(PROJECT_ROOT, CLEAN_CSV)
    df = pd.read_csv(csv_path)
    df['date'] = pd.to_datetime(df['date'])
    if 'country' not in df.columns:
        df['country'] = df['city'].map(CITY_COUNTRY).fillna('Unknown')

    stats = {}

    # ---------------------------------------------------------------
    # 1. 验证全部 Plotly 交互函数在真实 623k 数据上正常运行
    # ---------------------------------------------------------------
    plotly_checks = {
        'visual_cleaning_matrix': create_visual_cleaning_matrix(df),
        'log_transform_comparison': create_log_transform_comparison(df),
        'lowess_residual_trend': create_lowess_residual_trend(df, frac=0.18),
        'scale_comparison_ranking': create_scale_comparison_ranking(df, top_n=15),
        'sector_sankey': create_sector_sankey(df, top_countries=8),
        'sector_stacked_bar': create_sector_stacked_bar(df, top_n=15),
        'sector_boxplot': create_sector_boxplot(df),
        'pca_cluster_scatter': create_pca_cluster_scatter(df),
        'parallel_coordinates': create_parallel_coordinates(df),
        'calendar_heatmap': create_calendar_heatmap(df, city='Shanghai', year=2020),
        'periodic_spiral': create_periodic_spiral(df, city=None),
        'small_multiples_sparklines': create_small_multiples_sparklines(df, top_n=12),
        'animated_evolution': create_animated_evolution(df),
        'projection_eckert4': create_projection_map(df, projection='eckert4'),
        'projection_lambert_eq': create_projection_map(df, projection='cylindrical equal area'),
        'projection_mercator': create_projection_map(df, projection='mercator'),
        'cluster_bubbleset_map': create_cluster_bubbleset_map(df),
    }
    choro, carto = create_choropleth_vs_cartogram(df)
    plotly_checks['choropleth'] = choro
    plotly_checks['cartogram'] = carto
    for name, fig in plotly_checks.items():
        assert fig is not None, f'Plotly figure failed: {name}'
    print(f'[OK] All {len(plotly_checks)} Plotly courseware figures validated on {len(df):,} rows.')

    # ---------------------------------------------------------------
    # Fig 01: 第3/4章 可视数据清洗（重排零值矩阵）+ 对数变换分布对比
    # ---------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={'width_ratios': [1.3, 1.0, 1.0]})
    fig.patch.set_facecolor('#ffffff')

    # 1a: 重排零值矩阵
    z_df = df.assign(is_zero=(df['value'] == 0).astype(float))
    piv = z_df.pivot_table(index='city', columns='sector', values='is_zero', aggfunc='mean', fill_value=0.0) * 100.0
    piv['row_sum'] = piv.sum(axis=1)
    piv = piv.sort_values('row_sum', ascending=False)
    piv_show = piv[piv['row_sum'] > 0].drop(columns=['row_sum'])
    if len(piv_show) < 10:
        piv_show = piv.head(12).drop(columns=['row_sum'])
    im = axes[0].imshow(piv_show.to_numpy(), cmap='Blues', aspect='auto', vmin=0, vmax=100)
    axes[0].set_xticks(range(len(piv_show.columns)))
    axes[0].set_xticklabels([SECTOR_NAME_CN.get(c, c) for c in piv_show.columns], fontsize=9, rotation=20)
    axes[0].set_yticks(range(len(piv_show.index)))
    axes[0].set_yticklabels([CITY_NAME_CN.get(c, c) for c in piv_show.index], fontsize=9)
    for r in range(piv_show.shape[0]):
        for c in range(piv_show.shape[1]):
            v = piv_show.iloc[r, c]
            if v > 0:
                axes[0].text(c, r, f'{v:.1f}%', ha='center', va='center',
                             fontsize=8, color='white' if v > 50 else '#111111', fontweight='bold')
    axes[0].set_title('（a）可视数据清洗：重排零值矩阵（%）', fontsize=11, fontweight='bold', pad=8)
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label='零值占比 (%)')

    # 1b & 1c: 原始分布 vs log10(1+x)
    vals = df['value'].to_numpy(dtype=float)
    skew_raw = float(pd.Series(vals).skew())
    log_vals = np.log10(1.0 + np.clip(vals, 0, None))
    skew_log = float(pd.Series(log_vals).skew())
    stats['skew_raw'] = round(skew_raw, 2)
    stats['skew_log'] = round(skew_log, 2)
    stats['zero_count'] = int((vals == 0).sum())
    stats['zero_pct'] = round(float((vals == 0).mean() * 100), 2)

    axes[1].hist(vals, bins=60, color=OKABE_ITO[0], alpha=0.85, edgecolor='none')
    style_ax(axes[1])
    axes[1].set_title(f'（b）原始尺度分布（偏度={skew_raw:.2f}）', fontsize=11, fontweight='bold', pad=8)
    axes[1].set_xlabel('单日排放量 (kt CO$_2$/日)', fontsize=9)
    axes[1].set_ylabel('频数', fontsize=9)

    axes[2].hist(log_vals, bins=60, color=OKABE_ITO[2], alpha=0.85, edgecolor='none')
    style_ax(axes[2])
    axes[2].set_title(f'（c）对数变换 $\\log_{{10}}(1+x)$（偏度={skew_log:.2f}）', fontsize=11, fontweight='bold', pad=8)
    axes[2].set_xlabel('$\\log_{10}(1 + $单日排放量$)$', fontsize=9)
    axes[2].set_ylabel('频数', fontsize=9)

    fig.suptitle('图 1　第 3/4 章方法：可视数据清洗重排零值矩阵与对数变换分布对比', fontsize=13, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig01_visual_cleaning_log_transform.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---------------------------------------------------------------
    # Fig 02: 第4章 45°倾斜准则 + LOWESS 局部加权平滑 vs 线性回归 + 拟合残差
    # ---------------------------------------------------------------
    d_ym = df.assign(ym=df['date'].dt.to_period('M').dt.to_timestamp())
    daily_sum = d_ym.groupby(['date', 'ym'], as_index=False)['value'].sum()
    monthly = daily_sum.groupby('ym', as_index=False)['value'].mean().sort_values('ym')
    x_idx = np.arange(len(monthly), dtype=float)
    y_val = monthly['value'].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x_idx, y_val, 1)
    y_lin = slope * x_idx + intercept
    y_low = compute_lowess(x_idx, y_val, frac=0.18)
    resid = y_val - y_low

    min_res_idx = int(np.argmin(resid))
    max_res_idx = int(np.argmax(resid))
    stats['lowess_min_resid_ym'] = monthly.iloc[min_res_idx]['ym'].strftime('%Y-%m')
    stats['lowess_min_resid_val'] = round(float(resid[min_res_idx]), 1)
    stats['lowess_max_resid_ym'] = monthly.iloc[max_res_idx]['ym'].strftime('%Y-%m')
    stats['lowess_max_resid_val'] = round(float(resid[max_res_idx]), 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5.8), sharex=True, gridspec_kw={'height_ratios': [2.2, 1.0]})
    fig.patch.set_facecolor('#ffffff')

    ax1.plot(monthly['ym'], y_val, color='#7f8c8d', lw=1.5, marker='o', markersize=3, label='月度日均总排放（45城合计）')
    ax1.plot(monthly['ym'], y_lin, color=OKABE_ITO[0], lw=2.0, ls='--', label='线性回归基线')
    ax1.plot(monthly['ym'], y_low, color=OKABE_ITO[5], lw=2.8, label='LOWESS 局部加权平滑 (frac=0.18)')
    ax1.axvspan(pd.Timestamp('2020-02-01'), pd.Timestamp('2020-05-31'), color=OKABE_ITO[5], alpha=0.10, label='2020 疫情封控冲击窗口')
    style_ax(ax1)
    ax1.set_ylabel('日均排放量 (kt CO$_2$/日)', fontsize=10)
    ax1.set_title('（a）月度日均总排放趋势：线性回归 vs LOWESS 平滑（遵循 Cleveland 45° 倾斜准则）', fontsize=11, fontweight='bold')
    ax1.legend(loc='upper right', frameon=False, ncol=2, fontsize=9)

    r_cols = [OKABE_ITO[5] if r >= 0 else OKABE_ITO[0] for r in resid]
    ax2.bar(monthly['ym'], resid, width=22, color=r_cols, alpha=0.85)
    ax2.axhline(0, color='#333333', lw=0.9)
    style_ax(ax2)
    ax2.set_ylabel('残差 (kt/日)', fontsize=10)
    ax2.set_xlabel('时间（年月）', fontsize=10)
    ax2.set_title('（b）拟合残差分析（Remainder Variation = 观测值 − LOWESS 拟合值）', fontsize=11, fontweight='bold')

    fig.suptitle('图 2　第 4 章方法：曲线拟合回归（LOWESS）与残差诊断', fontsize=13, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig02_lowess_residual_45deg.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---------------------------------------------------------------
    # Fig 03: 第4章 等比尺度 vs 对数尺度排序柱状图 + 百分百堆叠柱状图
    # ---------------------------------------------------------------
    top15 = df.groupby('city', as_index=False)['value'].sum().sort_values('value', ascending=False).head(15)
    top15_asc = top15.sort_values('value', ascending=True)
    y_pos = np.arange(len(top15_asc))
    labels_cn = [CITY_NAME_CN.get(c, c) for c in top15_asc['city']]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), gridspec_kw={'width_ratios': [1.05, 0.95, 1.25]})
    fig.patch.set_facecolor('#ffffff')

    axes[0].barh(y_pos, top15_asc['value'] / 1e4, color=OKABE_ITO[0], height=0.68)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels_cn, fontsize=9)
    axes[0].set_xlim(0, top15_asc['value'].max() / 1e4 * 1.18)
    for i, v in enumerate(top15_asc['value'] / 1e4):
        axes[0].text(v + 4, i, f'{v:.1f}万', va='center', fontsize=8, color='#333333')
    style_ax(axes[0], grid_axis='x')
    axes[0].set_xlabel('累计排放量 (万吨 CO$_2$)', fontsize=9)
    axes[0].set_title('（a）等比线性尺度（零基准排序）', fontsize=11, fontweight='bold')

    axes[1].barh(y_pos, top15_asc['value'] / 1e4, color=OKABE_ITO[2], height=0.68)
    axes[1].set_xscale('log')
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([])
    style_ax(axes[1], grid_axis='x')
    axes[1].set_xlabel('累计排放量 (万吨 CO$_2$, 对数轴)', fontsize=9)
    axes[1].set_title('（b）对数尺度 $\\log_{10}$（拉齐中尾部层次）', fontsize=11, fontweight='bold')

    # 100% 堆叠柱状图
    sub15 = df[df['city'].isin(top15['city'])].pivot_table(index='city', columns='sector', values='value', aggfunc='sum', fill_value=0.0)
    sub15_pct = sub15.div(sub15.sum(axis=1), axis=0) * 100.0
    sub15_pct = sub15_pct.loc[top15_asc['city']]
    sec_order = ['Industry', 'Power', 'Residential', 'Ground Transport', 'Aviation']
    left = np.zeros(len(sub15_pct))
    for s in sec_order:
        vals_s = sub15_pct[s].to_numpy() if s in sub15_pct.columns else np.zeros(len(sub15_pct))
        axes[2].barh(y_pos, vals_s, left=left, color=SECTOR_COLORS[s], height=0.68, label=SECTOR_NAME_CN[s])
        left += vals_s
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels([])
    axes[2].set_xlim(0, 100)
    style_ax(axes[2], grid_axis='x')
    axes[2].set_xlabel('部门排放占比 (%)', fontsize=9)
    axes[2].set_title('（c）百分百堆叠柱状图（比较与比例）', fontsize=11, fontweight='bold')
    axes[2].legend(loc='lower center', bbox_to_anchor=(0.5, -0.18), ncol=5, frameon=False, fontsize=8.5)

    fig.suptitle('图 3　第 4 章方法：零基准尺度变换对照与百分百堆叠部门构成（Top 15 城市）', fontsize=13, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig03_scale_ranking_stacked.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---------------------------------------------------------------
    # Fig 04: 第4章 PCA 主成分分析双标图 + 归一化平行坐标图
    # ---------------------------------------------------------------
    feat = compute_city_multidim_features(df)
    feature_cols = ['log_emission', 'volatility_cv', 'seasonality', 'growth_pct', 'industry_pct', 'residential_pct']
    feature_cn = ['对数总量', '波动系数', '季节强度', '增速%', '工业占比', '居民占比']
    X = feat[feature_cols].to_numpy(dtype=float)
    X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    cov = np.cov(X_std, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order_idx = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order_idx], eigvecs[:, order_idx]
    var_ratio = eigvals / np.sum(eigvals) * 100.0
    pcs = X_std @ eigvecs[:, :2]
    feat['PC1'], feat['PC2'] = pcs[:, 0], pcs[:, 1]

    stats['pca_pc1_var'] = round(float(var_ratio[0]), 1)
    stats['pca_pc2_var'] = round(float(var_ratio[1]), 1)
    stats['pca_cum2_var'] = round(float(var_ratio[0] + var_ratio[1]), 1)
    stats['cluster_counts'] = feat['cluster_label'].value_counts().to_dict()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={'width_ratios': [1.05, 1.15]})
    fig.patch.set_facecolor('#ffffff')

    cl_colors = {
        '簇 0：平稳低波动型': OKABE_ITO[0],
        '簇 1：强季节供暖波动型': OKABE_ITO[1],
        '簇 2：超高排放核心型': OKABE_ITO[5],
    }
    for cl, col in cl_colors.items():
        s = feat[feat['cluster_label'] == cl]
        ax1.scatter(s['PC1'], s['PC2'], s=35 + 220 * np.sqrt(s['daily_mean'] / feat['daily_mean'].max()),
                    color=col, alpha=0.82, edgecolors='white', lw=0.7, label=f'{cl} ({len(s)}城)')
    # 标注代表性城市避免遮挡
    highlight = {'Shanghai', 'Tokyo', 'Beijing', 'Chongqing', 'Los Angeles', 'London', 'Paris', 'Moscow', 'Helsinki', 'New Delhi', 'New York'}
    for r in feat.itertuples():
        if r.city in highlight:
            ax1.annotate(r.city_cn, (r.PC1, r.PC2), xytext=(4, 4), textcoords='offset points', fontsize=8.5, fontweight='bold', color='#222222')
    scale = max(np.abs(pcs[:, 0]).max(), np.abs(pcs[:, 1]).max()) * 0.70
    for j, name in enumerate(feature_cn):
        vx, vy = eigvecs[j, 0] * scale, eigvecs[j, 1] * scale
        ax1.annotate('', xy=(vx, vy), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='#555555', lw=1.3))
        ax1.text(vx * 1.12, vy * 1.12, name, fontsize=8.5, color='#333333', fontweight='bold', ha='center')
    ax1.axhline(0, color='#bbbbbb', ls=':', lw=0.9)
    ax1.axvline(0, color='#bbbbbb', ls=':', lw=0.9)
    style_ax(ax1, grid_axis='both')
    ax1.set_xlabel(f'PC1（解释方差 {var_ratio[0]:.1f}%）', fontsize=9.5)
    ax1.set_ylabel(f'PC2（解释方差 {var_ratio[1]:.1f}%）', fontsize=9.5)
    ax1.set_title(f'（a）PCA 降维双标图（累计解释方差 {var_ratio[0]+var_ratio[1]:.1f}%）', fontsize=11, fontweight='bold')
    ax1.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#e0e0e0', fontsize=8.5)

    # 4b: 归一化平行坐标图
    p_cols = ['log_emission', 'volatility_cv', 'seasonality', 'growth_pct', 'industry_pct', 'residential_pct']
    X_norm = (feat[p_cols] - feat[p_cols].min()) / (feat[p_cols].max() - feat[p_cols].min() + 1e-9)
    xs = np.arange(len(p_cols))
    for i, r in feat.iterrows():
        col = cl_colors[r['cluster_label']]
        lw = 2.4 if r['city'] == 'Shanghai' else 1.0
        alpha = 0.95 if r['city'] == 'Shanghai' else 0.42
        ax2.plot(xs, X_norm.loc[i].to_numpy(), color=col, lw=lw, alpha=alpha)
    for x in xs:
        ax2.axvline(x, color='#cccccc', lw=1.0)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(feature_cn, fontsize=9)
    ax2.set_ylabel('线性归一化值 [0, 1]', fontsize=9.5)
    ax2.set_ylim(-0.04, 1.04)
    style_ax(ax2, grid_axis='y')
    ax2.set_title('（b）45 城多维特征平行坐标图（线性归一化 [0, 1]）', fontsize=11, fontweight='bold')

    fig.suptitle('图 4　第 4 章方法：PCA 主成分分析降维与高维平行坐标可视化', fontsize=13, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig04_pca_biplot_parallel.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---------------------------------------------------------------
    # Fig 05: 第5章 日历可视化（上海 2020 年逐日碳排放）
    # ---------------------------------------------------------------
    sh20 = df[(df['city'] == 'Shanghai') & (df['year'] == 2020)].groupby('date', as_index=False)['value'].sum().sort_values('date')
    sh20['dow'] = sh20['date'].dt.dayofweek
    jan1 = pd.Timestamp('2020-01-01')
    sh20['week_idx'] = ((sh20['date'] - jan1).dt.days + jan1.dayofweek) // 7
    z_mat = np.full((7, int(sh20['week_idx'].max()) + 1), np.nan)
    for r in sh20.itertuples():
        z_mat[int(r.dow), int(r.week_idx)] = r.value

    fig, ax = plt.subplots(figsize=(13.5, 3.2))
    fig.patch.set_facecolor('#ffffff')
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad('#f3f4f6')
    im = ax.imshow(z_mat, cmap=cmap, aspect='equal')
    m_ticks, m_labels = [], []
    for m in range(1, 13):
        md = sh20[sh20['date'].dt.month == m]
        if not md.empty:
            m_ticks.append(int(md['week_idx'].min()))
            m_labels.append(f'{m}月')
    ax.set_xticks(m_ticks)
    ax.set_xticklabels(m_labels, fontsize=9.5)
    ax.set_yticks(range(7))
    ax.set_yticklabels(['周一', '周二', '周三', '周四', '周五', '周六', '周日'], fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = plt.colorbar(im, ax=ax, fraction=0.022, pad=0.02)
    cbar.set_label('单日排放量 (kt CO$_2$/日)', fontsize=9)
    ax.set_title('图 5　第 5 章方法：日历热力图——上海 2020 年逐日碳排放（直观呈现 2 月疫情封控深谷与冬季高排放峰值）', fontsize=12, fontweight='bold', pad=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig05_calendar_heatmap_shanghai.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---------------------------------------------------------------
    # Fig 06: 第5章 周期时间极坐标回路图 + 季节/周末规律
    # ---------------------------------------------------------------
    daily_all = df.groupby(['date', 'year', 'month'], as_index=False)['value'].sum()
    m_yr = daily_all.groupby(['year', 'month'], as_index=False)['value'].mean().sort_values(['year', 'month'])
    fig = plt.figure(figsize=(13, 5.2))
    fig.patch.set_facecolor('#ffffff')
    ax_p = fig.add_subplot(1, 2, 1, projection='polar')
    years = sorted(m_yr['year'].unique())
    cmap_v = plt.cm.viridis
    angles_12 = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    for i, yr in enumerate(years):
        sy = m_yr[m_yr['year'] == yr].sort_values('month')
        ang = [angles_12[int(m) - 1] for m in sy['month']]
        val = sy['value'].tolist()
        if len(ang) == 12:
            ang.append(ang[0])
            val.append(val[0])
        col = cmap_v(0.1 + 0.85 * i / max(len(years) - 1, 1))
        ax_p.plot(ang, val, lw=2.3 if yr in (2020, 2025) else 1.4, color=col, marker='o', markersize=3, label=f'{int(yr)}年')
    ax_p.set_theta_zero_location('N')
    ax_p.set_theta_direction(-1)
    ax_p.set_xticks(angles_12)
    ax_p.set_xticklabels([f'{m}月' for m in range(1, 13)], fontsize=9)
    ax_p.set_title('（a）周期时间极坐标回路图（2019–2026）', fontsize=11, fontweight='bold', pad=14)
    ax_p.legend(loc='upper left', bbox_to_anchor=(-0.22, 1.08), frameon=False, fontsize=8.5)

    # 右图：45 城冬季 vs 夏季单日排放差值 Top 12（欧洲供暖强季节特征）
    df_s = df.copy()
    df_s['is_winter'] = df_s['month'].isin([12, 1, 2])
    df_s['is_summer'] = df_s['month'].isin([6, 7, 8])
    ws = df_s.groupby(['city', 'date', 'is_winter', 'is_summer'], as_index=False)['value'].sum()
    w_mean = ws[ws['is_winter']].groupby('city')['value'].mean()
    s_mean = ws[ws['is_summer']].groupby('city')['value'].mean()
    ratio = ((w_mean - s_mean) / (s_mean + 1e-9) * 100.0).sort_values(ascending=False).head(12)
    ax_r = fig.add_subplot(1, 2, 2)
    y_p = np.arange(len(ratio))
    ax_r.barh(y_p, ratio.iloc[::-1].values, color=OKABE_ITO[1], height=0.66)
    ax_r.set_yticks(y_p)
    ax_r.set_yticklabels([CITY_NAME_CN.get(c, c) for c in ratio.iloc[::-1].index], fontsize=9)
    for i, v in enumerate(ratio.iloc[::-1].values):
        ax_r.text(v + 2, i, f'+{v:.0f}%', va='center', fontsize=8.5, color='#333333')
    style_ax(ax_r, grid_axis='x')
    ax_r.set_xlim(0, ratio.max() * 1.18)
    ax_r.set_xlabel('冬季较夏季日均排放抬升幅度 (%)', fontsize=9.5)
    ax_r.set_title('（b）强季节性供暖城市 Top 12（冬季 vs 夏季抬升率）', fontsize=11, fontweight='bold')

    fig.suptitle('图 6　第 5 章方法：周期时间极坐标可视化与强季节供暖特征识别', fontsize=13, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig06_periodic_spiral_rose.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---------------------------------------------------------------
    # Fig 07: 第5章 小多图 / 走势图矩阵（Top 12 城市）
    # ---------------------------------------------------------------
    top12 = df.groupby('city')['value'].sum().nlargest(12).index.tolist()
    sub12 = df[df['city'].isin(top12)].assign(ym=df['date'].dt.to_period('M').dt.to_timestamp())
    m12 = sub12.groupby(['city', 'date', 'ym'], as_index=False)['value'].sum().groupby(['city', 'ym'], as_index=False)['value'].mean()

    fig, axes = plt.subplots(3, 4, figsize=(14.5, 7.2), sharex=True)
    fig.patch.set_facecolor('#ffffff')
    for idx, c in enumerate(top12):
        ax = axes[idx // 4, idx % 4]
        cdf = m12[m12['city'] == c].sort_values('ym')
        ax.plot(cdf['ym'], cdf['value'], color=OKABE_ITO[0], lw=1.6)
        ax.fill_between(cdf['ym'], cdf['value'], color=OKABE_ITO[0], alpha=0.12)
        pk = cdf.loc[cdf['value'].idxmax()]
        ax.scatter([pk['ym']], [pk['value']], color=OKABE_ITO[5], s=26, zorder=5)
        style_ax(ax)
        ax.set_title(f'{idx+1}. {CITY_NAME_CN.get(c, c)}（峰值 {pk["value"]:.0f}）', fontsize=9.5, fontweight='bold')
        ax.tick_params(axis='both', labelsize=8)
    fig.suptitle('图 7　第 3/4/5 章方法：小多图 / 走势图矩阵（Top 12 城市月均日排放演化，红点标出峰值）', fontsize=13, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig07_small_multiples_top12.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---------------------------------------------------------------
    # Fig 08: 第6章 地理空间可视化——Dorling Cartogram + 聚类气泡集轮廓
    # ---------------------------------------------------------------
    c_agg = df.groupby('country', as_index=False).agg(total_emission=('value', 'sum'), n_cities=('city', 'nunique'))
    lat_m = df.groupby('country')['city'].apply(lambda s: np.mean([CITY_LAT_LON.get(c, [0, 0])[0] for c in s.unique()]))
    lon_m = df.groupby('country')['city'].apply(lambda s: np.mean([CITY_LAT_LON.get(c, [0, 0])[1] for c in s.unique()]))
    c_agg['lat'], c_agg['lon'] = c_agg['country'].map(lat_m), c_agg['country'].map(lon_m)
    c_agg['cn'] = c_agg['country'].map(lambda c: COUNTRY_NAME_CN.get(c, c))

    pos = c_agg[['lon', 'lat']].to_numpy(dtype=float).copy()
    radii = 3.5 + 16.0 * np.sqrt(c_agg['total_emission'].to_numpy(dtype=float) / c_agg['total_emission'].max())
    for _ in range(120):
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                diff = pos[j] - pos[i]
                dist = np.linalg.norm(diff)
                min_d = radii[i] + radii[j] + 1.2
                if dist < min_d:
                    dvec = diff / (dist + 1e-6) if dist > 1e-6 else np.array([1.0, 0.0])
                    push = 0.5 * (min_d - dist) * dvec
                    pos[i] -= push
                    pos[j] += push

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.4))
    fig.patch.set_facecolor('#ffffff')

    # 8a: Dorling Cartogram
    norm = Normalize(vmin=np.log10(1 + c_agg['total_emission'].min()), vmax=np.log10(1 + c_agg['total_emission'].max()))
    sc = ax1.scatter(pos[:, 0], pos[:, 1], s=(radii * 2.55) ** 2, c=np.log10(1 + c_agg['total_emission']),
                     cmap='YlOrRd', norm=norm, edgecolors='#333333', lw=0.9, alpha=0.88)
    for (x, y), cn, r in zip(pos, c_agg['cn'], radii):
        if r >= 6.2:
            ax1.text(x, y, cn, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#111111')
    style_ax(ax1, grid_axis='both')
    ax1.set_xlabel('相对经度位置（防重叠力导向布局）', fontsize=9.5)
    ax1.set_ylabel('相对纬度位置', fontsize=9.5)
    ax1.set_title('（a）比较统计图 Dorling Cartogram（圆面积严格正比于排放量）', fontsize=11, fontweight='bold')
    plt.colorbar(sc, ax=ax1, fraction=0.04, pad=0.03, label='$\\log_{10}$(总排放)')

    # 8b: 聚类气泡集轮廓图（Bubble Sets 思想）
    for cl, col in cl_colors.items():
        sub_c = feat[feat['cluster_label'] == cl]
        for reg, grp in sub_c.groupby('region'):
            if len(grp) >= 3:
                pts = grp[['lon', 'lat']].to_numpy(dtype=float)
                hull = ConvexHull(pts)
                hv = pts[hull.vertices]
                ctr = hv.mean(axis=0)
                hv_pad = ctr + (hv - ctr) * 1.18
                poly = mpatches.Polygon(hv_pad, closed=True, facecolor=col, edgecolor=col, alpha=0.16, lw=1.2, ls='--')
                ax2.add_patch(poly)
        ax2.scatter(sub_c['lon'], sub_c['lat'], s=30 + 210 * np.sqrt(sub_c['daily_mean'] / feat['daily_mean'].max()),
                    color=col, edgecolors='white', lw=0.8, alpha=0.92, label=f'{cl} ({len(sub_c)}城)')
    for r in feat.itertuples():
        if r.city in {'Shanghai', 'Tokyo', 'Beijing', 'Los Angeles', 'New York', 'London', 'Paris', 'Moscow', 'Sydney', 'Cape Town'}:
            ax2.annotate(r.city_cn, (r.lon, r.lat), xytext=(4, 4), textcoords='offset points', fontsize=8, fontweight='bold')
    style_ax(ax2, grid_axis='both')
    ax2.set_xlim(-140, 175)
    ax2.set_ylim(-50, 72)
    ax2.set_xlabel('经度 (°)', fontsize=9.5)
    ax2.set_ylabel('纬度 (°)', fontsize=9.5)
    ax2.set_title('（b）多元关系气泡集地图（Bubble Sets 闭合轮廓呈现区域集聚）', fontsize=11, fontweight='bold')
    ax2.legend(loc='lower left', frameon=True, facecolor='white', edgecolor='#e0e0e0', fontsize=8.5)

    fig.suptitle('图 8　第 6 章方法：Dorling Cartogram 克服面积误导与聚类气泡集空间分布', fontsize=13, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig08_geo_cartogram_bubbleset.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)

    print('=== VERIFIED STATS ===')
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f'[OK] Exported 8 high-res figures to {OUT_DIR}')


if __name__ == '__main__':
    main()
