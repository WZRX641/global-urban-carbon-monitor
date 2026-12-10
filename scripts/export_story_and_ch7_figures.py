"""导出 2 张新增高清成果图（200 DPI）：
- fig09_data_detective_stories.png（4 个真实数据侦探故事破案现场）
- fig10_ch7_highdim_radviz_mds_mosaic.png（第 7 章 MDS + RadViz + 马赛克图）
并验证全部 11 个新增 Plotly 交互函数在真实 623,025 行数据上正常运行。"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    CITY_COUNTRY, CITY_NAME_CN, COUNTRY_REGION,
    OKABE_ITO, SECTOR_COLORS, SECTOR_NAME_CN, CLEAN_CSV,
)
from src.courseware_vis import compute_city_multidim_features
from src.story_and_highdim import (
    create_story_anomaly_radar, create_story_helsinki_aviation,
    create_story_protocol_sync, create_story_covid_domino,
    create_story_houston_freeze,
    create_ch7_mds_semantic_map, create_ch7_radviz_spring,
    create_ch7_splom, create_ch7_mosaic_plot,
    create_ch7_star_radar, create_ch7_dust_and_magnet,
)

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
    df = pd.read_csv(os.path.join(PROJECT_ROOT, CLEAN_CSV))
    df['date'] = pd.to_datetime(df['date'])
    if 'country' not in df.columns:
        df['country'] = df['city'].map(CITY_COUNTRY).fillna('Unknown')

    # 1. 验证 11 个新增 Plotly 交互函数在真实 623k 数据上零报错
    checks = {
        'anomaly_radar': create_story_anomaly_radar(df, 3.5),
        'helsinki_aviation': create_story_helsinki_aviation(df),
        'protocol_sync': create_story_protocol_sync(df),
        'covid_domino': create_story_covid_domino(df),
        'houston_freeze': create_story_houston_freeze(df),
        'ch7_mds': create_ch7_mds_semantic_map(df),
        'ch7_radviz': create_ch7_radviz_spring(df),
        'ch7_splom': create_ch7_splom(df),
        'ch7_mosaic': create_ch7_mosaic_plot(df),
        'ch7_star': create_ch7_star_radar(df),
        'ch7_dust_magnet': create_ch7_dust_and_magnet(df),
    }
    for k, f in checks.items():
        assert f is not None, f'Failed: {k}'
    print(f'[OK] All {len(checks)} story & Ch7 Plotly figures validated on {len(df):,} rows.')

    # ---------------------------------------------------------------
    # Fig 09: 数据侦探 4 大真实故事破案现场
    # ---------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.6))
    fig.patch.set_facecolor('#ffffff')

    # (a) 赫尔辛基航空 2022 飙升
    ax = axes[0, 0]
    hel = df[(df['city'] == 'Helsinki') & (df['date'] >= '2021-11-01') & (df['date'] <= '2022-06-15')]
    hpiv = hel.pivot_table(index='date', columns='sector', values='value', aggfunc='sum', fill_value=0.0).sort_index()
    secs = ['Aviation', 'Residential', 'Ground Transport', 'Power', 'Industry']
    ys = [hpiv[s].to_numpy() if s in hpiv.columns else np.zeros(len(hpiv)) for s in secs]
    ax.stackplot(hpiv.index, ys, labels=[SECTOR_NAME_CN[s] for s in secs], colors=[SECTOR_COLORS[s] for s in secs], alpha=0.88)
    ax.annotate('2022-04-04 峰值 98.0 kt (+505.9%)\n航空单部门 85.3 kt (26x 常态, z=+9.51)',
                xy=(pd.Timestamp('2022-04-04'), 96), xytext=(pd.Timestamp('2021-11-15'), 78),
                arrowprops=dict(arrowstyle='->', color='#222', lw=1.2),
                fontsize=8.5, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#CC79A7'))
    style_ax(ax)
    ax.set_ylabel('单日排放 (kt CO$_2$/日)', fontsize=9)
    ax.set_title('（a）故事一：赫尔辛基航空“幽灵飙升”（2022 俄乌领空冲击）', fontsize=10.5, fontweight='bold')
    ax.legend(loc='upper right', frameon=False, fontsize=8, ncol=2)

    # (b) 破译协议：全美 6 城 2025-02-20 同日同频脉冲
    ax = axes[0, 1]
    ind = df[df['sector'] == 'Industry'].copy()
    ind['z'] = (ind['value'] - ind.groupby('city')['value'].transform('mean')) / ind.groupby('city')['value'].transform('std')
    us6 = ['Houston', 'San Francisco', 'Chicago', 'Los Angeles', 'New York', 'Washington']
    us_sub = ind[(ind['city'].isin(us6)) & (ind['date'] >= '2025-01-20') & (ind['date'] <= '2025-03-10')]
    for i, c in enumerate(us6):
        cdf = us_sub[us_sub['city'] == c].sort_values('date')
        ax.plot(cdf['date'], cdf['z'], lw=1.6, color=OKABE_ITO[i], label=CITY_NAME_CN[c], alpha=0.85)
    ax.annotate('2025-02-20 全美 6 城同日跳至 z≈+5.0\n揭示“国家工业指数×城市权重”协议机制',
                xy=(pd.Timestamp('2025-02-20'), 5.0), xytext=(pd.Timestamp('2025-01-22'), 4.0),
                arrowprops=dict(arrowstyle='->', color='#D55E00', lw=1.3),
                fontsize=8.5, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#D55E00'))
    style_ax(ax)
    ax.set_ylabel('工业部门日排放 z-score', fontsize=9)
    ax.set_title('（b）故事二：破译数据协议（Protocol）——全美 6 城零时差脉冲', fontsize=10.5, fontweight='bold')
    ax.legend(loc='lower right', frameon=False, fontsize=8, ncol=3)

    # (c) 2020 全球封控多米诺
    ax = axes[1, 0]
    c5 = ['Shanghai', 'New Delhi', 'New York', 'London', 'Paris']
    sub20 = df[(df['city'].isin(c5)) & (df['year'] == 2020)].groupby(['city', 'date'], as_index=False)['value'].sum()
    base19 = df[(df['city'].isin(c5)) & (df['year'] == 2019)].groupby('city')['value'].sum() / 365.0
    sub20['rel'] = (sub20['value'] / sub20['city'].map(base19) - 1.0) * 100.0
    for i, c in enumerate(c5):
        cdf = sub20[(sub20['city'] == c) & (sub20['date'] <= '2020-07-10')].sort_values('date')
        cdf['s7'] = cdf['rel'].rolling(7, min_periods=1, center=True).mean()
        ax.plot(cdf['date'], cdf['s7'], lw=1.9, color=OKABE_ITO[i], label=CITY_NAME_CN[c])
    ax.axhline(0, color='#666', ls='--', lw=0.9)
    ax.annotate('① 上海 2月触底', xy=(pd.Timestamp('2020-02-11'), -32), xytext=(pd.Timestamp('2020-01-10'), -52),
                arrowprops=dict(arrowstyle='->', color='#333', lw=1), fontsize=8.5, fontweight='bold')
    ax.annotate('② 新德里 4月腰斩', xy=(pd.Timestamp('2020-04-13'), -48), xytext=(pd.Timestamp('2020-03-01'), -62),
                arrowprops=dict(arrowstyle='->', color='#333', lw=1), fontsize=8.5, fontweight='bold')
    ax.annotate('③ 欧美 5月初触底', xy=(pd.Timestamp('2020-05-08'), -52), xytext=(pd.Timestamp('2020-05-18'), -60),
                arrowprops=dict(arrowstyle='->', color='#333', lw=1), fontsize=8.5, fontweight='bold')
    style_ax(ax)
    ax.set_ylabel('较 2019 均值变化 (%, 7日均)', fontsize=9)
    ax.set_title('（c）故事四：2020 全球封控“多米诺骨牌”（东亚→南亚→欧美）', fontsize=10.5, fontweight='bold')
    ax.legend(loc='upper right', frameon=False, fontsize=8, ncol=3)

    # (d) 休斯顿 2021-02 德州冰风暴乌里
    ax = axes[1, 1]
    hou = df[(df['city'] == 'Houston') & (df['date'] >= '2021-01-20') & (df['date'] <= '2021-03-15')].groupby('date', as_index=False)['value'].sum()
    h_avg = df[df['city'] == 'Houston'].groupby('date')['value'].sum().mean()
    ax.plot(hou['date'], hou['value'], color=OKABE_ITO[0], lw=2.1, marker='o', markersize=3.5)
    ax.axhline(h_avg, color='#666', ls='--', lw=1.0, label=f'休斯顿长期均值 ({h_avg:.1f} kt)')
    ax.axvspan(pd.Timestamp('2021-02-12'), pd.Timestamp('2021-02-20'), color=OKABE_ITO[0], alpha=0.10, label='冰风暴 Uri 寒潮窗口')
    ax.annotate('2021-02-13 +45.4%\n(279.7 kt 紧急供暖)', xy=(pd.Timestamp('2021-02-13'), 279.7),
                xytext=(pd.Timestamp('2021-01-22'), 268), arrowprops=dict(arrowstyle='->', color='#D55E00', lw=1.2),
                fontsize=8.5, fontweight='bold')
    ax.annotate('风暴后 −26.7%\n(电网崩溃停产)', xy=(pd.Timestamp('2021-02-28'), 141.1),
                xytext=(pd.Timestamp('2021-02-22'), 155), arrowprops=dict(arrowstyle='->', color='#0072B2', lw=1.2),
                fontsize=8.5, fontweight='bold')
    style_ax(ax)
    ax.set_ylabel('单日排放 (kt CO$_2$/日)', fontsize=9)
    ax.set_title('（d）故事五：德州冰风暴“乌里”心电图（休斯顿 2021 年 2 月）', fontsize=10.5, fontweight='bold')
    ax.legend(loc='upper right', frameon=False, fontsize=8)

    fig.suptitle('图 9　数据侦探叙事创新：从 623,025 条碳排放协议记录中破译的真实世界事件', fontsize=13.5, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig09_data_detective_stories.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---------------------------------------------------------------
    # Fig 10: 第 7 章高维数据可视化（MDS + RadViz + 马赛克图）
    # ---------------------------------------------------------------
    feat = compute_city_multidim_features(df)
    sec_cols = ['industry_pct', 'power_pct', 'residential_pct', 'transport_pct', 'aviation_pct']
    M = feat[sec_cols].to_numpy(dtype=float)

    # MDS
    norms = np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
    D = np.sqrt(np.maximum(0.0, 1.0 - np.clip((M @ M.T) / (norms @ norms.T), -1.0, 1.0)))
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    ev, evec = np.linalg.eigh(B)
    idx = np.argsort(ev)[::-1]
    coords = evec[:, idx[:2]] * np.sqrt(np.maximum(ev[idx[:2]], 0.0))
    d_proj = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    triu = np.triu_indices(n, k=1)
    stress = float(np.sqrt(np.sum((d_proj[triu] - D[triu]) ** 2) / (np.sum(D[triu] ** 2) + 1e-12)))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={'width_ratios': [1.05, 1.05, 1.1]})
    fig.patch.set_facecolor('#ffffff')

    # 10a: MDS
    dom_idx = np.argmax(M, axis=1)
    dom_names = ['工业主导', '电力主导', '居民主导', '地面交通主导', '航空主导']
    for di in sorted(set(dom_idx)):
        m = dom_idx == di
        axes[0].scatter(coords[m, 0], coords[m, 1],
                        s=35 + 190 * np.sqrt(feat['daily_mean'].to_numpy()[m] / feat['daily_mean'].max()),
                        color=OKABE_ITO[di], alpha=0.85, edgecolors='white', lw=0.7, label=dom_names[di])
    for i, r in feat.iterrows():
        if r['city'] in {'Shanghai', 'Tokyo', 'Beijing', 'Los Angeles', 'Paris', 'London', 'Moscow', 'New York', 'New Delhi', 'Chongqing'}:
            axes[0].annotate(r['city_cn'], (coords[i, 0], coords[i, 1]), xytext=(4, 3), textcoords='offset points', fontsize=8, fontweight='bold')
    style_ax(axes[0], grid_axis='both')
    axes[0].set_xlabel('MDS 语义维度 1', fontsize=9)
    axes[0].set_ylabel('MDS 语义维度 2', fontsize=9)
    axes[0].set_title(f'（a）MDS 部门余弦语义空间（Stress={stress:.3f}）', fontsize=10.5, fontweight='bold')
    axes[0].legend(loc='lower right', frameon=True, facecolor='white', fontsize=8)

    # 10b: RadViz 弹簧径向布局
    angles = np.linspace(0, 2 * np.pi, 5, endpoint=False) + np.pi / 2
    anchors = np.column_stack([np.cos(angles), np.sin(angles)])
    V_norm = (M - M.min(axis=0)) / (M.max(axis=0) - M.min(axis=0) + 1e-9)
    rpos = (V_norm @ anchors) / (V_norm.sum(axis=1, keepdims=True) + 1e-9)
    th = np.linspace(0, 2 * np.pi, 180)
    axes[1].plot(np.cos(th), np.sin(th), color='#cccccc', lw=1.3)
    regions = sorted(feat['region'].unique())
    for ri, reg in enumerate(regions):
        m = (feat['region'] == reg).to_numpy()
        axes[1].scatter(rpos[m, 0], rpos[m, 1],
                        s=35 + 180 * np.sqrt(feat['daily_mean'].to_numpy()[m] / feat['daily_mean'].max()),
                        color=OKABE_ITO[ri % len(OKABE_ITO)], alpha=0.85, edgecolors='white', lw=0.7, label=reg)
    anchor_cn = ['工业', '电力', '居民部门', '地面交通', '航空']
    for j, lbl in enumerate(anchor_cn):
        axes[1].scatter([anchors[j, 0]], [anchors[j, 1]], s=85, marker='D', color=SECTOR_COLORS[lbl], edgecolors='#222', lw=0.9, zorder=6)
        axes[1].text(anchors[j, 0] * 1.15, anchors[j, 1] * 1.15, lbl, ha='center', va='center', fontsize=9, fontweight='bold', color='#1B365D')
    axes[1].set_xlim(-1.32, 1.32)
    axes[1].set_ylim(-1.32, 1.32)
    axes[1].set_aspect('equal')
    axes[1].axis('off')
    axes[1].set_title('（b）RadViz 弹簧径向布局（第 7 章 P60–61）', fontsize=10.5, fontweight='bold')
    axes[1].legend(loc='lower center', bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=8)

    # 10c: 马赛克图 Mosaic Plot
    d_reg = df.assign(region=df['country'].map(lambda c: COUNTRY_REGION.get(c, '其他')))
    piv = d_reg.pivot_table(index='region', columns='sector', values='value', aggfunc='sum', fill_value=0.0)
    reg_tot = piv.sum(axis=1).sort_values(ascending=False)
    piv = piv.loc[reg_tot.index]
    widths = (reg_tot / reg_tot.sum() * 100.0).to_numpy()
    lefts = np.cumsum(widths) - widths
    sec_order = ['Industry', 'Power', 'Residential', 'Ground Transport', 'Aviation']
    bottoms = np.zeros(len(piv))
    for s in sec_order:
        pcts = (piv[s] / reg_tot * 100.0).to_numpy()
        axes[2].bar(lefts, pcts, width=widths * 0.98, bottom=bottoms, align='edge',
                    color=SECTOR_COLORS[s], edgecolor='white', lw=0.7, label=SECTOR_NAME_CN[s])
        bottoms += pcts
    axes[2].set_xticks(lefts + widths / 2)
    axes[2].set_xticklabels([f'{r}\n({w:.1f}%)' for r, w in zip(piv.index, widths)], fontsize=8.5)
    axes[2].set_xlim(0, 100)
    axes[2].set_ylim(0, 100)
    style_ax(axes[2], grid_axis='y')
    axes[2].set_ylabel('大区内部门构成占比 (%)', fontsize=9)
    axes[2].set_title('（c）马赛克图（第 7 章 P121，面积 ∝ 排放量）', fontsize=10.5, fontweight='bold')
    axes[2].legend(loc='lower center', bbox_to_anchor=(0.5, -0.22), ncol=5, frameon=False, fontsize=8)

    fig.suptitle('图 10　第 7 章高维数据可视化方法：MDS 语义降维、RadViz 弹簧布局与马赛克图', fontsize=13.5, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig10_ch7_highdim_radviz_mds_mosaic.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)

    print(f'[OK] Exported fig09 & fig10 (MDS Stress={stress:.3f}) to {OUT_DIR}')


if __name__ == '__main__':
    main()
