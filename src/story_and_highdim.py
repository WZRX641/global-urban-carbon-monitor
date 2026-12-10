"""全球城市碳排放异常监测与高维特征分析视图模块（终末地暗色战术风格，零遮挡优化）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import (
    CITY_NAME_CN,
    COUNTRY_REGION,
    SECTOR_NAME_CN,
)
from src.courseware_vis import (
    ENDFIELD_CYAN,
    ENDFIELD_DISCRETE,
    ENDFIELD_GRID,
    ENDFIELD_HEAT,
    ENDFIELD_MUTED,
    ENDFIELD_ORANGE,
    ENDFIELD_PLOT,
    ENDFIELD_SECTOR_COLORS,
    ENDFIELD_YELLOW,
    apply_high_data_ink,
    compute_city_multidim_features,
    select_non_overlapping_labels,
    _ensure_country,
)

LANDMARK_CITIES = {
    'Shanghai', 'Tokyo', 'Beijing', 'Chongqing', 'Los Angeles',
    'New York', 'London', 'Paris', 'Moscow', 'Helsinki', 'New Delhi', 'Sydney',
}


# =====================================================================
# 异常脉冲监测视图（纯数据领域表达）
# =====================================================================

def create_story_anomaly_radar(df: pd.DataFrame, z_threshold: float = 3.5) -> go.Figure | None:
    """全量单日异常脉冲监测（按月取各城极值 + 精简点径，彻底消除 260+ 重叠圆团）。"""
    if df is None or df.empty:
        return None
    data = _ensure_country(df)
    daily = data.groupby(['city', 'country', 'date'], as_index=False)['value'].sum()
    daily['c_mean'] = daily.groupby('city')['value'].transform('mean')
    daily['c_std'] = daily.groupby('city')['value'].transform('std').replace(0, np.nan)
    daily['z'] = (daily['value'] - daily['c_mean']) / daily['c_std']
    daily['pct'] = (daily['value'] / daily['c_mean'] - 1.0) * 100.0

    anoms = daily[daily['z'].abs() >= z_threshold].copy()
    if anoms.empty:
        anoms = daily.reindex(daily['z'].abs().nlargest(50).index).copy()
    total_anoms = len(anoms)
    # 同一城市同一月内仅保留 |z| 最极端的代表性峰值日，既保真又彻底消除密集重叠
    anoms['ym'] = anoms['date'].dt.to_period('M')
    anoms['abs_z'] = anoms['z'].abs()
    anoms = anoms.sort_values('abs_z', ascending=False).drop_duplicates(['city', 'ym']).sort_values('date')

    anoms['city_cn'] = anoms['city'].map(lambda c: CITY_NAME_CN.get(c, c))
    anoms['kind'] = np.where(anoms['z'] >= 0, '异常飙升 (+z)', '异常骤降 (-z)')

    fig = px.scatter(
        anoms,
        x='date', y='z',
        size='abs_z',
        size_max=13,
        color='kind',
        color_discrete_map={'异常飙升 (+z)': ENDFIELD_ORANGE, '异常骤降 (-z)': ENDFIELD_CYAN},
        hover_name='city_cn',
        hover_data={'date': '|%Y-%m-%d', 'value': ':.1f', 'pct': ':+.1f', 'z': ':+.2f', 'abs_z': False},
        labels={'date': '监测日期', 'z': '单日排放标准分 (z-score)', 'kind': '异常方向'},
    )
    fig.update_traces(marker=dict(opacity=0.86, line=dict(color='#0F131A', width=0.7)))
    fig.add_hline(y=z_threshold, line_dash='dot', line_color=ENDFIELD_ORANGE, opacity=0.65)
    fig.add_hline(y=-z_threshold, line_dash='dot', line_color=ENDFIELD_CYAN, opacity=0.65)
    fig.add_hline(y=0, line_color='#475569', line_width=0.9)

    key_marks = [
        ('Helsinki', '2022-04-04', '赫尔辛基 +506% (z=+8.2)', 0, -24),
        ('Shanghai', '2024-02-13', '上海 −39.2% (z=−4.6)', 0, 24),
    ]
    for city, dt_str, text, ax_off, ay_off in key_marks:
        hit = anoms[(anoms['city'] == city) & (anoms['date'] == pd.Timestamp(dt_str))]
        if not hit.empty:
            r = hit.iloc[0]
            fig.add_annotation(
                x=r['date'], y=r['z'], text=f'<b>{text}</b>',
                showarrow=True, arrowhead=2, ax=ax_off, ay=ay_off,
                font=dict(size=10, color='#F8FAFC'),
                bgcolor='rgba(20,25,34,0.92)', bordercolor=ENDFIELD_YELLOW,
            )

    apply_high_data_ink(
        fig,
        title=f'单日排放异常脉冲监测（标准分 |z| ≥ {z_threshold:.1f}，按城月峰值聚合展示 {len(anoms)} 个代表事件 / 共 {total_anoms} 日）',
        height=400,
    )
    fig.update_yaxes(range=[float(anoms['z'].min()) - 1.5, float(anoms['z'].max()) + 1.6])
    fig.update_layout(
        margin=dict(l=52, r=24, t=76, b=44),
        legend=dict(orientation='h', y=1.09, x=0.0, title_text='', font=dict(size=10.5)),
    )
    return fig


def create_story_helsinki_aviation(df: pd.DataFrame) -> go.Figure | None:
    """赫尔辛基 2022 年春季分部门单日排放监测。"""
    if df is None or df.empty:
        return None
    data = _ensure_country(df)
    sub = data[(data['city'] == 'Helsinki') & (data['date'] >= '2021-10-01') & (data['date'] <= '2022-07-01')].copy()
    if sub.empty:
        return None
    sub['sector_cn'] = sub['sector'].map(lambda s: SECTOR_NAME_CN.get(s, s))

    fig = px.area(
        sub.sort_values('date'),
        x='date', y='value', color='sector_cn',
        color_discrete_map=ENDFIELD_SECTOR_COLORS,
        labels={'date': '日期', 'value': '单日排放 (kt/日)', 'sector_cn': '部门'},
    )
    apply_high_data_ink(fig, title='赫尔辛基分部门逐日排放追踪（2021.10 – 2022.06）', height=380)
    return fig


def create_story_protocol_sync(df: pd.DataFrame) -> go.Figure | None:
    """跨城市工业排放标准化脉冲同步性监测。"""
    if df is None or df.empty:
        return None
    data = _ensure_country(df)
    ind = data[data['sector'] == 'Industry'].copy()
    if ind.empty:
        return None
    ind['mean'] = ind.groupby('city')['value'].transform('mean')
    ind['std'] = ind.groupby('city')['value'].transform('std').replace(0, np.nan)
    ind['z'] = (ind['value'] - ind['mean']) / ind['std']

    us_cities = ['Houston', 'San Francisco', 'Chicago', 'Los Angeles', 'New York', 'Washington']
    fr_cities = ['Paris', 'Lyon', 'Marseille', 'Nice']
    us_sub = ind[(ind['city'].isin(us_cities)) & (ind['date'] >= '2025-01-15') & (ind['date'] <= '2025-03-15')]
    fr_sub = ind[(ind['city'].isin(fr_cities)) & (ind['date'] >= '2026-03-01') & (ind['date'] <= '2026-05-01')]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('美国 6 城工业 z-score（2025.02）', '法国 4 城工业 z-score（2026.04）'),
        horizontal_spacing=0.10,
    )
    for i, c in enumerate(us_cities):
        cdf = us_sub[us_sub['city'] == c].sort_values('date')
        if not cdf.empty:
            fig.add_trace(go.Scatter(x=cdf['date'], y=cdf['z'], mode='lines', name=CITY_NAME_CN.get(c, c),
                                     line=dict(color=ENDFIELD_DISCRETE[i % len(ENDFIELD_DISCRETE)], width=1.8)), row=1, col=1)
    for i, c in enumerate(fr_cities):
        cdf = fr_sub[fr_sub['city'] == c].sort_values('date')
        if not cdf.empty:
            fig.add_trace(go.Scatter(x=cdf['date'], y=cdf['z'], mode='lines', name=CITY_NAME_CN.get(c, c),
                                     line=dict(color=ENDFIELD_DISCRETE[(i + 2) % len(ENDFIELD_DISCRETE)], width=1.8)), row=1, col=2)
    apply_high_data_ink(fig, title='区域工业排放脉冲同步性对比', height=380)
    return fig


def create_story_covid_domino(df: pd.DataFrame) -> go.Figure | None:
    """2020 年五大代表城市排放相对变化同步对比。"""
    if df is None or df.empty:
        return None
    data = _ensure_country(df)
    cities = ['Shanghai', 'New Delhi', 'New York', 'London', 'Paris']
    sub = data[(data['city'].isin(cities)) & (data['year'] == 2020)].copy()
    if sub.empty:
        return None
    daily = sub.groupby(['city', 'date'], as_index=False)['value'].sum().sort_values(['city', 'date'])
    base19 = data[(data['city'].isin(cities)) & (data['year'] == 2019)].groupby('city')['value'].sum() / 365.0
    daily['base'] = daily['city'].map(base19)
    daily['rel_pct'] = (daily['value'] / daily['base'] - 1.0) * 100.0
    daily['rel_7d'] = daily.groupby('city')['rel_pct'].transform(lambda s: s.rolling(7, min_periods=1, center=True).mean())
    daily['city_cn'] = daily['city'].map(lambda c: CITY_NAME_CN.get(c, c))

    fig = px.line(
        daily[daily['date'] <= '2020-07-15'],
        x='date', y='rel_7d', color='city_cn',
        color_discrete_sequence=ENDFIELD_DISCRETE,
        labels={'date': '2020 年日期', 'rel_7d': '较 2019 均值变化 (%, 7日均)', 'city_cn': '城市'},
    )
    fig.add_hline(y=0, line_dash='dash', line_color='#64748B', line_width=1)
    apply_high_data_ink(fig, title='2020 年五大代表城市排放相对变化时序对比', height=380)
    return fig


def create_story_houston_freeze(df: pd.DataFrame) -> go.Figure | None:
    """休斯顿 2021 年初极端寒潮期间单日排放追踪。"""
    if df is None or df.empty:
        return None
    data = _ensure_country(df)
    sub = data[(data['city'] == 'Houston') & (data['date'] >= '2021-01-20') & (data['date'] <= '2021-03-15')].copy()
    if sub.empty:
        return None
    daily = sub.groupby('date', as_index=False)['value'].sum().sort_values('date')
    fig = go.Figure(go.Scatter(x=daily['date'], y=daily['value'], mode='lines+markers',
                               line=dict(color=ENDFIELD_CYAN, width=2.2), marker=dict(size=5)))
    apply_high_data_ink(fig, title='休斯顿 2021 年春季单日排放波动', height=360)
    return fig


# =====================================================================
# 高维特征空间与交互引力视图（零重叠优化）
# =====================================================================

def create_ch7_mds_semantic_map(df: pd.DataFrame) -> go.Figure | None:
    """基于五部门结构余弦距离的 MDS 排放行为空间映射。"""
    feat = compute_city_multidim_features(df)
    if feat.empty or len(feat) < 3:
        return None

    sec_cols = ['industry_pct', 'power_pct', 'residential_pct', 'transport_pct', 'aviation_pct']
    M = feat[sec_cols].to_numpy(dtype=float)
    norms = np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
    cos_sim = np.clip((M @ M.T) / (norms @ norms.T), -1.0, 1.0)
    D = np.sqrt(np.maximum(0.0, 1.0 - cos_sim))

    n = D.shape[0]
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[idx[:2]], 0.0)
    coords = eigvecs[:, idx[:2]] * np.sqrt(eigvals)

    d_proj = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    triu = np.triu_indices(n, k=1)
    stress = float(np.sqrt(np.sum((d_proj[triu] - D[triu]) ** 2) / (np.sum(D[triu] ** 2) + 1e-12)))

    feat['MDS1'] = coords[:, 0]
    feat['MDS2'] = coords[:, 1]
    dom_idx = np.argmax(M, axis=1)
    dom_names = ['工业主导', '电力主导', '居民主导', '地面交通主导', '航空主导']
    feat['dominant_sector'] = [dom_names[i] for i in dom_idx]
    feat['label_show'] = select_non_overlapping_labels(
        feat['MDS1'].to_numpy(), feat['MDS2'].to_numpy(),
        feat['city_cn'].tolist(), feat['daily_mean'].to_numpy(),
        min_dist=0.18, max_labels=7,
    )

    fig = px.scatter(
        feat, x='MDS1', y='MDS2',
        color='dominant_sector',
        size='daily_mean', size_max=30,
        text='label_show',
        color_discrete_sequence=ENDFIELD_DISCRETE,
        hover_name='city_cn',
        hover_data={'label_show': False, 'country_cn': True, 'industry_pct': ':.1f', 'power_pct': ':.1f', 'residential_pct': ':.1f', 'transport_pct': ':.1f'},
        labels={'MDS1': '语义维度 1', 'MDS2': '语义维度 2', 'dominant_sector': '主导部门'},
    )
    fig.update_traces(textposition='top center', textfont=dict(size=9.5, color='#F8FAFC'))
    apply_high_data_ink(
        fig,
        title=f'MDS 部门结构语义空间（余弦距离映射，Stress={stress:.3f}）',
        height=470,
    )
    fig.update_layout(
        margin=dict(l=52, r=20, t=78, b=46),
        legend=dict(orientation='h', y=1.08, x=0.0, title_text='', font=dict(size=10)),
    )
    return fig


def create_ch7_radviz_spring(df: pd.DataFrame) -> go.Figure | None:
    """五部门弹簧锚点径向布局（RadViz）。"""
    feat = compute_city_multidim_features(df)
    if feat.empty:
        return None

    sec_cols = ['industry_pct', 'power_pct', 'residential_pct', 'transport_pct', 'aviation_pct']
    anchor_labels = ['工业', '电力', '居民部门', '地面交通', '航空']
    angles = np.linspace(0, 2 * np.pi, len(sec_cols), endpoint=False) + np.pi / 2
    anchors = np.column_stack([np.cos(angles), np.sin(angles)])

    V = feat[sec_cols].to_numpy(dtype=float)
    V_norm = (V - V.min(axis=0)) / (V.max(axis=0) - V.min(axis=0) + 1e-9)
    pos = (V_norm @ anchors) / (V_norm.sum(axis=1, keepdims=True) + 1e-9)
    feat['rx'], feat['ry'] = pos[:, 0], pos[:, 1]
    feat['label_show'] = select_non_overlapping_labels(
        feat['rx'].to_numpy(), feat['ry'].to_numpy(),
        feat['city_cn'].tolist(), feat['daily_mean'].to_numpy(),
        min_dist=0.20, avoid_pts=anchors, avoid_dist=0.18, max_labels=6,
    )

    fig = go.Figure()
    theta = np.linspace(0, 2 * np.pi, 180)
    fig.add_trace(go.Scatter(
        x=np.cos(theta), y=np.sin(theta), mode='lines',
        line=dict(color='rgba(148,163,184,0.35)', width=1.4), showlegend=False, hoverinfo='skip',
    ))

    regions = sorted(feat['region'].unique())
    for i, reg in enumerate(regions):
        s = feat[feat['region'] == reg]
        fig.add_trace(go.Scatter(
            x=s['rx'], y=s['ry'], mode='markers+text',
            name=reg,
            text=s['label_show'],
            textposition='top center',
            textfont=dict(size=9, color='#F8FAFC'),
            customdata=np.stack([s['city_cn'], s['country_cn'], s['industry_pct'], s['power_pct'], s['residential_pct'], s['transport_pct']], axis=-1),
            hovertemplate=(
                '<b>%{customdata[0]}</b> (%{customdata[1]})<br>'
                '工业 %{customdata[2]:.1f}% | 电力 %{customdata[3]:.1f}%<br>'
                '居民 %{customdata[4]:.1f}% | 交通 %{customdata[5]:.1f}%<extra></extra>'
            ),
            marker=dict(
                size=9 + 18 * np.sqrt(s['daily_mean'] / feat['daily_mean'].max()),
                color=ENDFIELD_DISCRETE[i % len(ENDFIELD_DISCRETE)],
                line=dict(color='#0F131A', width=0.8),
                opacity=0.90,
            ),
        ))

    # 锚点文字外推防重叠
    fig.add_trace(go.Scatter(
        x=anchors[:, 0], y=anchors[:, 1], mode='markers',
        marker=dict(size=13, color=[ENDFIELD_SECTOR_COLORS[l] for l in anchor_labels], symbol='diamond', line=dict(color='#F8FAFC', width=1)),
        showlegend=False, hoverinfo='skip',
    ))
    for j, lbl in enumerate(anchor_labels):
        fig.add_annotation(
            x=anchors[j, 0] * 1.18, y=anchors[j, 1] * 1.18,
            text=f'<b>{lbl}</b>', showarrow=False,
            font=dict(size=11, color=ENDFIELD_SECTOR_COLORS[lbl]),
        )

    fig.update_xaxes(range=[-1.45, 1.45], showgrid=False, zeroline=False, visible=False, fixedrange=True)
    fig.update_yaxes(range=[-1.38, 1.38], showgrid=False, zeroline=False, visible=False, fixedrange=True)
    apply_high_data_ink(fig, title='五部门弹簧径向拓扑（RadViz 结构基因映射）', height=470)
    fig.update_layout(
        margin=dict(l=16, r=16, t=76, b=16),
        legend=dict(orientation='h', y=1.08, x=0.0, font=dict(size=10)),
    )
    return fig


def create_ch7_splom(df: pd.DataFrame) -> go.Figure | None:
    """核心高维排放指标散点图矩阵（SPLOM）。"""
    feat = compute_city_multidim_features(df)
    if feat.empty:
        return None
    fig = px.scatter_matrix(
        feat,
        dimensions=['log_emission', 'volatility_cv', 'seasonality', 'industry_pct', 'residential_pct'],
        color='cluster_label',
        hover_name='city_cn',
        color_discrete_map={
            '簇 0：平稳低波动型': ENDFIELD_CYAN,
            '簇 1：强季节供暖波动型': ENDFIELD_YELLOW,
            '簇 2：超高排放核心型': ENDFIELD_ORANGE,
        },
        labels={
            'log_emission': '对数总量',
            'volatility_cv': '波动CV',
            'seasonality': '季节强度',
            'industry_pct': '工业%',
            'residential_pct': '居民%',
            'cluster_label': '画像',
        },
    )
    fig.update_traces(diagonal_visible=False, showupperhalf=False, marker=dict(size=5.5, opacity=0.85))
    apply_high_data_ink(fig, title='五维核心排放指标散点矩阵', height=520)
    fig.update_layout(
        margin=dict(l=52, r=20, t=76, b=40),
        legend=dict(orientation='h', y=1.07, x=0.0, title_text='', font=dict(size=10)),
    )
    return fig


def create_ch7_mosaic_plot(df: pd.DataFrame) -> go.Figure | None:
    """地理大区 × 排放部门马赛克图（矩形面积严格正比于真实排放量）。"""
    if df is None or df.empty:
        return None
    data = _ensure_country(df)
    data['region'] = data['country'].map(lambda c: COUNTRY_REGION.get(c, '其他'))
    piv = data.pivot_table(index='region', columns='sector', values='value', aggfunc='sum', fill_value=0.0)
    if piv.empty:
        return None
    reg_tot = piv.sum(axis=1).sort_values(ascending=False)
    piv = piv.loc[reg_tot.index]
    grand_tot = reg_tot.sum()
    widths = (reg_tot / grand_tot * 100.0).to_numpy()
    x_centers = np.cumsum(widths) - widths / 2.0

    sec_order = ['Industry', 'Power', 'Residential', 'Ground Transport', 'Aviation']
    fig = go.Figure()
    for s in sec_order:
        if s not in piv.columns:
            continue
        pcts = (piv[s] / reg_tot * 100.0).to_numpy()
        vals = piv[s].to_numpy()
        fig.add_trace(go.Bar(
            name=SECTOR_NAME_CN[s],
            x=x_centers,
            y=pcts,
            width=widths * 0.98,
            marker=dict(color=ENDFIELD_SECTOR_COLORS[s], line=dict(color='#0F131A', width=0.8)),
            customdata=np.stack([piv.index.to_numpy(), vals, widths], axis=-1),
            hovertemplate=(
                '<b>%{customdata[0]}</b> · ' + SECTOR_NAME_CN[s] + '<br>'
                '大区总份额宽度：%{customdata[2]:.1f}%<br>'
                '部门占比高度：%{y:.1f}%<br>'
                '累计排放：%{customdata[1]:,.0f} kt CO₂<extra></extra>'
            ),
        ))

    fig.update_layout(
        barmode='stack',
        xaxis=dict(
            tickmode='array', tickvals=x_centers,
            ticktext=[f'{r}<br>{w:.1f}%' for r, w in zip(piv.index, widths)],
            title='地理大区（宽度 = 占总排放份额）',
            range=[0, 100],
        ),
        yaxis=dict(title='部门构成占比 (%)', range=[0, 100]),
        legend=dict(orientation='h', y=1.08, x=0.0, font=dict(size=10.5)),
    )
    apply_high_data_ink(fig, title='地理大区 × 部门排放马赛克图（面积 ∝ 排放量）', height=430)
    fig.update_layout(margin=dict(l=52, r=20, t=78, b=52))
    return fig


def create_ch7_star_radar(df: pd.DataFrame) -> go.Figure | None:
    """三类城市排放画像七维星形雷达图。"""
    feat = compute_city_multidim_features(df)
    if feat.empty:
        return None
    cols = ['log_emission', 'volatility_cv', 'seasonality', 'industry_pct', 'power_pct', 'residential_pct', 'transport_pct']
    labels_cn = ['对数总量', '波动系数', '季节强度', '工业占比', '电力占比', '居民占比', '交通占比']
    norm = (feat[cols] - feat[cols].min()) / (feat[cols].max() - feat[cols].min() + 1e-9)
    norm['cluster_label'] = feat['cluster_label']

    grp = norm.groupby('cluster_label')[cols].mean()
    cl_colors = {
        '簇 0：平稳低波动型': ENDFIELD_CYAN,
        '簇 1：强季节供暖波动型': ENDFIELD_YELLOW,
        '簇 2：超高排放核心型': ENDFIELD_ORANGE,
    }

    fig = go.Figure()
    for cl, row in grp.iterrows():
        vals = row.tolist() + [row.iloc[0]]
        theta = labels_cn + [labels_cn[0]]
        col = cl_colors.get(cl, ENDFIELD_CYAN)
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=theta, fill='toself',
            name=cl, line=dict(color=col, width=2.2), opacity=0.60,
        ))

    fig.update_layout(
        polar=dict(
            bgcolor=ENDFIELD_PLOT,
            angularaxis=dict(gridcolor=ENDFIELD_GRID, linecolor='#334155', tickfont=dict(size=10)),
            radialaxis=dict(visible=True, range=[0, 1], gridcolor=ENDFIELD_GRID, tickfont=dict(size=9, color=ENDFIELD_MUTED)),
        ),
    )
    apply_high_data_ink(fig, title='三类城市排放画像七维星形雷达对比', height=420)
    fig.update_layout(margin=dict(l=38, r=38, t=72, b=38), legend=dict(orientation='h', y=-0.14, x=0.0, font=dict(size=9.5)))
    return fig


def create_ch7_dust_and_magnet(
    df: pd.DataFrame,
    weights: dict[str, float] | None = None,
    feat_df: pd.DataFrame | None = None,
) -> go.Figure | None:
    """多维排放属性引力场（支持传入预计算 feat_df 实现毫秒级滑块响应）。"""
    feat = feat_df.copy() if feat_df is not None else compute_city_multidim_features(df)
    if feat is None or feat.empty:
        return None

    magnet_defs = [
        ('log_emission', '高排放总量'),
        ('industry_pct', '工业主导'),
        ('power_pct', '电力主导'),
        ('residential_pct', '居民供暖'),
        ('transport_pct', '地面交通'),
        ('seasonality', '强季节波动'),
    ]
    if weights is None:
        weights = {k: 1.0 for k, _ in magnet_defs}

    cols = [k for k, _ in magnet_defs]
    m_labels = [lbl for _, lbl in magnet_defs]
    w_vec = np.array([max(0.0, float(weights.get(k, 1.0))) for k in cols], dtype=float)
    if w_vec.sum() <= 1e-6:
        w_vec = np.ones_like(w_vec)

    angles = np.linspace(0, 2 * np.pi, len(cols), endpoint=False) + np.pi / 6
    m_pos = np.column_stack([np.cos(angles) * 1.12, np.sin(angles) * 1.12])

    A = feat[cols].to_numpy(dtype=float)
    A_norm = (A - A.min(axis=0)) / (A.max(axis=0) - A.min(axis=0) + 1e-9)
    forces = A_norm * w_vec[None, :]
    dust_pos = (forces @ m_pos) / (forces.sum(axis=1, keepdims=True) + 0.35)

    feat['dx'], feat['dy'] = dust_pos[:, 0], dust_pos[:, 1]
    feat['label_show'] = select_non_overlapping_labels(
        feat['dx'].to_numpy(), feat['dy'].to_numpy(),
        feat['city_cn'].tolist(), feat['daily_mean'].to_numpy(),
        min_dist=0.20, avoid_pts=m_pos, avoid_dist=0.18, max_labels=6,
    )
    strongest_m = np.argmax(forces, axis=1)

    fig = go.Figure()
    # 外圈战术扫描环
    th = np.linspace(0, 2 * np.pi, 180)
    fig.add_trace(go.Scatter(
        x=np.cos(th) * 1.12, y=np.sin(th) * 1.12, mode='lines',
        line=dict(color='rgba(245,224,39,0.22)', width=1.1, dash='dot'),
        showlegend=False, hoverinfo='skip',
    ))

    # 引力连线
    line_x, line_y = [], []
    for i in range(len(feat)):
        mj = strongest_m[i]
        line_x.extend([dust_pos[i, 0], m_pos[mj, 0], None])
        line_y.extend([dust_pos[i, 1], m_pos[mj, 1], None])
    fig.add_trace(go.Scatter(
        x=line_x, y=line_y, mode='lines',
        line=dict(color='rgba(0, 210, 255, 0.16)', width=0.9),
        showlegend=False, hoverinfo='skip',
    ))

    cl_colors = {
        '簇 0：平稳低波动型': ENDFIELD_CYAN,
        '簇 1：强季节供暖波动型': ENDFIELD_YELLOW,
        '簇 2：超高排放核心型': ENDFIELD_ORANGE,
    }
    for cl, col in cl_colors.items():
        s = feat[feat['cluster_label'] == cl]
        fig.add_trace(go.Scatter(
            x=s['dx'], y=s['dy'], mode='markers+text',
            name=cl, text=s['label_show'],
            textposition='top center', textfont=dict(size=9.5, color='#F8FAFC'),
            customdata=np.stack([s['city_cn'], s['country_cn'], s['daily_mean'], s['industry_pct'], s['residential_pct']], axis=-1),
            hovertemplate=(
                '<b>%{customdata[0]}</b> (%{customdata[1]})<br>'
                '日均 %{customdata[2]:.1f} kt | 工业 %{customdata[3]:.1f}% | 居民 %{customdata[4]:.1f}%<extra></extra>'
            ),
            marker=dict(
                size=9 + 18 * np.sqrt(s['daily_mean'] / feat['daily_mean'].max()),
                color=col, line=dict(color='#0F131A', width=0.8), opacity=0.92,
            ),
        ))

    # 磁铁节点（文字外推到外侧，绝对不与内部城市点重叠）
    fig.add_trace(go.Scatter(
        x=m_pos[:, 0], y=m_pos[:, 1], mode='markers',
        name='属性引力源',
        marker=dict(
            size=13 + w_vec * 7,
            color=ENDFIELD_YELLOW, symbol='square',
            line=dict(color='#0F131A', width=1.6),
        ),
        hoverinfo='skip',
    ))
    for j, (lbl, w) in enumerate(zip(m_labels, w_vec)):
        fig.add_annotation(
            x=m_pos[j, 0] * 1.25, y=m_pos[j, 1] * 1.25,
            text=f'<b>{lbl}</b><br><span style="color:#94A3B8">权重 {w:.1f}</span>',
            showarrow=False,
            font=dict(size=10.5, color=ENDFIELD_YELLOW),
        )

    fig.update_xaxes(range=[-1.65, 1.65], visible=False, fixedrange=True)
    fig.update_yaxes(range=[-1.55, 1.55], visible=False, fixedrange=True)
    apply_high_data_ink(fig, title='城市排放特征引力场（调节各属性权重动态吸附对应城市群）', height=470)
    fig.update_layout(
        margin=dict(l=16, r=16, t=74, b=16),
        legend=dict(orientation='h', y=1.08, x=0.0, font=dict(size=10)),
    )
    return fig
