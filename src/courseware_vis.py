"""《数据可视化》课程课件方法实现模块（覆盖第 1–6 章核心可视化技术）。

章节与方法映射：
- 第 1 章：信息记录/分析/推理/传播；南丁格尔玫瑰/极坐标周期与 Hans Rosling 动态演进思想
- 第 2 章：视觉通道表现力与有效性、格式塔分组、色盲安全配色（Okabe-Ito）与亮度优先对比
- 第 3 章：属性类型映射、可视数据清洗（重排零值矩阵）、高数据墨水比（Data-Ink Ratio）、EDA 分布与多视图联动
- 第 4 章：VA 可视分析流程、线性归一化、对数变换、LOWESS 局部加权平滑与拟合残差分析、
           45° 倾斜准则（Banking to 45°）、零基准排序柱状图、等比 vs 对数尺度对比、
           桑基图、百分百堆叠柱状图、盒须图、PCA 主成分分析降维、平行坐标图
- 第 5 章：日历热力图、周期时间极坐标螺旋图、小多图/走势图矩阵（Small Multiples）、动画显示法
- 第 6 章：多地图投影对比（Equal Earth 等面积 / Natural Earth / Mercator / Orthographic）、
           点数据与增长方向编码、等值区间地图（Choropleth）vs 气泡变形比较统计图（Dorling Cartogram）、
           聚类气泡集地图（Bubble Sets 闭合轮廓）
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.spatial import ConvexHull

from src.config import (
    CITY_COUNTRY,
    CITY_LAT_LON,
    CITY_NAME_CN,
    COUNTRY_ISO3,
    COUNTRY_NAME_CN,
    COUNTRY_REGION,
    EMISSION_COLORSCALE,
    OKABE_ITO,
    SECTOR_COLORS,
    SECTOR_NAME_CN,
    UNITS,
)


# =====================================================================
# 通用工具：终末地工业战术暗色主题（高对比、低干扰、零遮挡）
# =====================================================================

ENDFIELD_BG = '#141922'
ENDFIELD_PLOT = '#0F131A'
ENDFIELD_GRID = 'rgba(148, 163, 184, 0.14)'
ENDFIELD_TEXT = '#E6EDF3'
ENDFIELD_MUTED = '#94A3B8'
ENDFIELD_YELLOW = '#F5E027'
ENDFIELD_CYAN = '#00D2FF'
ENDFIELD_ORANGE = '#FF6B2B'
ENDFIELD_GREEN = '#10B981'
ENDFIELD_PURPLE = '#A855F7'

ENDFIELD_DISCRETE = [
    '#00D2FF',  # 战术青
    '#F5E027',  # 终末地黄
    '#FF6B2B',  # 信号橙
    '#10B981',  # 生态绿
    '#A855F7',  # 离子紫
    '#F43F5E',  # 警戒红
    '#38BDF8',  # 冰蓝
    '#FB923C',  # 琥珀橙
]

ENDFIELD_SECTOR_COLORS = {
    'Industry': '#00D2FF',
    'Power': '#FF6B2B',
    'Residential': '#F5E027',
    'Ground Transport': '#10B981',
    'Aviation': '#A855F7',
    '工业': '#00D2FF',
    '电力': '#FF6B2B',
    '居民部门': '#F5E027',
    '地面交通': '#10B981',
    '航空': '#A855F7',
}

ENDFIELD_HEAT = [
    [0.0, '#2563EB'],
    [0.3, '#00D2FF'],
    [0.65, '#F5E027'],
    [1.0, '#FF4D2D'],
]


def select_non_overlapping_labels(
    xs: np.ndarray,
    ys: np.ndarray,
    names: list[str],
    priorities: np.ndarray,
    min_dist: float = 0.16,
    avoid_pts: np.ndarray | None = None,
    avoid_dist: float = 0.14,
    max_labels: int = 8,
) -> list[str]:
    """贪心二维防碰撞标签筛选：按优先级保留互不重叠的常驻文字标签，其余通过悬停查看。"""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    xr = (xs.max() - xs.min()) or 1.0
    yr = (ys.max() - ys.min()) or 1.0
    xn = (xs - xs.min()) / xr
    yn = (ys - ys.min()) / yr

    avoid_n = None
    if avoid_pts is not None and len(avoid_pts) > 0:
        ap = np.asarray(avoid_pts, dtype=float)
        avoid_n = np.column_stack([(ap[:, 0] - xs.min()) / xr, (ap[:, 1] - ys.min()) / yr])

    order = np.argsort(priorities)[::-1]
    placed = []
    out = [''] * len(names)
    for idx in order:
        if len(placed) >= max_labels:
            break
        px, py = xn[idx], yn[idx]
        if avoid_n is not None and len(avoid_n) > 0:
            if np.min(np.hypot(avoid_n[:, 0] - px, avoid_n[:, 1] - py)) < avoid_dist:
                continue
        if any(np.hypot(px - qx, py - qy) < min_dist for qx, qy in placed):
            continue
        out[idx] = names[idx]
        placed.append((px, py))
    return out


def apply_high_data_ink(fig: go.Figure, title: str | None = None, height: int | None = None) -> go.Figure:
    """应用终末地工业战术暗色主题：深碳底、锐利层级、自适应防截断边距。"""
    layout_kwargs = dict(
        template='plotly_dark',
        paper_bgcolor=ENDFIELD_BG,
        plot_bgcolor=ENDFIELD_PLOT,
        font=dict(family='Microsoft YaHei, PingFang SC, Consolas, sans-serif', size=11.5, color=ENDFIELD_TEXT),
        margin=dict(l=52, r=24, t=58, b=46),
        hoverlabel=dict(bgcolor='#1B2230', bordercolor=ENDFIELD_YELLOW, font=dict(color='#FFFFFF', size=12)),
    )
    if title is not None:
        layout_kwargs['title'] = dict(
            text=title, x=0.015, xanchor='left', y=0.96,
            font=dict(size=14, color='#F8FAFC'),
        )
    if height is not None:
        layout_kwargs['height'] = height
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=True, gridcolor=ENDFIELD_GRID, zeroline=False,
        linecolor='rgba(148,163,184,0.28)', tickfont=dict(color=ENDFIELD_MUTED, size=10.5),
        title_font=dict(color='#CBD5E1', size=11), automargin=True,
    )
    fig.update_yaxes(
        showgrid=True, gridcolor=ENDFIELD_GRID, zeroline=False,
        linecolor='rgba(148,163,184,0.28)', tickfont=dict(color=ENDFIELD_MUTED, size=10.5),
        title_font=dict(color='#CBD5E1', size=11), automargin=True,
    )
    return fig


def _ensure_country(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if 'country' not in out.columns:
        out['country'] = out['city'].map(CITY_COUNTRY).fillna('Unknown')
    if 'date' in out.columns and not pd.api.types.is_datetime64_any_dtype(out['date']):
        out['date'] = pd.to_datetime(out['date'])
    return out


# =====================================================================
# 数学内核：第4章 LOWESS 局部加权平滑 + PCA 特征分解 + K-Means
# =====================================================================

def compute_lowess(x: np.ndarray, y: np.ndarray, frac: float = 0.18) -> np.ndarray:
    """第4章 Page 17：LOWESS 局部加权散点平滑（Tricube 核局部线性回归）。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 4:
        return y.copy()
    r = max(3, int(np.ceil(frac * n)))
    y_est = np.zeros(n, dtype=float)
    for i in range(n):
        dists = np.abs(x - x[i])
        h = np.partition(dists, min(r, n - 1))[min(r, n - 1)]
        if h <= 0:
            h = np.max(dists) + 1e-9
        u = np.clip(dists / h, 0.0, 1.0)
        w = (1.0 - u ** 3) ** 3
        sw = np.sum(w)
        if sw <= 0:
            y_est[i] = y[i]
            continue
        x_bar = np.sum(w * x) / sw
        y_bar = np.sum(w * y) / sw
        denom = np.sum(w * (x - x_bar) ** 2)
        if denom > 1e-12:
            slope = np.sum(w * (x - x_bar) * (y - y_bar)) / denom
            y_est[i] = y_bar + slope * (x[i] - x_bar)
        else:
            y_est[i] = y_bar
    return y_est


def _kmeans_numpy(X: np.ndarray, k: int = 3, seed: int = 42, max_iter: int = 100) -> np.ndarray:
    """纯 NumPy K-Means++ 聚类（零外部依赖，保证任意环境可复现）。"""
    n = X.shape[0]
    if n <= k:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    centers = [X[rng.integers(0, n)]]
    for _ in range(1, k):
        dist2 = np.min([np.sum((X - c) ** 2, axis=1) for c in centers], axis=0)
        probs = dist2 / (np.sum(dist2) + 1e-12)
        centers.append(X[rng.choice(n, p=probs)])
    centers = np.array(centers)
    labels = np.zeros(n, dtype=int)
    for _ in range(max_iter):
        d = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        new_labels = np.argmin(d, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            pts = X[labels == j]
            if len(pts) > 0:
                centers[j] = pts.mean(axis=0)
    return labels


def compute_city_multidim_features(df: pd.DataFrame) -> pd.DataFrame:
    """从清洗后的日度部门表计算 45 城多维特征（总量、波动率、季节强度、增速、部门占比、聚类标签）。"""
    data = _ensure_country(df)
    if data.empty:
        return pd.DataFrame()

    daily_city = data.groupby(['city', 'country', 'date', 'year', 'month'], as_index=False)['value'].sum()
    monthly_city = daily_city.groupby(['city', 'country', 'year', 'month'], as_index=False)['value'].mean()

    # 总量与日均
    totals = daily_city.groupby(['city', 'country'], as_index=False).agg(
        total_emission=('value', 'sum'),
        daily_mean=('value', 'mean'),
        daily_std=('value', 'std'),
    )
    totals['volatility_cv'] = (totals['daily_std'] / totals['daily_mean'].replace(0, np.nan)).fillna(0.0)
    totals['log_emission'] = np.log10(1.0 + totals['total_emission'])

    # 季节强度 = (月均值最大值 - 月均值最小值) / 全年月均值
    m_avg = monthly_city.groupby(['city', 'month'], as_index=False)['value'].mean()
    seas = m_avg.groupby('city')['value'].agg(lambda s: (s.max() - s.min()) / (s.mean() + 1e-9)).reset_index()
    seas.columns = ['city', 'seasonality']

    # 2019 -> 最近完整年（2025）年均日排放变化率（%）
    full_years = sorted([int(y) for y in daily_city['year'].unique() if y < 2026])
    if len(full_years) >= 2:
        y0, y1 = full_years[0], full_years[-1]
        y_mean = daily_city[daily_city['year'].isin([y0, y1])].groupby(['city', 'year'])['value'].mean().unstack()
        growth = ((y_mean.get(y1, 0) - y_mean.get(y0, 0)) / (y_mean.get(y0, np.nan) + 1e-9) * 100.0).fillna(0.0)
        growth_df = growth.reset_index()
        growth_df.columns = ['city', 'growth_pct']
    else:
        growth_df = pd.DataFrame({'city': totals['city'], 'growth_pct': 0.0})

    # 部门占比
    sec_piv = data.pivot_table(index='city', columns='sector', values='value', aggfunc='sum', fill_value=0.0)
    sec_sum = sec_piv.sum(axis=1).replace(0, np.nan)
    sec_share = sec_piv.div(sec_sum, axis=0).fillna(0.0) * 100.0
    for s in ['Industry', 'Power', 'Residential', 'Ground Transport', 'Aviation']:
        if s not in sec_share.columns:
            sec_share[s] = 0.0
    sec_share = sec_share[['Industry', 'Power', 'Residential', 'Ground Transport', 'Aviation']].reset_index()
    sec_share.columns = ['city', 'industry_pct', 'power_pct', 'residential_pct', 'transport_pct', 'aviation_pct']

    feat = totals.merge(seas, on='city', how='left').merge(growth_df, on='city', how='left').merge(sec_share, on='city', how='left')
    feat['city_cn'] = feat['city'].map(lambda c: CITY_NAME_CN.get(c, c))
    feat['country_cn'] = feat['country'].map(lambda c: COUNTRY_NAME_CN.get(c, c))
    feat['region'] = feat['country'].map(lambda c: COUNTRY_REGION.get(c, '其他'))
    feat['lat'] = feat['city'].map(lambda c: CITY_LAT_LON.get(c, [0.0, 0.0])[0])
    feat['lon'] = feat['city'].map(lambda c: CITY_LAT_LON.get(c, [0.0, 0.0])[1])

    # 在标准化 4 维核心特征上做 K=3 聚类（与项目核心结论一致）
    if len(feat) >= 3:
        cols = ['daily_mean', 'volatility_cv', 'seasonality', 'growth_pct']
        X = feat[cols].to_numpy(dtype=float)
        X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
        raw_labels = _kmeans_numpy(X_std, k=3, seed=42)
        # 按均值从高到低稳定重编号，确保语义一致
        order = (
            pd.DataFrame({'lbl': raw_labels, 'daily_mean': feat['daily_mean'], 'seasonality': feat['seasonality']})
            .groupby('lbl')
            .agg(dm=('daily_mean', 'mean'), seas=('seasonality', 'mean'))
        )
        # 最高排放簇 -> 簇2（超高排放型），次高季节性 -> 簇1（强季节供暖型），其余 -> 簇0（平稳型）
        high_lbl = order['dm'].idxmax()
        rem = order.drop(index=high_lbl)
        seas_lbl = rem['seas'].idxmax()
        base_lbl = [i for i in rem.index if i != seas_lbl][0]
        remap = {
            base_lbl: '簇 0：平稳低波动型',
            seas_lbl: '簇 1：强季节供暖波动型',
            high_lbl: '簇 2：超高排放核心型',
        }
        feat['cluster_label'] = [remap[l] for l in raw_labels]
    else:
        feat['cluster_label'] = '簇 0：平稳低波动型'

    return feat


# =====================================================================
# 第 3 章：数据释义与可视数据清洗
# =====================================================================

def create_visual_cleaning_matrix(df: pd.DataFrame) -> go.Figure | None:
    """第3章 Page 36：可视数据清洗——重排零值占比矩阵，揭示结构性缺失块。"""
    if df is None or df.empty:
        return None
    data = df.copy()
    data['is_zero'] = (data['value'] == 0).astype(float)
    piv = data.pivot_table(index='city', columns='sector', values='is_zero', aggfunc='mean', fill_value=0.0) * 100.0
    # 仅保留存在零值或前18个城市以便清晰展示重排后的白色/深色缺失块
    piv['row_sum'] = piv.sum(axis=1)
    piv = piv.sort_values('row_sum', ascending=False)
    nonzero_cities = piv[piv['row_sum'] > 0]
    if len(nonzero_cities) < 12:
        piv_show = piv.head(15).drop(columns=['row_sum'])
    else:
        piv_show = nonzero_cities.drop(columns=['row_sum'])

    piv_show.index = [CITY_NAME_CN.get(c, c) for c in piv_show.index]
    piv_show.columns = [SECTOR_NAME_CN.get(s, s) for s in piv_show.columns]

    fig = px.imshow(
        piv_show,
        text_auto='.1f',
        color_continuous_scale=[[0.0, '#131A24'], [0.02, '#1E3A5F'], [0.35, '#00A3CC'], [0.75, '#F5E027'], [1.0, '#FF4D2D']],
        labels=dict(x='排放部门', y='城市（按零值占比降序）', color='零值占比 (%)'),
        aspect='auto',
    )
    apply_high_data_ink(
        fig,
        title='城市 × 部门零值占比矩阵（结构性缺失检测）',
        height=430,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


def create_log_transform_comparison(df: pd.DataFrame) -> go.Figure | None:
    """原始分布 vs 对数变换分布对比。"""
    if df is None or df.empty:
        return None
    vals = df['value'].dropna().to_numpy(dtype=float)
    vals = vals[vals >= 0]
    if len(vals) == 0:
        return None
    if len(vals) > 50000:
        rng = np.random.default_rng(42)
        vals = rng.choice(vals, size=50000, replace=False)
    log_vals = np.log10(1.0 + vals)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            '原始尺度分布',
            '对数变换分布 log₁₀(1 + x)',
        ),
        horizontal_spacing=0.14,
    )
    fig.add_trace(
        go.Histogram(x=vals, nbinsx=55, marker_color=ENDFIELD_CYAN, opacity=0.88, name='原始值'),
        row=1, col=1,
    )
    fig.add_trace(
        go.Histogram(x=log_vals, nbinsx=55, marker_color=ENDFIELD_YELLOW, opacity=0.88, name='log₁₀(1+x)'),
        row=1, col=2,
    )
    fig.update_xaxes(title_text='单日排放量 (kt CO₂/日)', row=1, col=1)
    fig.update_xaxes(title_text='log₁₀(1 + 单日排放量)', row=1, col=2)
    fig.update_yaxes(title_text='频数', row=1, col=1)
    fig.update_yaxes(title_text='频数', row=1, col=2)
    apply_high_data_ink(fig, title='排放数值分布：原始尺度 vs 对数变换', height=380)
    fig.update_layout(showlegend=False, margin=dict(l=56, r=28, t=72, b=46))
    return fig


# =====================================================================
# 第 4 章：可视化设计、变换与编码
# =====================================================================

def create_lowess_residual_trend(df: pd.DataFrame, frac: float = 0.18) -> go.Figure | None:
    """第4章 Page 17/31/60–63：
    45° 倾斜准则 + 线性回归 vs LOWESS 局部加权平滑 + 拟合残差分析（Remainder Variation）。"""
    if df is None or df.empty:
        return None
    data = _ensure_country(df)
    data['ym'] = data['date'].dt.to_period('M').dt.to_timestamp()
    # 按日均聚合消除大小月天数差异
    daily_sum = data.groupby(['date', 'ym'], as_index=False)['value'].sum()
    monthly = daily_sum.groupby('ym', as_index=False)['value'].mean().sort_values('ym')
    if len(monthly) < 4:
        return None

    x_idx = np.arange(len(monthly), dtype=float)
    y_val = monthly['value'].to_numpy(dtype=float)

    # 线性回归
    slope, intercept = np.polyfit(x_idx, y_val, 1)
    y_lin = slope * x_idx + intercept
    # LOWESS 局部加权平滑
    y_low = compute_lowess(x_idx, y_val, frac=frac)
    resid = y_val - y_low

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.66, 0.34],
        vertical_spacing=0.10,
        subplot_titles=(
            '月度日均总排放：原始观测 vs 线性基线 vs LOWESS 局部平滑',
            '平滑残差（观测值 − LOWESS 拟合值）',
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=monthly['ym'], y=y_val, mode='lines+markers',
            name='月度日均排放', line=dict(color='#94A3B8', width=1.6),
            marker=dict(size=4, color='#CBD5E1'),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=monthly['ym'], y=y_lin, mode='lines',
            name='线性趋势', line=dict(color=ENDFIELD_CYAN, width=2, dash='dash'),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=monthly['ym'], y=y_low, mode='lines',
            name=f'LOWESS 平滑 (frac={frac:.2f})', line=dict(color=ENDFIELD_YELLOW, width=2.8),
        ),
        row=1, col=1,
    )

    if monthly['ym'].min() <= pd.Timestamp('2020-02-01') <= monthly['ym'].max():
        fig.add_vrect(
            x0='2020-02-01', x1='2020-05-31',
            fillcolor='rgba(255, 107, 43, 0.14)', line_width=0,
            annotation_text='2020 春季骤降期', annotation_position='top left',
            annotation_font=dict(color='#FDBA74', size=10),
            row=1, col=1,
        )

    resid_colors = [ENDFIELD_ORANGE if r >= 0 else ENDFIELD_CYAN for r in resid]
    fig.add_trace(
        go.Bar(
            x=monthly['ym'], y=resid, name='残差',
            marker_color=resid_colors, opacity=0.88,
            hovertemplate='%{x|%Y-%m}<br>残差: %{y:+.1f} kt/日<extra></extra>',
        ),
        row=2, col=1,
    )
    fig.add_hline(y=0, line_color='#64748B', line_width=1, row=2, col=1)

    fig.update_yaxes(title_text='日均 (kt/日)', row=1, col=1)
    fig.update_yaxes(title_text='残差 (kt/日)', row=2, col=1)
    fig.update_xaxes(title_text='时间', row=2, col=1)
    apply_high_data_ink(fig, title='全球月度日均碳排放趋势与残差诊断', height=470)
    fig.update_layout(
        margin=dict(l=52, r=20, t=82, b=42),
        legend=dict(orientation='h', yanchor='bottom', y=1.08, xanchor='right', x=1.0, font=dict(size=10.5)),
    )
    return fig


def create_scale_comparison_ranking(df: pd.DataFrame, top_n: int = 15) -> go.Figure | None:
    """等比线性尺度 vs 对数尺度城市排放排行。"""
    if df is None or df.empty:
        return None
    agg = df.groupby('city', as_index=False)['value'].sum().sort_values('value', ascending=False).head(top_n)
    agg = agg.sort_values('value', ascending=True)
    agg['city_cn'] = agg['city'].map(lambda c: CITY_NAME_CN.get(c, c))

    fig = make_subplots(
        rows=1, cols=2,
        shared_yaxes=True,
        subplot_titles=('等比线性尺度（零基准）', '对数尺度 log₁₀'),
        horizontal_spacing=0.06,
    )
    fig.add_trace(
        go.Bar(
            x=agg['value'], y=agg['city_cn'], orientation='h',
            marker_color=ENDFIELD_CYAN, name='线性尺度',
            text=[f'{v/1e4:.1f}万' for v in agg['value']], textposition='outside',
            textfont=dict(size=9.5, color='#E2E8F0'),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(
            x=agg['value'], y=agg['city_cn'], orientation='h',
            marker_color=ENDFIELD_YELLOW, name='对数尺度',
            hovertemplate='%{y}: %{x:,.0f} kt CO₂<extra></extra>',
        ),
        row=1, col=2,
    )
    fig.update_xaxes(title_text='累计排放 (kt)', rangemode='tozero', range=[0, agg['value'].max() * 1.24], row=1, col=1)
    fig.update_xaxes(title_text='累计排放 (kt, log)', type='log', row=1, col=2)
    apply_high_data_ink(fig, title=f'Top {top_n} 城市累计排放排行（双尺度对照）', height=470)
    fig.update_layout(showlegend=False, margin=dict(l=64, r=20, t=72, b=44))
    return fig


def create_sector_sankey(df: pd.DataFrame, top_countries: int = 8) -> go.Figure | None:
    """主要国家/区域 → 五大排放部门碳流向桑基图。"""
    if df is None or df.empty:
        return None
    data = _ensure_country(df)
    top_c = data.groupby('country')['value'].sum().nlargest(top_countries).index.tolist()
    data['c_grp'] = data['country'].where(data['country'].isin(top_c), '其他国家')
    data['c_cn'] = data['c_grp'].map(lambda c: COUNTRY_NAME_CN.get(c, c))
    data['s_cn'] = data['sector'].map(lambda s: SECTOR_NAME_CN.get(s, s))

    flow = data.groupby(['c_cn', 's_cn'], as_index=False)['value'].sum()
    flow = flow[flow['value'] > 0]
    if flow.empty:
        return None

    c_nodes = flow.groupby('c_cn')['value'].sum().sort_values(ascending=False).index.tolist()
    s_nodes = flow.groupby('s_cn')['value'].sum().sort_values(ascending=False).index.tolist()
    labels = c_nodes + s_nodes
    idx_map = {lbl: i for i, lbl in enumerate(labels)}

    node_colors = [ENDFIELD_DISCRETE[i % len(ENDFIELD_DISCRETE)] for i in range(len(c_nodes))] + [
        ENDFIELD_SECTOR_COLORS.get(s, '#64748B') for s in s_nodes
    ]
    link_colors = []
    for s in flow['s_cn']:
        hex_c = ENDFIELD_SECTOR_COLORS.get(s, '#64748B').lstrip('#')
        r, g, b = int(hex_c[0:2], 16), int(hex_c[2:4], 16), int(hex_c[4:6], 16)
        link_colors.append(f'rgba({r},{g},{b},0.36)')

    fig = go.Figure(go.Sankey(
        arrangement='snap',
        node=dict(
            pad=14, thickness=16,
            line=dict(color='#0F131A', width=0.8),
            label=labels,
            color=node_colors,
        ),
        link=dict(
            source=[idx_map[c] for c in flow['c_cn']],
            target=[idx_map[s] for s in flow['s_cn']],
            value=flow['value'],
            color=link_colors,
            hovertemplate='%{source.label} → %{target.label}<br>累计排放: %{value:,.0f} kt CO₂<extra></extra>',
        ),
    ))
    apply_high_data_ink(fig, title='国家 / 区域 → 五大排放部门碳流向分布', height=440)
    fig.update_layout(margin=dict(l=18, r=18, t=54, b=20))
    return fig


def create_sector_stacked_bar(df: pd.DataFrame, top_n: int = 15) -> go.Figure | None:
    """Top N 城市五部门排放占比堆叠柱状图。"""
    if df is None or df.empty:
        return None
    top_cities = df.groupby('city')['value'].sum().nlargest(top_n).index.tolist()
    sub = df[df['city'].isin(top_cities)].groupby(['city', 'sector'], as_index=False)['value'].sum()
    city_tot = sub.groupby('city')['value'].transform('sum').replace(0, np.nan)
    sub['pct'] = (sub['value'] / city_tot * 100.0).fillna(0.0)
    sub['city_cn'] = sub['city'].map(lambda c: CITY_NAME_CN.get(c, c))
    sub['sector_cn'] = sub['sector'].map(lambda s: SECTOR_NAME_CN.get(s, s))

    ind_order = (
        sub[sub['sector'] == 'Industry']
        .sort_values('pct', ascending=True)['city_cn']
        .tolist()
    )
    sector_order = ['工业', '电力', '居民部门', '地面交通', '航空']

    fig = px.bar(
        sub,
        x='pct', y='city_cn', color='sector_cn',
        orientation='h',
        category_orders={'city_cn': ind_order, 'sector_cn': sector_order},
        color_discrete_map=ENDFIELD_SECTOR_COLORS,
        labels={'pct': '部门排放占比 (%)', 'city_cn': '城市', 'sector_cn': '部门'},
        hover_data={'value': ':,.0f', 'pct': ':.1f'},
    )
    apply_high_data_ink(fig, title=f'Top {top_n} 城市部门排放结构对比（按工业占比排序）', height=470)
    fig.update_layout(
        barmode='stack', xaxis=dict(range=[0, 100]),
        margin=dict(l=64, r=18, t=78, b=44),
        legend=dict(orientation='h', y=1.08, x=0.0, title_text='', font=dict(size=10.5)),
    )
    return fig


def create_sector_boxplot(df: pd.DataFrame) -> go.Figure | None:
    """五大排放部门城市月均排放分布盒须图。"""
    if df is None or df.empty:
        return None
    sub = df[df['value'] > 0].copy()
    if sub.empty:
        return None
    agg = sub.groupby(['city', 'sector', 'year', 'month'], as_index=False)['value'].mean()
    agg['sector_cn'] = agg['sector'].map(lambda s: SECTOR_NAME_CN.get(s, s))
    order = ['工业', '电力', '居民部门', '地面交通', '航空']

    fig = px.box(
        agg,
        x='sector_cn', y='value', color='sector_cn',
        category_orders={'sector_cn': order},
        color_discrete_map=ENDFIELD_SECTOR_COLORS,
        log_y=True,
        labels={'sector_cn': '排放部门', 'value': '月均日排放 (kt CO₂/日, log)'},
    )
    apply_high_data_ink(fig, title='五大排放部门离散分布与极值区间', height=430)
    fig.update_layout(showlegend=False)
    return fig


def create_pca_cluster_scatter(df: pd.DataFrame) -> go.Figure | None:
    """45 城多维排放特征主成分空间投影与载荷向量。"""
    feat = compute_city_multidim_features(df)
    if feat.empty or len(feat) < 3:
        return None

    feature_cols = ['log_emission', 'volatility_cv', 'seasonality', 'growth_pct', 'industry_pct', 'residential_pct']
    feature_cn = ['对数总量', '波动系数', '季节强度', '增速%', '工业占比', '居民占比']
    X = feat[feature_cols].to_numpy(dtype=float)
    X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)

    cov = np.cov(X_std, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    var_ratio = eigvals / (np.sum(eigvals) + 1e-12) * 100.0

    pcs = X_std @ eigvecs[:, :2]
    feat['PC1'] = pcs[:, 0]
    feat['PC2'] = pcs[:, 1]

    # 使用二维贪心防碰撞筛选，确保城市标签与载荷箭头零重叠（全部 45 城悬停可见）
    scale = max(np.abs(pcs[:, 0]).max(), np.abs(pcs[:, 1]).max()) * 0.56
    vec_pts = np.array([[eigvecs[j, 0] * scale * 1.15, eigvecs[j, 1] * scale * 1.15] for j in range(len(feature_cn))] + [[0.0, 0.0]])
    feat['label_show'] = select_non_overlapping_labels(
        feat['PC1'].to_numpy(), feat['PC2'].to_numpy(),
        feat['city_cn'].tolist(), feat['daily_mean'].to_numpy(),
        min_dist=0.17, avoid_pts=vec_pts, avoid_dist=0.14, max_labels=7,
    )

    cluster_colors = {
        '簇 0：平稳低波动型': ENDFIELD_CYAN,
        '簇 1：强季节供暖波动型': ENDFIELD_YELLOW,
        '簇 2：超高排放核心型': ENDFIELD_ORANGE,
    }

    fig = px.scatter(
        feat,
        x='PC1', y='PC2',
        color='cluster_label',
        size='daily_mean',
        size_max=30,
        text='label_show',
        color_discrete_map=cluster_colors,
        hover_name='city_cn',
        hover_data={
            'label_show': False, 'country_cn': True,
            'daily_mean': ':.1f', 'seasonality': ':.2f',
            'industry_pct': ':.1f', 'growth_pct': ':.1f',
            'PC1': ':.2f', 'PC2': ':.2f',
        },
        labels={
            'PC1': f'主成分 PC1（方差 {var_ratio[0]:.1f}%）',
            'PC2': f'主成分 PC2（方差 {var_ratio[1]:.1f}%）',
            'cluster_label': '排放画像',
        },
    )
    fig.update_traces(textposition='top center', textfont=dict(size=9.5, color='#F8FAFC'))

    scale = max(np.abs(pcs[:, 0]).max(), np.abs(pcs[:, 1]).max()) * 0.56
    for j, name in enumerate(feature_cn):
        vx, vy = eigvecs[j, 0] * scale, eigvecs[j, 1] * scale
        fig.add_annotation(
            x=vx, y=vy, ax=0, ay=0,
            xref='x', yref='y', axref='x', ayref='y',
            showarrow=True, arrowhead=2, arrowsize=1.0, arrowwidth=1.4,
            arrowcolor='rgba(245, 224, 39, 0.72)',
        )
        fig.add_annotation(
            x=vx * 1.16, y=vy * 1.16, text=f'<b>{name}</b>',
            showarrow=False, font=dict(size=9.5, color='#FDE047'),
        )

    fig.add_hline(y=0, line_dash='dot', line_color='rgba(148,163,184,0.3)')
    fig.add_vline(x=0, line_dash='dot', line_color='rgba(148,163,184,0.3)')
    apply_high_data_ink(
        fig,
        title=f'PCA 特征空间与载荷双标图（累计解释方差 {var_ratio[0]+var_ratio[1]:.1f}%）',
        height=490,
    )
    y_min_p = min(float(pcs[:, 1].min()), float((eigvecs[:, 1] * scale * 1.22).min())) - 0.35
    y_max_p = max(float(pcs[:, 1].max()), float((eigvecs[:, 1] * scale * 1.22).max())) + 0.45
    fig.update_yaxes(range=[y_min_p, y_max_p])
    fig.update_layout(
        margin=dict(l=52, r=20, t=54, b=86),
        legend=dict(orientation='h', y=-0.22, x=0.0, title_text='', font=dict(size=10)),
    )
    return fig


def create_parallel_coordinates(df: pd.DataFrame) -> go.Figure | None:
    """45 城多维排放特征平行坐标图。"""
    feat = compute_city_multidim_features(df)
    if feat.empty:
        return None

    fig = go.Figure(data=go.Parcoords(
        labelfont=dict(color='#E2E8F0', size=11),
        tickfont=dict(color='#94A3B8', size=9.5),
        rangefont=dict(color='#F5E027', size=9.5),
        line=dict(
            color=feat['log_emission'],
            colorscale=ENDFIELD_HEAT,
            showscale=True,
            colorbar=dict(title='log₁₀', x=1.05, thickness=12, tickfont=dict(color='#CBD5E1')),
        ),
        dimensions=[
            dict(label='日均排放', values=feat['daily_mean']),
            dict(label='波动CV', values=feat['volatility_cv']),
            dict(label='季节强度', values=feat['seasonality']),
            dict(label='增速%', values=feat['growth_pct']),
            dict(label='工业%', values=feat['industry_pct']),
            dict(label='电力%', values=feat['power_pct']),
            dict(label='居民%', values=feat['residential_pct']),
            dict(label='交通%', values=feat['transport_pct']),
        ],
    ))
    apply_high_data_ink(
        fig,
        title='多维排放特征平行坐标（支持沿纵轴拖拽刷选城市群）',
        height=420,
    )
    fig.update_layout(margin=dict(l=46, r=82, t=74, b=28))
    return fig


# =====================================================================
# 时空演化与周期节律
# =====================================================================

def create_calendar_heatmap(df: pd.DataFrame, city: str | None = None, year: int = 2020) -> go.Figure | None:
    """年度逐日碳排放日历热力图（周序 × 星期）。"""
    if df is None or df.empty:
        return None
    data = _ensure_country(df)
    if city and city in data['city'].values:
        sub = data[(data['city'] == city) & (data['year'] == year)]
        scope_title = f'{CITY_NAME_CN.get(city, city)}'
    else:
        sub = data[data['year'] == year]
        scope_title = '所选城市合计'

    if sub.empty:
        avail_years = sorted(data['year'].unique())
        year = avail_years[-1]
        sub = data[(data['city'] == city) & (data['year'] == year)] if (city and city in data['city'].values) else data[data['year'] == year]
        if sub.empty:
            return None

    daily = sub.groupby('date', as_index=False)['value'].sum().sort_values('date')
    daily['dow'] = daily['date'].dt.dayofweek
    jan1 = pd.Timestamp(year=int(year), month=1, day=1)
    daily['week_idx'] = ((daily['date'] - jan1).dt.days + jan1.dayofweek) // 7

    z_mat = np.full((7, int(daily['week_idx'].max()) + 1), np.nan)
    text_mat = np.full((7, int(daily['week_idx'].max()) + 1), '', dtype=object)
    for row in daily.itertuples():
        w = int(row.week_idx)
        d = int(row.dow)
        z_mat[d, w] = row.value
        text_mat[d, w] = f'{row.date.strftime("%Y-%m-%d")} ({["周一","周二","周三","周四","周五","周六","周日"][d]})<br>排放量: {row.value:,.1f} kt CO₂'

    month_ticks, month_labels = [], []
    for m in range(1, 13):
        m_days = daily[daily['date'].dt.month == m]
        if not m_days.empty:
            month_ticks.append(int(m_days['week_idx'].min()))
            month_labels.append(f'{m}月')

    fig = go.Figure(go.Heatmap(
        z=z_mat,
        text=text_mat,
        hovertemplate='%{text}<extra></extra>',
        colorscale=ENDFIELD_HEAT,
        xgap=2, ygap=2,
        colorbar=dict(title='日排放 (kt)', thickness=14),
    ))
    fig.update_xaxes(tickmode='array', tickvals=month_ticks, ticktext=month_labels, showgrid=False)
    fig.update_yaxes(
        tickmode='array', tickvals=list(range(7)),
        ticktext=['周一', '周二', '周三', '周四', '周五', '周六', '周日'],
        autorange='reversed', showgrid=False,
    )
    apply_high_data_ink(
        fig,
        title=f'{scope_title} · {year} 年逐日碳排放日历矩阵',
        height=300,
    )
    fig.update_layout(margin=dict(l=48, r=20, t=52, b=34))
    return fig


def create_periodic_spiral(df: pd.DataFrame, city: str | None = None) -> go.Figure | None:
    """跨年度极坐标周期回路图。"""
    if df is None or df.empty:
        return None
    data = _ensure_country(df)
    if city and city in data['city'].values:
        sub = data[data['city'] == city]
        scope_title = CITY_NAME_CN.get(city, city)
    else:
        sub = data
        scope_title = '所选城市合计'

    daily = sub.groupby(['date', 'year', 'month'], as_index=False)['value'].sum()
    monthly = daily.groupby(['year', 'month'], as_index=False)['value'].mean().sort_values(['year', 'month'])
    if monthly.empty:
        return None

    years = sorted(monthly['year'].unique())
    palette = px.colors.sample_colorscale('Plasma', np.linspace(0.15, 0.95, max(len(years), 2)))

    fig = go.Figure()
    for i, yr in enumerate(years):
        sub_y = monthly[monthly['year'] == yr].sort_values('month')
        months = sub_y['month'].tolist()
        vals = sub_y['value'].tolist()
        if len(months) == 12:
            months = months + [months[0]]
            vals = vals + [vals[0]]
        theta = [f'{m}月' for m in months]
        fig.add_trace(go.Scatterpolar(
            r=vals,
            theta=theta,
            mode='lines+markers',
            name=f'{int(yr)}',
            line=dict(color=palette[i], width=2.5 if yr in (2020, years[-1]) else 1.5),
            marker=dict(size=4.5),
            hovertemplate=f'{int(yr)}年 %{{theta}}<br>月均日排放: %{{r:,.1f}} kt CO₂<extra></extra>',
        ))

    fig.update_layout(
        polar=dict(
            bgcolor=ENDFIELD_PLOT,
            angularaxis=dict(direction='clockwise', rotation=90, gridcolor=ENDFIELD_GRID, linecolor='#334155'),
            radialaxis=dict(visible=True, gridcolor=ENDFIELD_GRID, tickfont=dict(size=9.5, color=ENDFIELD_MUTED)),
        ),
    )
    apply_high_data_ink(
        fig,
        title=f'{scope_title} · 跨年度季节周期极坐标回路',
        height=450,
    )
    fig.update_layout(margin=dict(l=36, r=36, t=62, b=40), legend=dict(orientation='h', y=-0.12, x=0.05, font=dict(size=10)))
    return fig


def create_small_multiples_sparklines(df: pd.DataFrame, top_n: int = 12) -> go.Figure | None:
    """Top N 城市月度碳排放小多图走势矩阵。"""
    if df is None or df.empty:
        return None
    data = _ensure_country(df)
    top_cities = data.groupby('city')['value'].sum().nlargest(top_n).index.tolist()
    if not top_cities:
        return None

    sub = data[data['city'].isin(top_cities)].copy()
    sub['ym'] = sub['date'].dt.to_period('M').dt.to_timestamp()
    daily = sub.groupby(['city', 'date', 'ym'], as_index=False)['value'].sum()
    monthly = daily.groupby(['city', 'ym'], as_index=False)['value'].mean().sort_values('ym')

    ncols = 4
    nrows = int(np.ceil(len(top_cities) / ncols))
    titles = [f'{i+1}. {CITY_NAME_CN.get(c, c)}' for i, c in enumerate(top_cities)]

    fig = make_subplots(
        rows=nrows, cols=ncols,
        subplot_titles=titles,
        shared_xaxes=True,
        vertical_spacing=0.11,
        horizontal_spacing=0.055,
    )
    for idx, c in enumerate(top_cities):
        r = idx // ncols + 1
        col = idx % ncols + 1
        cdf = monthly[monthly['city'] == c]
        fig.add_trace(
            go.Scatter(
                x=cdf['ym'], y=cdf['value'],
                mode='lines',
                fill='tozeroy',
                fillcolor='rgba(0, 210, 255, 0.14)',
                line=dict(color=ENDFIELD_CYAN, width=1.8),
                showlegend=False,
                hovertemplate=f'{CITY_NAME_CN.get(c, c)} %{{x|%Y-%m}}<br>%{{y:,.1f}} kt/日<extra></extra>',
            ),
            row=r, col=col,
        )
        if not cdf.empty:
            pk = cdf.loc[cdf['value'].idxmax()]
            fig.add_trace(
                go.Scatter(
                    x=[pk['ym']], y=[pk['value']],
                    mode='markers',
                    marker=dict(color=ENDFIELD_YELLOW, size=6.5, line=dict(color='#0F131A', width=0.8)),
                    showlegend=False,
                    hovertemplate=f'峰值 %{{x|%Y-%m}}: %{{y:,.1f}} kt/日<extra></extra>',
                ),
                row=r, col=col,
            )

    apply_high_data_ink(
        fig,
        title=f'Top {len(top_cities)} 城市月均日排放同步走势矩阵（黄点为历史峰值）',
        height=max(420, nrows * 175),
    )
    fig.update_layout(margin=dict(l=46, r=20, t=68, b=36))
    return fig


def create_animated_evolution(df: pd.DataFrame) -> go.Figure | None:
    """2019–2025 全球城市部门结构与排放体量动态演进。"""
    if df is None or df.empty:
        return None
    data = _ensure_country(df)
    full = data[data['year'] < 2026]
    if full.empty:
        full = data

    piv = full.pivot_table(index=['city', 'country', 'year'], columns='sector', values='value', aggfunc='sum', fill_value=0.0).reset_index()
    sec_cols = [c for c in ['Industry', 'Power', 'Residential', 'Ground Transport', 'Aviation'] if c in piv.columns]
    piv['total'] = piv[sec_cols].sum(axis=1)
    piv = piv[piv['total'] > 0].copy()
    if piv.empty:
        return None

    piv['ind_power_pct'] = (piv.get('Industry', 0) + piv.get('Power', 0)) / piv['total'] * 100.0
    piv['res_trans_pct'] = (piv.get('Residential', 0) + piv.get('Ground Transport', 0)) / piv['total'] * 100.0
    piv['city_cn'] = piv['city'].map(lambda c: CITY_NAME_CN.get(c, c))
    piv['region'] = piv['country'].map(lambda c: COUNTRY_REGION.get(c, '其他'))
    piv['year_str'] = piv['year'].astype(int).astype(str)

    fig = px.scatter(
        piv.sort_values('year'),
        x='ind_power_pct', y='res_trans_pct',
        animation_frame='year_str',
        animation_group='city',
        size='total',
        color='region',
        hover_name='city_cn',
        size_max=44,
        range_x=[0, 100],
        range_y=[0, 100],
        color_discrete_sequence=ENDFIELD_DISCRETE,
        labels={
            'ind_power_pct': '工业 + 电力占比 (%)',
            'res_trans_pct': '居民 + 交通占比 (%)',
            'region': '地理大区',
            'total': '年度总排放 (kt)',
            'year_str': '年份',
        },
    )
    apply_high_data_ink(
        fig,
        title='2019–2025 城市部门结构与排放体量动态演进',
        height=450,
    )
    fig.update_layout(
        margin=dict(l=52, r=18, t=72, b=50),
        legend=dict(orientation='h', y=1.08, x=0.0, title_text='', font=dict(size=10)),
    )
    return fig


# =====================================================================
# 地理空间分布与投影视图
# =====================================================================

REGION_GEO_BOUNDS = {
    '全球总览': None,
    '东亚放大': dict(lonaxis_range=[95, 150], lataxis_range=[18, 48]),
    '欧洲放大': dict(lonaxis_range=[-12, 44], lataxis_range=[35, 65]),
    '北美放大': dict(lonaxis_range=[-130, -65], lataxis_range=[16, 52]),
}


REGION_GLOBE_VIEWS = {
    '全球总览': dict(rotation=dict(lon=105, lat=25, roll=0), scale=1.0),
    '东亚放大': dict(rotation=dict(lon=118, lat=33, roll=0), scale=2.8),
    '欧洲放大': dict(rotation=dict(lon=14, lat=50, roll=0), scale=3.3),
    '北美放大': dict(rotation=dict(lon=-96, lat=38, roll=0), scale=2.7),
}


def create_projection_map(
    df: pd.DataFrame,
    projection: str = 'orthographic',
    color_col: str = 'total_emission',
    region_zoom: str = '全球总览',
    feat_df: pd.DataFrame | None = None,
) -> go.Figure | None:
    """球面正交投影 (Orthographic) 全球城市碳排放监测，支持区域聚焦与视角防回弹。"""
    feat = feat_df.copy() if feat_df is not None else compute_city_multidim_features(df)
    if feat is None or feat.empty:
        return None

    col = 'daily_mean' if color_col == 'daily_avg' else 'total_emission'
    vals = feat[col].astype(float).clip(lower=1.0)
    log_vals = np.log10(vals)

    feat['trend_arrow'] = np.where(feat['growth_pct'] >= 0, '▲ 增长', '▼ 下降')
    feat['symbol'] = np.where(feat['growth_pct'] >= 0, 'triangle-up', 'triangle-down')

    is_zoomed = region_zoom != '全球总览'
    marker_sizes = (9 + 14 * np.sqrt(vals / vals.max())) if is_zoomed else (6 + 13 * np.sqrt(vals / vals.max()))

    fig = go.Figure(go.Scattergeo(
        lat=feat['lat'],
        lon=feat['lon'],
        mode='markers+text' if is_zoomed else 'markers',
        text=feat['city_cn'],
        textposition='top center',
        textfont=dict(size=10, color='#F8FAFC'),
        customdata=np.stack([feat[col], feat['growth_pct'], feat['trend_arrow'], feat['country_cn']], axis=-1),
        hovertemplate=(
            '<b>%{text}</b> (%{customdata[3]})<br>'
            '排放量：%{customdata[0]:,.0f} 千吨 (kt CO₂)<br>'
            '2019→2025 变化：%{customdata[1]:+.1f}% (%{customdata[2]})<extra></extra>'
        ),
        marker=dict(
            size=marker_sizes,
            symbol=feat['symbol'],
            color=log_vals,
            colorscale=ENDFIELD_HEAT,
            opacity=0.90,
            line=dict(color='#0F131A', width=0.9),
            showscale=True,
            colorbar=dict(title='对数排放<br>log₁₀(kt)', len=0.76, thickness=13, x=1.01),
        ),
    ))
    view = REGION_GLOBE_VIEWS.get(region_zoom, REGION_GLOBE_VIEWS['全球总览'])
    fig.update_geos(
        projection_type=projection,
        projection_rotation=view['rotation'],
        projection_scale=view['scale'],
        bgcolor=ENDFIELD_PLOT,
        showland=True, landcolor='#1E2634',
        showocean=True, oceancolor='#0D1219',
        showcountries=True, countrycolor='#334155',
        showcoastlines=True, coastlinecolor='#475569',
        showframe=False,
    )
    apply_high_data_ink(
        fig,
        title=f'全球城市碳排放监测 · {region_zoom} · 球面正交投影 (Orthographic)（▲增 / ▼降）',
        height=450,
    )
    fig.update_layout(margin=dict(l=8, r=76, t=50, b=8), uirevision=f'globe_{region_zoom}')
    return fig


def create_choropleth_vs_cartogram(df: pd.DataFrame) -> tuple[go.Figure | None, go.Figure | None]:
    """国家等值区间地图 vs 气泡变形面积矫正图（Dorling Cartogram）。"""
    if df is None or df.empty:
        return None, None
    data = _ensure_country(df)
    c_agg = data.groupby('country', as_index=False).agg(
        total_emission=('value', 'sum'),
        n_cities=('city', 'nunique'),
    )
    lat_map = data.groupby('country')['city'].apply(
        lambda s: np.mean([CITY_LAT_LON.get(c, [0, 0])[0] for c in s.unique()])
    )
    lon_map = data.groupby('country')['city'].apply(
        lambda s: np.mean([CITY_LAT_LON.get(c, [0, 0])[1] for c in s.unique()])
    )
    c_agg['lat'] = c_agg['country'].map(lat_map)
    c_agg['lon'] = c_agg['country'].map(lon_map)
    c_agg['iso3'] = c_agg['country'].map(COUNTRY_ISO3)
    c_agg['country_cn'] = c_agg['country'].map(lambda c: COUNTRY_NAME_CN.get(c, c))
    c_agg['per_city_emission'] = c_agg['total_emission'] / c_agg['n_cities']

    fig_choro = go.Figure(go.Choropleth(
        locations=c_agg['iso3'],
        z=np.log10(1.0 + c_agg['total_emission']),
        text=c_agg['country_cn'],
        customdata=np.stack([c_agg['total_emission'], c_agg['n_cities'], c_agg['per_city_emission']], axis=-1),
        colorscale=ENDFIELD_HEAT,
        colorbar=dict(title='log₁₀(总量)', thickness=12, len=0.78),
        hovertemplate=(
            '<b>%{text}</b><br>'
            '采样城市：%{customdata[1]} 座<br>'
            '采样总排放：%{customdata[0]:,.0f} kt CO₂<br>'
            '单城均值：%{customdata[2]:,.0f} kt CO₂<extra></extra>'
        ),
    ))
    fig_choro.update_geos(
        projection_type='natural earth',
        bgcolor=ENDFIELD_PLOT,
        showland=True, landcolor='#1E2634',
        showocean=True, oceancolor='#0D1219',
        showcountries=True, countrycolor='#334155',
        showframe=False,
    )
    apply_high_data_ink(fig_choro, title='国家等值区间地图（按地理边界着色）', height=430)
    fig_choro.update_layout(margin=dict(l=4, r=4, t=50, b=4))

    pos = c_agg[['lon', 'lat']].to_numpy(dtype=float).copy()
    radii = 3.8 + 15.5 * np.sqrt(c_agg['total_emission'].to_numpy(dtype=float) / c_agg['total_emission'].max())
    for _ in range(120):
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                diff = pos[j] - pos[i]
                dist = np.linalg.norm(diff)
                min_dist = radii[i] + radii[j] + 1.8
                if dist < min_dist:
                    direction = diff / (dist + 1e-6) if dist > 1e-6 else np.array([1.0, 0.0])
                    push = 0.5 * (min_dist - dist) * direction
                    pos[i] -= push
                    pos[j] += push

    fig_carto = go.Figure()
    fig_carto.add_trace(go.Scatter(
        x=pos[:, 0], y=pos[:, 1],
        mode='markers+text',
        text=[f'{cn}' if r >= 8.5 else '' for cn, r in zip(c_agg['country_cn'], radii)],
        textposition='middle center',
        textfont=dict(size=9.5, color='#0F131A', family='Microsoft YaHei'),
        customdata=np.stack([c_agg['country_cn'], c_agg['total_emission'], c_agg['n_cities']], axis=-1),
        hovertemplate=(
            '<b>%{customdata[0]}</b><br>'
            '采样总排放：%{customdata[1]:,.0f} kt CO₂<br>'
            '采样城市：%{customdata[2]} 座<extra></extra>'
        ),
        marker=dict(
            size=radii * 3.0,
            color=np.log10(1.0 + c_agg['total_emission']),
            colorscale=ENDFIELD_HEAT,
            line=dict(color='#0F131A', width=1.1),
            opacity=0.92,
            showscale=True,
            colorbar=dict(title='log₁₀(总量)', thickness=12, len=0.78),
        ),
    ))
    fig_carto.update_xaxes(title_text='相对经度（防重叠力导向布局）', showgrid=False, zeroline=False)
    fig_carto.update_yaxes(title_text='相对纬度', showgrid=False, zeroline=False)
    apply_high_data_ink(fig_carto, title='气泡变形统计图 Dorling Cartogram（面积 ∝ 排放量）', height=430)
    return fig_choro, fig_carto


def create_cluster_bubbleset_map(
    df: pd.DataFrame,
    region_zoom: str = '全球总览',
    feat_df: pd.DataFrame | None = None,
) -> go.Figure | None:
    """城市排放类型地理集聚气泡集地图，支持局部放大避免密集城市点重叠。"""
    feat = feat_df.copy() if feat_df is not None else compute_city_multidim_features(df)
    if feat is None or feat.empty:
        return None

    cluster_colors = {
        '簇 0：平稳低波动型': (ENDFIELD_CYAN, 'rgba(0, 210, 255, 0.16)'),
        '簇 1：强季节供暖波动型': (ENDFIELD_YELLOW, 'rgba(245, 224, 39, 0.20)'),
        '簇 2：超高排放核心型': (ENDFIELD_ORANGE, 'rgba(255, 107, 43, 0.26)'),
    }

    is_zoomed = region_zoom != '全球总览'
    fig = go.Figure()
    for cl, (line_col, fill_col) in cluster_colors.items():
        sub_c = feat[feat['cluster_label'] == cl]
        for reg, grp in sub_c.groupby('region'):
            if len(grp) >= 3:
                pts = grp[['lon', 'lat']].to_numpy(dtype=float)
                if (pts[:, 0].max() - pts[:, 0].min()) > 120.0:
                    continue
                try:
                    hull = ConvexHull(pts)
                    hv = pts[hull.vertices[::-1]]
                    center = hv.mean(axis=0)
                    hv_pad = center + (hv - center) * 1.15
                    lons = list(hv_pad[:, 0]) + [hv_pad[0, 0]]
                    lats = list(hv_pad[:, 1]) + [hv_pad[0, 1]]
                    fig.add_trace(go.Scattergeo(
                        lon=lons, lat=lats,
                        mode='lines',
                        fill='toself',
                        fillcolor=fill_col,
                        line=dict(color=line_col, width=1.3, dash='dot'),
                        name=f'{cl} · {reg}',
                        showlegend=False,
                        hoverinfo='skip',
                    ))
                except Exception:
                    pass

        if not sub_c.empty:
            fig.add_trace(go.Scattergeo(
                lon=sub_c['lon'], lat=sub_c['lat'],
                mode='markers+text' if is_zoomed else 'markers',
                name=cl,
                text=sub_c['city_cn'],
                textposition='top center',
                textfont=dict(size=9.5, color='#F8FAFC'),
                customdata=np.stack([sub_c['country_cn'], sub_c['daily_mean'], sub_c['seasonality']], axis=-1),
                hovertemplate=(
                    '<b>%{text}</b> (%{customdata[0]})<br>'
                    f'{cl}<br>'
                    '日均排放：%{customdata[1]:,.1f} kt/日<br>'
                    '季节强度：%{customdata[2]:.2f}<extra></extra>'
                ),
                marker=dict(
                    size=(8 + 13 * np.sqrt(sub_c['daily_mean'] / feat['daily_mean'].max())) if is_zoomed else (6 + 12 * np.sqrt(sub_c['daily_mean'] / feat['daily_mean'].max())),
                    color=line_col,
                    line=dict(color='#0F131A', width=0.9),
                    opacity=0.90,
                ),
            ))

    geo_kwargs = dict(
        projection_type='mercator' if is_zoomed else 'eckert4',
        bgcolor=ENDFIELD_PLOT,
        showland=True, landcolor='#1E2634',
        showocean=True, oceancolor='#0D1219',
        showcountries=True, countrycolor='#334155',
        showframe=False,
    )
    bounds = REGION_GEO_BOUNDS.get(region_zoom)
    if bounds:
        geo_kwargs.update(bounds)
    fig.update_geos(**geo_kwargs)
    apply_high_data_ink(fig, title=f'城市排放聚类与空间集聚轮廓（{region_zoom}）', height=430)
    fig.update_layout(
        legend=dict(orientation='h', y=1.06, x=0.0, font=dict(size=10.5)),
        margin=dict(l=8, r=8, t=70, b=8),
    )
    return fig
