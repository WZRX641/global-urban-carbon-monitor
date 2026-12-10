import streamlit as st
import pandas as pd

from src.config import (
    CITY_NAME_CN, CITY_COUNTRY, SECTOR_NAME_CN,
    CLEAN_CSV, load_b_data,
    D_METRICS_FILE, D_FORECAST_FILE,
)
from src.visualization import (
    compute_city_multidim_features,
    create_forecast_trend,
    create_visual_cleaning_matrix, create_log_transform_comparison,
    create_lowess_residual_trend, create_scale_comparison_ranking,
    create_sector_sankey, create_sector_stacked_bar, create_sector_boxplot,
    create_pca_cluster_scatter, create_parallel_coordinates,
    create_calendar_heatmap, create_periodic_spiral,
    create_small_multiples_sparklines, create_animated_evolution,
    create_projection_map, create_choropleth_vs_cartogram,
    create_cluster_bubbleset_map,
    create_story_anomaly_radar,
    create_ch7_mds_semantic_map, create_ch7_radviz_spring,
    create_ch7_splom, create_ch7_mosaic_plot,
    create_ch7_star_radar, create_ch7_dust_and_magnet,
)

# ===== 页面配置 =====
st.set_page_config(
    page_title='全球城市二氧化碳 (CO₂) 排放多维监测终端',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ===== 明日方舟 / 终末地风格工业暗色样式（无冗余反斜杠与无意义英文） =====
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B0E14;
        background-image:
            radial-gradient(rgba(245, 224, 39, 0.04) 1px, transparent 1px),
            linear-gradient(180deg, #0D1117 0%, #090C11 100%);
        background-size: 24px 24px, 100% 100%;
        color: #E6EDF3;
    }
    .block-container {
        padding-top: 2.5rem !important;
        padding-bottom: 1.2rem !important;
        padding-left: 2.4rem !important;
        padding-right: 2.4rem !important;
        max-width: 100% !important;
    }
    header[data-testid="stHeader"] {
        background: transparent;
        height: 2.0rem;
    }
    div[data-testid="stToolbar"],
    div[data-testid="stDeployButton"],
    #MainMenu,
    footer {
        display: none !important;
        visibility: hidden !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #10151E !important;
        border-right: 1px solid #263142;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 0.9rem !important;
    }
    /* 顶部标题横幅 */
    .ef-banner {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: linear-gradient(90deg, #161C27 0%, #121720 65%, #1A202C 100%);
        border: 1px solid #2A3648;
        border-left: 5px solid #F5E027;
        padding: 11px 18px;
        margin-bottom: 10px;
        clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 0 100%);
    }
    .ef-title {
        font-size: 21px;
        font-weight: 800;
        letter-spacing: 0.6px;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.25;
    }
    .ef-sub {
        font-size: 11.5px;
        color: #94A3B8;
        margin-top: 3px;
    }
    .ef-badges {
        display: flex;
        gap: 8px;
        align-items: center;
        flex-wrap: wrap;
    }
    .ef-badge {
        background: rgba(245, 224, 39, 0.12);
        border: 1px solid rgba(245, 224, 39, 0.55);
        color: #F5E027;
        font-size: 11.5px;
        font-weight: 700;
        padding: 3px 10px;
        white-space: nowrap;
    }
    .ef-badge-cyan {
        background: rgba(0, 210, 255, 0.12);
        border: 1px solid rgba(0, 210, 255, 0.55);
        color: #00D2FF;
    }
    /* 六联紧凑指标卡（强制单行不换行） */
    .ef-kpi-grid {
        display: grid;
        grid-template-columns: repeat(6, 1fr);
        gap: 8px;
        margin-bottom: 10px;
    }
    .ef-kpi {
        background: #141922;
        border: 1px solid #263142;
        border-top: 2px solid #00D2FF;
        padding: 8px 11px;
        clip-path: polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 0 100%);
    }
    .ef-kpi.accent-yellow { border-top-color: #F5E027; }
    .ef-kpi.accent-orange { border-top-color: #FF6B2B; }
    .ef-kpi.accent-green  { border-top-color: #10B981; }
    .ef-kpi-label {
        font-size: 11px;
        color: #94A3B8;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .ef-kpi-val {
        font-size: 18px;
        font-weight: 800;
        color: #F8FAFC;
        margin-top: 2px;
        white-space: nowrap;
    }
    .ef-kpi-sub {
        font-size: 10.5px;
        color: #F5E027;
        margin-top: 1px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    /* 分区标题条 */
    .ef-sec-bar {
        display: flex;
        align-items: center;
        gap: 8px;
        background: linear-gradient(90deg, rgba(245,224,39,0.14) 0%, rgba(20,25,34,0.85) 48%, transparent 100%);
        border-left: 3px solid #F5E027;
        padding: 5px 11px;
        margin: 6px 0 8px 0;
        font-size: 13px;
        font-weight: 700;
        color: #F1F5F9;
    }
    /* 顶部单页导航（st.radio 水平按钮化，仅渲染当前页实现极速响应） */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex;
        flex-wrap: nowrap;
        gap: 6px;
        background: #10151E;
        border: 1px solid #263142;
        padding: 5px 6px;
        margin-bottom: 8px;
        width: 100%;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label {
        flex: 1 1 0;
        justify-content: center;
        background: #161C27;
        border: 1px solid #243042;
        padding: 7px 10px !important;
        margin: 0 !important;
        cursor: pointer;
        transition: all 0.12s ease;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {
        border-color: #F5E027;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-checked="true"],
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
        background: #F5E027 !important;
        border-color: #F5E027 !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p {
        color: #0B0E14 !important;
        font-weight: 800 !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
        display: none;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label p {
        color: #CBD5E1;
        font-size: 13px;
        font-weight: 700;
        white-space: nowrap;
    }
    div[data-testid="stPlotlyChart"] {
        border: 1px solid #243042;
        background: #141922;
        padding: 4px;
        margin-bottom: 8px;
    }
    div[data-testid="column"] {
        padding-left: 4px !important;
        padding-right: 4px !important;
    }
    .ef-side-head {
        background: #171E2B;
        border-left: 3px solid #F5E027;
        padding: 5px 9px;
        font-size: 12.5px;
        font-weight: 700;
        color: #F5E027;
        margin: 8px 0 8px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ===== 数据加载与高速缓存（避免每次交互重扫 62 万行） =====
@st.cache_data(show_spinner=False)
def load_clean_data():
    df = pd.read_csv(CLEAN_CSV)
    df['date'] = pd.to_datetime(df['date'])
    if 'country' not in df.columns:
        df['country'] = df['city'].map(CITY_COUNTRY).fillna('未知')
    return df


@st.cache_data(show_spinner=False)
def get_filtered_state(
    countries_t: tuple[str, ...],
    cities_t: tuple[str, ...],
    sectors_t: tuple[str, ...],
    year_range: tuple[int, int],
):
    raw = load_clean_data()
    mask = (raw['year'] >= year_range[0]) & (raw['year'] <= year_range[1])
    if cities_t:
        mask &= raw['city'].isin(cities_t)
    if countries_t:
        mask &= raw['country'].isin(countries_t)
    if sectors_t:
        mask &= raw['sector'].isin(sectors_t)
    sub = raw[mask]
    if sub.empty:
        return sub, pd.DataFrame(), {}, pd.DataFrame()

    ann = sub.groupby(['city', 'year'], as_index=False).agg(
        total_emission=('value', 'sum'),
        days=('date', 'nunique'),
    )
    ann['daily_avg'] = ann['total_emission'] / ann['days']

    sec_shares = sub.groupby('sector')['value'].sum()
    kpi = {
        'records': len(sub),
        'city_count': int(ann['city'].nunique()),
        'country_count': int(sub['country'].nunique()),
        'total_emission': float(ann['total_emission'].sum()),
        'daily_avg_all': float(sub['value'].sum() / sub['date'].nunique()),
        'peak_year': int(ann.groupby('year')['total_emission'].sum().idxmax()),
        'max_city_cn': CITY_NAME_CN.get(ann.groupby('city')['total_emission'].sum().idxmax(), ''),
        'ind_pow_pct': float((sec_shares.get('Industry', 0) + sec_shares.get('Power', 0)) / (sec_shares.sum() + 1e-9) * 100.0),
    }
    feat = compute_city_multidim_features(sub)
    return sub, ann, kpi, feat


df = load_clean_data()
b_data = load_b_data()
city_name_en_map = {v: k for k, v in CITY_NAME_CN.items()}

# ===== 侧边栏筛选控制 =====
with st.sidebar:
    st.markdown('<div class="ef-side-head">全局联动筛选</div>', unsafe_allow_html=True)

    all_countries = sorted(df['country'].unique())
    selected_countries = st.multiselect('国家与区域（默认全选）', all_countries)

    if selected_countries:
        city_pool = df[df['country'].isin(selected_countries)]['city'].unique()
    else:
        city_pool = df['city'].unique()
    all_cities_cn = sorted(CITY_NAME_CN.get(c, c) for c in city_pool)
    selected_cities_cn = st.multiselect('目标城市（默认全选）', all_cities_cn)
    selected_cities = [city_name_en_map.get(c, c) for c in selected_cities_cn]

    all_sectors = sorted(df['sector'].unique())
    selected_sectors = st.multiselect(
        '排放部门（默认全选）', all_sectors,
        format_func=lambda s: SECTOR_NAME_CN.get(s, s),
    )

    y_min, y_max = int(df['year'].min()), int(df['year'].max())
    year_range = st.slider('监测年份区间', y_min, y_max, (y_min, y_max))

    metric_selected = st.selectbox('主量度口径', ['总排放量', '日均排放'])
    metric_col = 'daily_avg' if metric_selected == '日均排放' else 'total_emission'


# ===== 缓存读取筛选结果 =====
sub, ann, kpi, feat_cached = get_filtered_state(
    tuple(sorted(selected_countries)),
    tuple(sorted(selected_cities)),
    tuple(sorted(selected_sectors)),
    year_range,
)

if sub.empty:
    st.warning('当前筛选条件下无匹配监测记录，请调整左侧筛选参数。')
    st.stop()

# ===== 顶部横幅 =====
st.markdown(
    f"""
    <div class="ef-banner">
      <div>
        <div class="ef-title">全球城市二氧化碳 (CO₂) 排放多维时空监测终端</div>
        <div class="ef-sub">数据源：Carbon Monitor Cities（2019–2026 城市级逐日分部门监测面板） · 当前区间：{year_range[0]}–{year_range[1]} 年</div>
      </div>
      <div class="ef-badges">
        <div class="ef-badge">实时监测就绪</div>
        <div class="ef-badge ef-badge-cyan">有效记录 {kpi['records']:,} 条</div>
        <div class="ef-badge ef-badge-cyan">{kpi['city_count']} 城 · {kpi['country_count']} 国</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ===== 六联紧凑指标卡片 =====
st.markdown(
    f"""
    <div class="ef-kpi-grid">
      <div class="ef-kpi accent-yellow">
        <div class="ef-kpi-label">累计总排放 (kt CO₂)</div>
        <div class="ef-kpi-val">{kpi['total_emission']/1e4:,.1f} 万千吨</div>
        <div class="ef-kpi-sub">{kpi['total_emission']:,.0f} kt</div>
      </div>
      <div class="ef-kpi">
        <div class="ef-kpi-label">区域日均排放 (kt/日)</div>
        <div class="ef-kpi-val">{kpi['daily_avg_all']:,.1f} kt</div>
        <div class="ef-kpi-sub">单日合计排放均值</div>
      </div>
      <div class="ef-kpi accent-orange">
        <div class="ef-kpi-label">最高排放城市</div>
        <div class="ef-kpi-val">{kpi['max_city_cn']}</div>
        <div class="ef-kpi-sub">监测区间累计居首</div>
      </div>
      <div class="ef-kpi accent-green">
        <div class="ef-kpi-label">工业与电力占比</div>
        <div class="ef-kpi-val">{kpi['ind_pow_pct']:.1f}%</div>
        <div class="ef-kpi-sub">能源生产端主导权重</div>
      </div>
      <div class="ef-kpi accent-yellow">
        <div class="ef-kpi-label">排放峰值年份</div>
        <div class="ef-kpi-val">{kpi['peak_year']} 年</div>
        <div class="ef-kpi-sub">监测周期年度最高</div>
      </div>
      <div class="ef-kpi">
        <div class="ef-kpi-label">活跃监测节点</div>
        <div class="ef-kpi-val">{kpi['city_count']} 城 · {kpi['country_count']} 国</div>
        <div class="ef-kpi-sub">5 大排放部门全覆盖</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ===== 极速单页导航栏（仅计算和渲染当前激活页，切换丝滑无卡顿） =====
NAV_PAGES = [
    '态势总览',
    '空间格局',
    '时空节律',
    '排行构成',
    '高维探索',
    '质量诊断',
]
active_page = st.radio('导航页面', NAV_PAGES, horizontal=True, label_visibility='collapsed')


def show_chart(fig):
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True, config={'displaylogo': False})
    else:
        st.info('当前筛选条件下数据不足以渲染该视图。')


# ---------- 页面 1：态势总览 ----------
if active_page == '态势总览':
    st.markdown('<div class="ef-sec-bar">全球城市排放地理态势</div>', unsafe_allow_html=True)
    m_left, m_right = st.columns([2.55, 1.0], gap='medium')
    with m_right:
        zoom_main = st.selectbox('球体观测区域', ['全球总览', '东亚放大', '欧洲放大', '北美放大'], key='zoom_main')
        top5 = ann.groupby('city', as_index=False)['total_emission'].sum().nlargest(5, 'total_emission')
        rows_html = ''.join(
            f'<div style="display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid #243042;font-size:12.5px;">'
            f'<span style="color:#E2E8F0;font-weight:700;">{i+1}. {CITY_NAME_CN.get(r.city, r.city)}</span>'
            f'<span style="color:#F5E027;font-family:Consolas,monospace;">{r.total_emission/1e4:,.1f} 万kt</span></div>'
            for i, r in enumerate(top5.itertuples())
        )
        st.markdown(
            f'<div style="background:#141922;border:1px solid #263142;border-top:2px solid #F5E027;padding:12px 14px;margin-top:6px;">'
            f'<div style="font-size:12.5px;font-weight:700;color:#F8FAFC;margin-bottom:8px;">Top 5 排放城市</div>'
            f'{rows_html}'
            f'</div>',
            unsafe_allow_html=True,
        )
    with m_left:
        show_chart(create_projection_map(sub, projection='orthographic', color_col=metric_col, region_zoom=zoom_main, feat_df=feat_cached))

    st.markdown('<div class="ef-sec-bar">单日排放异常脉冲监测 (z-score)</div>', unsafe_allow_html=True)
    zc1, _ = st.columns([1.2, 2.8])
    with zc1:
        z_thr = st.slider('异常标准分阈值 (z-score)', 2.5, 6.0, 3.5, 0.5, key='z_thr_main')
    show_chart(create_story_anomaly_radar(sub, z_threshold=z_thr))

    st.markdown('<div class="ef-sec-bar">月度日均排放平滑趋势 (LOWESS) 与残差诊断</div>', unsafe_allow_html=True)
    lc1, _ = st.columns([1.2, 2.8])
    with lc1:
        lowess_frac = st.slider('局部加权平滑带宽 (LOWESS)', 0.08, 0.40, 0.18, 0.02, key='lowess_main')
    show_chart(create_lowess_residual_trend(sub, frac=lowess_frac))

# ---------- 页面 2：空间格局 ----------
elif active_page == '空间格局':
    st.markdown('<div class="ef-sec-bar">国家等值区间地图 (Choropleth) vs 气泡变形面积矫正图 (Cartogram)</div>', unsafe_allow_html=True)
    fig_choro, fig_carto = create_choropleth_vs_cartogram(sub)
    g1, g2 = st.columns(2, gap='medium')
    with g1:
        show_chart(fig_choro)
    with g2:
        show_chart(fig_carto)

    st.markdown('<div class="ef-sec-bar">城市排放聚类空间集聚轮廓</div>', unsafe_allow_html=True)
    cm_left, cm_right = st.columns([2.55, 1.0], gap='medium')
    with cm_right:
        zoom_cluster = st.selectbox('聚类地图观测范围', ['全球总览', '东亚放大', '欧洲放大', '北美放大'], key='zoom_cluster')
        cl_counts = feat_cached['cluster_label'].value_counts() if not feat_cached.empty else pd.Series(dtype=int)
        cl_html = ''.join(
            f'<div style="display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid #243042;font-size:12px;">'
            f'<span style="color:#E2E8F0;">{k}</span>'
            f'<span style="color:#00D2FF;font-weight:700;">{int(v)} 城</span></div>'
            for k, v in cl_counts.items()
        )
        st.markdown(
            f'<div style="background:#141922;border:1px solid #263142;border-top:2px solid #00D2FF;padding:12px 14px;margin-top:6px;">'
            f'<div style="font-size:12.5px;font-weight:700;color:#F8FAFC;margin-bottom:8px;">空间聚类画像统计</div>'
            f'{cl_html}'
            f'</div>',
            unsafe_allow_html=True,
        )
    with cm_left:
        show_chart(create_cluster_bubbleset_map(sub, region_zoom=zoom_cluster, feat_df=feat_cached))

    st.markdown('<div class="ef-sec-bar">主要国家与区域至五大排放部门碳流向桑基图 (Sankey)</div>', unsafe_allow_html=True)
    show_chart(create_sector_sankey(sub, top_countries=8))

# ---------- 页面 3：时空节律 ----------
elif active_page == '时空节律':
    avail_cities = sorted(sub['city'].unique())
    default_city_idx = avail_cities.index('Shanghai') if 'Shanghai' in avail_cities else 0
    avail_years = sorted([int(y) for y in sub['year'].unique()])
    default_yr_idx = avail_years.index(2020) if 2020 in avail_years else len(avail_years) - 1

    st.markdown('<div class="ef-sec-bar">逐日排放日历热力矩阵</div>', unsafe_allow_html=True)
    ctrl1, ctrl2, _ = st.columns([1.2, 0.8, 2.0])
    with ctrl1:
        cal_city = st.selectbox(
            '聚焦监测城市',
            ['__ALL__'] + avail_cities,
            index=default_city_idx + 1,
            format_func=lambda c: '全部所选城市合计' if c == '__ALL__' else CITY_NAME_CN.get(c, c),
        )
    with ctrl2:
        cal_year = st.selectbox('日历监测年份', avail_years, index=default_yr_idx)

    cal_target = None if cal_city == '__ALL__' else cal_city
    show_chart(create_calendar_heatmap(sub, city=cal_target, year=cal_year))

    st.markdown('<div class="ef-sec-bar">跨年度极坐标周期回路与 2019–2025 结构动态演进</div>', unsafe_allow_html=True)
    t1, t2 = st.columns([1.0, 1.15])
    with t1:
        show_chart(create_periodic_spiral(sub, city=cal_target))
    with t2:
        show_chart(create_animated_evolution(sub))

    st.markdown('<div class="ef-sec-bar">Top 12 核心城市月度排放同步走势小多图</div>', unsafe_allow_html=True)
    show_chart(create_small_multiples_sparklines(sub, top_n=12))

# ---------- 页面 4：排行构成 ----------
elif active_page == '排行构成':
    st.markdown('<div class="ef-sec-bar">Top 15 城市双尺度累计排行与五部门占比堆叠对比</div>', unsafe_allow_html=True)
    k1, k2 = st.columns(2)
    with k1:
        show_chart(create_scale_comparison_ranking(sub, top_n=15))
    with k2:
        show_chart(create_sector_stacked_bar(sub, top_n=15))

    st.markdown('<div class="ef-sec-bar">地理大区 × 排放部门马赛克图 (Mosaic) 与离散分布盒须图</div>', unsafe_allow_html=True)
    k3, k4 = st.columns([1.15, 1.0])
    with k3:
        show_chart(create_ch7_mosaic_plot(sub))
    with k4:
        show_chart(create_sector_boxplot(sub))

    st.markdown('<div class="ef-sec-bar">代表性城市短期 7 日排放预测与评估指标 (R² / MAE / MAPE)</div>', unsafe_allow_html=True)
    selected_forecast_city = None
    try:
        forecast_cities = pd.read_csv(D_FORECAST_FILE)['city'].unique().tolist()
        fc1, _ = st.columns([1.2, 2.8])
        with fc1:
            selected_forecast_city = st.selectbox(
                '预测目标城市',
                forecast_cities,
                format_func=lambda c: CITY_NAME_CN.get(c, c),
                key='forecast_city_rank',
            )
    except Exception:
        pass
    p1, p2 = st.columns([1.25, 1.0])
    with p1:
        f_fig = create_forecast_trend(selected_forecast_city)
        if not isinstance(f_fig, str):
            show_chart(f_fig)
    with p2:
        try:
            mdf = pd.read_csv(D_METRICS_FILE)
            mdf['城市'] = mdf['city'].map(lambda c: CITY_NAME_CN.get(c, c))
            mdf['模型'] = mdf['model'].str.replace('LinearRegression(baseline)', '线性基线', regex=False).str.replace('RandomForest', '随机森林', regex=False)
            show_m = mdf[['城市', '模型', 'R2', 'MAE', 'MAPE']].rename(columns={'R2': 'R²', 'MAPE': 'MAPE(%)'}).round(3)
            st.dataframe(show_m, hide_index=True, use_container_width=True, height=400)
        except Exception:
            st.info('预测评估表未加载')

# ---------- 页面 5：高维探索 ----------
elif active_page == '高维探索':
    st.markdown('<div class="ef-sec-bar">城市排放属性引力场与弹簧径向布局 (RadViz)</div>', unsafe_allow_html=True)
    m_cols = st.columns(6)
    w_total = m_cols[0].slider('高排放总量', 0.0, 3.0, 1.2, 0.2)
    w_ind = m_cols[1].slider('工业主导', 0.0, 3.0, 1.6, 0.2)
    w_pow = m_cols[2].slider('电力主导', 0.0, 3.0, 0.8, 0.2)
    w_res = m_cols[3].slider('居民供暖', 0.0, 3.0, 1.6, 0.2)
    w_tra = m_cols[4].slider('地面交通', 0.0, 3.0, 1.0, 0.2)
    w_sea = m_cols[5].slider('强季节波动', 0.0, 3.0, 1.2, 0.2)
    magnet_weights = {
        'log_emission': w_total, 'industry_pct': w_ind, 'power_pct': w_pow,
        'residential_pct': w_res, 'transport_pct': w_tra, 'seasonality': w_sea,
    }
    hd1, hd2 = st.columns([1.12, 1.0])
    with hd1:
        show_chart(create_ch7_dust_and_magnet(sub, weights=magnet_weights, feat_df=feat_cached))
    with hd2:
        show_chart(create_ch7_radviz_spring(sub))

    st.markdown('<div class="ef-sec-bar">主成分分析 (PCA) 特征空间 vs 多维尺度分析 (MDS) 语义空间</div>', unsafe_allow_html=True)
    hd3, hd4 = st.columns(2)
    with hd3:
        show_chart(create_pca_cluster_scatter(sub))
    with hd4:
        show_chart(create_ch7_mds_semantic_map(sub))

    st.markdown('<div class="ef-sec-bar">城市聚类星形雷达图与多维特征平行坐标</div>', unsafe_allow_html=True)
    hd5, hd6 = st.columns([1.0, 1.38])
    with hd5:
        show_chart(create_ch7_star_radar(sub))
    with hd6:
        show_chart(create_parallel_coordinates(sub))

    with st.expander('展开查看五维核心指标散点矩阵 (SPLOM)'):
        show_chart(create_ch7_splom(sub))

# ---------- 页面 6：质量诊断 ----------
else:
    st.markdown('<div class="ef-sec-bar">原始尺度与对数变换分布诊断</div>', unsafe_allow_html=True)
    show_chart(create_log_transform_comparison(sub))

    st.markdown('<div class="ef-sec-bar">城市 × 部门结构性零值缺失矩阵与质量摘要</div>', unsafe_allow_html=True)
    q1, q2 = st.columns([1.45, 1.0], gap='medium')
    with q1:
        show_chart(create_visual_cleaning_matrix(sub))
    with q2:
        qs = b_data.get('quality_summary')
        if qs is not None:
            qs_show = qs.T.reset_index()
            qs_show.columns = ['质量核查项', '统计结果']
            qs_show['统计结果'] = qs_show['统计结果'].astype(str)
            st.dataframe(qs_show, hide_index=True, use_container_width=True, height=420)

    st.markdown('<div class="ef-sec-bar">全样本城市排放排行明细 (Top 20)</div>', unsafe_allow_html=True)
    cr = b_data.get('city_ranking')
    if cr is not None:
        cr_show = cr.head(20).copy()
        cr_show['城市'] = cr_show['city'].map(lambda c: CITY_NAME_CN.get(c, c))
        cr_show = cr_show.rename(columns={
            'rank_by_total': '排名',
            'total_emissions': '累计排放(kt)',
            'avg_emissions': '单部门日均(kt)',
            'peak_emissions': '峰值日(kt)',
            'volatility_cv': '波动系数(CV)',
        })
        st.dataframe(
            cr_show[['排名', '城市', '累计排放(kt)', '单部门日均(kt)', '峰值日(kt)', '波动系数(CV)']].round(2),
            hide_index=True, use_container_width=True, height=340,
        )
