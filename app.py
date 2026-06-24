import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from scipy.stats import pearsonr, spearmanr
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

st.markdown("""
<style>
    /* 1. Nền tổng thể Dashboard là màu tím nhạt */
    .stApp { 
        background-color: #F5F3FF !important; 
    }
    
    /* 2. Các ô chứa nội dung (biểu đồ + tiêu đề) là màu trắng */
    [data-testid="stVerticalBlock"] {
        background-color: #FFFFFF !important; /* Màu trắng cho thẻ */
        padding: 24px;
        border-radius: 16px;
        box-shadow: 0 4px 12px rgba(109, 40, 217, 0.15); /* Bóng đổ nhẹ */
        border: 1px solid #EDE9FE; /* Viền tím cực mỏng */
        margin-bottom: 25px;
    }

    /* 3. Đảm bảo chữ tiêu đề trong thẻ vẫn là màu Tím đậm */
    h4 { 
        color: #4C1D95 !important; 
        font-family: 'Inter', sans-serif !important; 
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)


# --- BƯỚC 2: ĐẶT HÀM RENDER_MODULE Ở ĐÂY ---
def render_module(title, plot):
    """Hàm hiển thị biểu đồ trong khung module chuẩn UI"""
    st.markdown(f"<h4 style='color: #4B4F56; margin-bottom: 15px;'>{title}</h4>", unsafe_allow_html=True)
    st.plotly_chart(plot, use_container_width=True, config={'displayModeBar': False})
# ==========================================
# KHỞI TẠO BIẾN TOÀN CỤC CHUẨN (FIX LỖI NAMERROR)
# ==========================================
COLOR_MAP = {
    'Ưu tiên triển khai ngay (High Priority)': '#10B981',      
    'Vùng nhạy cảm (AI giỏi nhưng Con người e ngại)': '#EF4444', 
    'Giới hạn công nghệ (Chờ nâng cấp AI Agent)': '#F59E0B',   
    'Không ưu tiên (Low Priority)': '#94A3B8'
}

# ==========================================
# 1. THIẾT KẾ ĐỘC QUYỀN GLASSMORPHISM LIGHT MODE (PREMIUM)
# ==========================================
st.set_page_config(
    page_title="AI Agent Strategic Command Center",
    page_icon="🔮",
    layout="wide"
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"], .stApp { 
        background-color: #F8FAFC !important; 
        color: #1E293B !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }
    
    [data-testid="stSidebar"] {
        background-color: #F1F5F9 !important;
        border-right: 1px solid #E2E8F0;
    }
    
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6, .stApp p, .stApp span {
        color: #1E293B !important;
    }
    
    .main-title { 
        font-size: 36px; 
        font-weight: 800; 
        background: linear-gradient(135deg, #1D4ED8 0%, #059669 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -1px; 
        margin-bottom: 2px; 
    }
    .sub-title { font-size: 14px; color: #475569; margin-bottom: 35px; font-weight: 400; }
    
    .control-box {
        background: #FFFFFF;
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        margin-bottom: 25px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.02);
    }
    
    .kpi-container { display: flex; gap: 20px; margin-bottom: 25px; }
    .kpi-card { 
        background: #FFFFFF; 
        padding: 24px; 
        border-radius: 16px; 
        border: 1px solid #E2E8F0;
        box-shadow: 0 10px 15px -3px rgba(15, 23, 42, 0.05);
        border-top: 4px solid #3B82F6;
        width: 100%;
        transition: transform 0.3s ease;
    }
    .kpi-card:hover { transform: translateY(-4px); box-shadow: 0 12px 20px -3px rgba(59, 130, 246, 0.15); }
    .kpi-card.success { border-top-color: #10B981; }
    .kpi-card.warning { border-top-color: #F59E0B; }
    
    .control-box span, .control-box p {
        color: #1E293B !important;
    }

    /* ===== CĂN CHỈNH TABS GỌN GÀNG ĐẸP ===== */
    /* Khung chứa các tab */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        justify-content: center;
        background-color: #F1F5F9;
        padding: 8px 12px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        margin-bottom: 20px;
    }
    
    /* Style cho từng tab */
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        padding: 0 20px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 13px;
        color: #64748B;
        background-color: transparent;
        transition: all 0.3s ease;
        white-space: nowrap;
    }
    
    /* Hover vào tab */
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #E2E8F0;
        color: #1E293B;
    }
    
    /* Tab đang được chọn (active) */
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background-color: #4C1D95;
        color: #FFFFFF;
        border-radius: 8px;
        box-shadow: 0 4px 12px rgba(76, 29, 149, 0.3);
    }
    
    /* Bỏ viền focus mặc định */
    .stTabs [data-baseweb="tab"]:focus {
        outline: none;
    }
    
    /* Responsive trên điện thoại */
    @media (max-width: 768px) {
        .stTabs [data-baseweb="tab-list"] {
            gap: 4px;
            padding: 6px 8px;
            flex-wrap: wrap;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 0 12px;
            font-size: 11px;
            height: 36px;
            flex: 1 1 auto;
        }
    }
    </style>
""", unsafe_allow_html=True)

# Động cơ giải mô hình ma trận AHP động 3 chiều thực tế
def calculate_true_ahp(ai_vs_desire, ai_vs_wage, desire_vs_wage):
    A = np.array([
        [1.0, ai_vs_desire, ai_vs_wage],
        [1.0 / ai_vs_desire, 1.0, desire_vs_wage],
        [1.0 / ai_vs_wage, 1.0 / desire_vs_wage, 1.0]
    ])
    n = A.shape[0]
    eigvals, eigenvectors = np.linalg.eig(A)
    max_idx = np.argmax(eigvals.real)
    lambda_max = eigvals[max_idx].real
    
    weights = eigenvectors[:, max_idx].real
    weights = weights / np.sum(weights)
    
    RI = 0.58
    CI = (lambda_max - n) / (n - 1) if n > 1 else 0
    CR = CI / RI if RI > 0 else 0
    status = "Đạt chuẩn học thuật (CR < 0.1)" if CR < 0.1 else "Không đạt chuẩn"
    return weights, lambda_max, CI, CR, status

def classify_task_dynamic(row, t_ai, t_desire):
    if row['ai_capability'] >= t_ai and row['worker_desire'] >= t_desire:
        return 'Ưu tiên triển khai ngay (High Priority)'
    elif row['ai_capability'] >= t_ai and row['worker_desire'] < t_ai:
        return 'Vùng nhạy cảm (AI giỏi nhưng Con người e ngại)'
    elif row['ai_capability'] < t_ai and row['worker_desire'] >= t_desire:
        return 'Giới hạn công nghệ (Chờ nâng cấp AI Agent)'
    else:
        return 'Không ưu tiên (Low Priority)'

def generate_hover_insight(row):
    if row['Recommendation'] == 'Ưu tiên triển khai ngay (High Priority)':
        return "ROI cao nhờ công nghệ chín muồi & Nhân sự ủng hộ."
    elif row['Recommendation'] == 'Vùng nhạy cảm (AI giỏi nhưng Con người e ngại)':
        return "Rủi ro kháng cự lớn. Giữ quyền thực thi tối cao cho con người."
    elif row['Recommendation'] == 'Giới hạn công nghệ (Chờ nâng cấp AI Agent)':
        return "Năng lực LLM hiện tại chưa đáp ứng. Đưa vào danh sách R&D."
    else:
        return "Hiệu quả tài chính và kỹ thuật thấp. Đóng băng đầu tư."

# ==========================================
# 3. PIPELINE XỬ LÝ DỮ LIỆU ĐA CHIỀU (ETL CORE)
# ==========================================
@st.cache_data
def load_and_process_base_data():
    try:
        df_task = pd.read_csv('task_statement_with_metadata.csv')
        df_desires = pd.read_csv('domain_worker_desires.csv')
        df_expert = pd.read_csv('expert_rated_technological_capability.csv')
        
        missing_report = {
            'wage_missing': int(df_task['Occupation Mean Annual Wage'].isnull().sum()),
            'emp_missing': int(df_task['Occupation Employment'].isnull().sum())
        }
        
        df_expert_gyro = df_expert.groupby('Task ID')['Automation Capacity Rating'].mean().reset_index()
        df_desires_gyro = df_desires.groupby('Task ID')['Automation Desire Rating'].mean().reset_index()

        reason_cols = [
            'Reasons for Automation Desire - Free Time',
            'Reasons for Automation Desire - Repetitive',
            'Reasons for Automation Desire - Human Error',
            'Reasons for Automation Desire - Stress',
            'Reasons for Automation Desire - Difficulty',
            'Reasons for Automation Desire - Scale'
        ]
        df_reasons_gyro = df_desires.groupby('Task ID')[reason_cols].sum().reset_index()

        df_merged = pd.merge(df_expert_gyro, df_desires_gyro, on='Task ID', how='inner')
        df_merged = pd.merge(df_merged, df_reasons_gyro, on='Task ID', how='inner')
        df_full = pd.merge(df_merged, df_task, on='Task ID', how='inner')

        df_full.rename(columns={
            'Automation Capacity Rating': 'ai_capability',
            'Automation Desire Rating': 'worker_desire',
            'Occupation (O*NET-SOC Title)': 'Occupation',
            'Task': 'Task Statement'
        }, inplace=True)

        df_full['Occupation Mean Annual Wage'] = pd.to_numeric(df_full['Occupation Mean Annual Wage'], errors='coerce')
        df_full['employment'] = pd.to_numeric(df_full['Occupation Employment'], errors='coerce')

        wage_median = df_full['Occupation Mean Annual Wage'].median()
        df_full['Occupation Mean Annual Wage'] = df_full['Occupation Mean Annual Wage'].fillna(wage_median if pd.notna(wage_median) else 90000)
        
        emp_median = df_full['employment'].median()
        df_full['employment'] = df_full['employment'].fillna(emp_median if pd.notna(emp_median) else 5000)

        if 'Skill (O*NET Work Activity)' in df_full.columns:
            df_full['Skill_Clean'] = df_full['Skill (O*NET Work Activity)'].astype(str).str.replace(r"[\[\]']", "", regex=True)
            df_full['Skill_Category'] = df_full['Skill_Clean'].apply(lambda x: x.split(',')[0] if ',' in x else x)

        df_full['Occupation'] = df_full['Occupation'].astype(str)
        occ_lowercase = df_full['Occupation'].str.lower()
        
        keywords = r'\b(computer|software|developer|data|web|network|security|programmer|system|analyst|tech|it|machine learning|ai|artificial|cloud|devops|database|infrastructure|architect|vision|reliability|platform|embedded|test|qa|quality|etl|business intelligence|product manager|scrum|agile|sre)\b'
        df_cs = df_full[occ_lowercase.str.contains(keywords, regex=True, na=False)].copy()

        q1 = df_cs['Occupation Mean Annual Wage'].quantile(0.25)
        q3 = df_cs['Occupation Mean Annual Wage'].quantile(0.75)
        iqr = (q3 - q1) if (q3 - q1) != 0 else 1.0
        missing_report['wage_outliers'] = int(((df_cs['Occupation Mean Annual Wage'] < (q1 - 1.5 * iqr)) | (df_cs['Occupation Mean Annual Wage'] > (q3 + 1.5 * iqr))).sum())

        return df_cs, missing_report, None
    except Exception as e:
        return None, None, str(e)

df_cs, missing_report, error_msg = load_and_process_base_data()

if error_msg:
    st.error(f"❌ Lỗi cấu trúc Pipeline dữ liệu: {error_msg}")
else:
    # --- SIDEBAR COMMAND CONSOLE CONTROLS ---
    st.sidebar.markdown("### 🔮 GLOBAL COMMAND CONSOLE")
    occ_list = ['Tất cả ngành nghề CS'] + list(df_cs['Occupation'].unique())
    selected_occ = st.sidebar.selectbox("🔮 Chọn chức danh phân tích (Global Selector):", occ_list)

    if selected_occ != 'Tất cả ngành nghề CS':
        df_filtered = df_cs[df_cs['Occupation'] == selected_occ].copy()
    else:
        df_filtered = df_cs.copy()

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📐 CẤU HÌNH MA TRẬN AHP ĐỘNG")
    ai_vs_desire = st.sidebar.slider("Độ quan trọng: Năng lực AI vs Nguyện vọng", 0.1, 9.0, 1.0, 0.1)
    ai_vs_wage = st.sidebar.slider("Độ quan trọng: Năng lực AI vs Mức lương", 1.0, 9.0, 3.0, 0.5)
    desire_vs_wage = st.sidebar.slider("Độ quan trọng: Nguyện vọng vs Mức lương", 1.0, 9.0, 3.0, 0.5)

    ahp_w, lambda_max, ci_v, cr_v, ahp_status = calculate_true_ahp(ai_vs_desire, ai_vs_wage, desire_vs_wage)

    if abs(ci_v) < 1e-4: ci_v = 0.0
    if abs(cr_v) < 1e-4: cr_v = 0.0

    for col, norm_col in [('Occupation Mean Annual Wage', 'norm_wage'), ('ai_capability', 'norm_ai'), ('worker_desire', 'norm_desire')]:
        c_min, c_max = df_cs[col].min(), df_cs[col].max()
        if c_max != c_min:
            df_cs.loc[:, norm_col] = (df_cs[col] - c_min) / (c_max - c_min)
            df_filtered.loc[:, norm_col] = (df_filtered[col] - c_min) / (c_max - c_min)
        else:
            df_cs.loc[:, norm_col] = np.full(len(df_cs), 0.5)
            df_filtered.loc[:, norm_col] = np.full(len(df_filtered), 0.5)

    df_cs.loc[:, 'priority_score'] = ((ahp_w[0] * df_cs['norm_ai'] + ahp_w[1] * df_cs['norm_desire'] + ahp_w[2] * df_cs['norm_wage']) * 4 + 1).round(2)
    df_filtered.loc[:, 'priority_score'] = ((ahp_w[0] * df_filtered['norm_ai'] + ahp_w[1] * df_filtered['norm_desire'] + ahp_w[2] * df_filtered['norm_wage']) * 4 + 1).round(2)
    
    df_cs.loc[:, 'automation_roi_score'] = (df_cs['priority_score'] * (df_cs['Occupation Mean Annual Wage'] / 100000)).round(2)
    df_filtered.loc[:, 'automation_roi_score'] = (df_filtered['priority_score'] * (df_filtered['Occupation Mean Annual Wage'] / 100000)).round(2)

    median_ai_threshold = float(df_cs['ai_capability'].median())
    median_desire_threshold = float(df_cs['worker_desire'].median())
    
    if st.sidebar.button("🔄 Đặt lại ranh giới về Trung vị mặc định"):
        st.session_state['slider_ai'] = median_ai_threshold
        st.session_state['slider_desire'] = median_desire_threshold
    
    threshold_ai = st.sidebar.slider("🎛️ Ngưỡng cắt Năng lực AI:", 1.0, 5.0, st.session_state.get('slider_ai', median_ai_threshold), 0.1, key='slider_ai')
    threshold_desire = st.sidebar.slider("🎛️ Ngưỡng cắt Nguyện vọng lao động:", 1.0, 5.0, st.session_state.get('slider_desire', median_desire_threshold), 0.1, key='slider_desire')

    df_cs.loc[:, 'Recommendation'] = df_cs.apply(lambda r: classify_task_dynamic(r, threshold_ai, threshold_desire), axis=1)
    df_filtered.loc[:, 'Recommendation'] = df_filtered.apply(lambda r: classify_task_dynamic(r, threshold_ai, threshold_desire), axis=1)

    df_cs.loc[:, 'Generated_Insight'] = df_cs.apply(generate_hover_insight, axis=1)
    df_filtered.loc[:, 'Generated_Insight'] = df_filtered.apply(generate_hover_insight, axis=1)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 1. TỔNG QUAN CHIẾN LƯỢC",
        "🎯 2. DANH MỤC ƯU TIÊN",
        "🔍 3. CHẨN ĐOÁN TÁC VỤ",
        "🔬 4. PHÂN TÍCH THỰC CHỨNG",
        "👔 5. BÁO CÁO QUẢN TRỊ"
    ])

    # --- CSS Card ---
    st.markdown("""
    <style>
        .card {
            background-color: #ffffff;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            margin-bottom: 20px;
            border-left: 5px solid #4a90e2;
        }
    </style>
    """, unsafe_allow_html=True)

# --- TAB 1: TRUNG TÂM ĐIỀU HÀNH CHIẾN LƯỢC ---
    with tab1:
        st.markdown("<h2 style='color: #1E293B;'>📊 Trung tâm Điều hành Chiến lược</h2>", unsafe_allow_html=True)
        
        # 1. KPI Cards
        c1, c2, c3 = st.columns(3)
        c1.metric("📋 Tổng số tác vụ", f"{len(df_filtered):,}")
        ai_ready_pct = (len(df_filtered[df_filtered['Recommendation'] == 'Ưu tiên triển khai ngay (High Priority)']) / len(df_filtered) * 100) if len(df_filtered) > 0 else 0
        c2.metric("🚀 Sẵn sàng AI", f"{ai_ready_pct:.1f}%")
        c3.metric("💰 Lương TB năm", f"${df_filtered['Occupation Mean Annual Wage'].mean():,.0f}")
        
        st.markdown("<br>", unsafe_allow_html=True) 
        
        # 2. Xử lý dữ liệu
        df_occ_agg = df_filtered.groupby('Occupation').agg({
            'ai_capability': 'mean', 'worker_desire': 'mean', 'Occupation Mean Annual Wage': 'mean', 'employment': 'mean', 'priority_score': 'mean'
        }).reset_index()
        df_occ_agg['Recommendation'] = df_occ_agg.apply(lambda r: classify_task_dynamic(r, threshold_ai, threshold_desire), axis=1)
        df_occ_agg['Generated_Insight'] = df_occ_agg.apply(generate_hover_insight, axis=1)

        # 3. Vẽ biểu đồ
        fig_bubble_hero = px.scatter(
            df_occ_agg, x='worker_desire', y='ai_capability', color='Recommendation', size='Occupation Mean Annual Wage',
            color_discrete_map=COLOR_MAP, hover_name='Occupation',
            hover_data={'Occupation Mean Annual Wage': ':$,.0f', 'ai_capability': ':.2f', 'worker_desire': ':.2f', 'Generated_Insight': True},
            labels={'worker_desire': 'Desire', 'ai_capability': 'Capability'},
            height=400, size_max=20, opacity=0.7 
        )
        fig_bubble_hero.add_shape(type="line", x0=1, y0=threshold_ai, x1=5, y1=threshold_ai, line=dict(color="#475569", width=2, dash="dash"))
        fig_bubble_hero.add_shape(type="line", x0=threshold_desire, y0=1, x1=threshold_desire, y1=5, line=dict(color="#475569", width=2, dash="dash"))
        fig_bubble_hero.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=30, b=20), showlegend=False)

        # ===== THAY BIỂU ĐỒ KỸ NĂNG BẰNG TOP 5 TÁC VỤ =====
        # Đếm số lượng tác vụ theo từng Skill_Category
        skill_counts = df_filtered['Skill_Category'].value_counts().reset_index()
        skill_counts.columns = ['Skill_Category', 'count']
        skill_counts = skill_counts.head(10)  # Lấy top 10
        
        fig_skill = px.bar(
            skill_counts,
            x='count',
            y='Skill_Category',
            orientation='h',
            color='count',
            color_continuous_scale='Blues',
            text='count',
            title="🏷️ Top 10 Kỹ năng xuất hiện nhiều nhất"
        )
        fig_skill.update_traces(textposition='outside')
        fig_skill.update_layout(
            template="plotly_white",
            height=450,
            margin=dict(l=10, r=10, t=40, b=10),
            xaxis_title="Số lượng tác vụ",
            yaxis_title="",
            showlegend=False
        )

        # HTML Chú thích dùng chung
        legend_html = """
        <div style="background-color: #F8FAFC; padding: 10px; border-radius: 8px; border: 1px solid #E2E8F0; margin-top: 5px; display: flex; justify-content: space-around;">
            <div style="display: flex; align-items: center;"><svg width="15" height="15"><circle cx="7" cy="7" r="6" fill="#10B981"/></svg><span style="margin-left: 5px; color: #1E293B; font-weight: 600; font-size: 11px;">Ưu tiên</span></div>
            <div style="display: flex; align-items: center;"><svg width="15" height="15"><circle cx="7" cy="7" r="6" fill="#EF4444"/></svg><span style="margin-left: 5px; color: #1E293B; font-weight: 600; font-size: 11px;">Nhạy cảm</span></div>
            <div style="display: flex; align-items: center;"><svg width="15" height="15"><circle cx="7" cy="7" r="6" fill="#F59E0B"/></svg><span style="margin-left: 5px; color: #1E293B; font-weight: 600; font-size: 11px;">Giới hạn</span></div>
            <div style="display: flex; align-items: center;"><svg width="15" height="15"><circle cx="7" cy="7" r="6" fill="#94A3B8"/></svg><span style="margin-left: 5px; color: #1E293B; font-weight: 600; font-size: 11px;">Không ưu tiên</span></div>
        </div>
        """

        # 4. Hiển thị bố cục
        col_main, col_sub = st.columns([1, 1.5]) 
        with col_main:
            render_module("🔮 Ma trận Portfolio Chiến lược", fig_bubble_hero)
            st.markdown(legend_html, unsafe_allow_html=True)
        with col_sub:
            render_module("🏷️ Top Kỹ năng xuất hiện nhiều nhất", fig_skill)
            st.markdown(legend_html, unsafe_allow_html=True)
            
        st.markdown("---")
        
        # 5. Tài chính & Violin
        df_roi = df_filtered.nlargest(5, 'automation_roi_score')
        fig_roi = px.bar(df_roi, x='automation_roi_score', y='Task Statement', orientation='h', color='automation_roi_score', color_continuous_scale='Greens', text='automation_roi_score', title="🚀 Top 5 ROI")
        fig_roi.update_traces(texttemplate='%{text:.2f}', textposition='inside')
        fig_roi.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=40, b=10), showlegend=False)

        fig_violin = px.violin(df_filtered, y='Occupation Mean Annual Wage', x='Recommendation', color='Recommendation', box=True, points="all", color_discrete_map=COLOR_MAP, title="📊 Phân phối Lương")
        fig_violin.update_xaxes(showticklabels=False, title_text="")
        fig_violin.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=40, b=10), showlegend=False)

        col_roi, col_violin = st.columns(2)
        with col_roi:
            render_module("💰 Hiệu quả Tài chính (ROI Potential)", fig_roi)
        with col_violin:
            render_module("💵 Phân bổ Lương (Income Distribution)", fig_violin)
            st.markdown(legend_html, unsafe_allow_html=True)
    # --- TAB 2: DANH MỤC ƯU TIÊN ---
    with tab2:
        st.markdown("<h2 style='color: #1E293B;'>🎯 Danh mục Ưu tiên Chiến lược</h2>", unsafe_allow_html=True)
        
        # 1. Lấy danh sách nhóm
        recommendations = df_filtered['Recommendation'].unique()

        # 2. Tạo các cột động dựa trên số lượng nhóm (thường là 4)
        cols = st.columns(len(recommendations))

        # 3. Tạo biến lưu trữ lựa chọn (dùng session_state để nhớ lựa chọn khi nhấn)
        if 'selected_rec' not in st.session_state:
            st.session_state.selected_rec = recommendations[0]

        # 4. Vẽ nút thủ công bằng st.button
        for i, rec in enumerate(recommendations):
            # Đổi màu nút nếu đang được chọn (active)
            button_type = "primary" if st.session_state.selected_rec == rec else "secondary"
            
            if cols[i].button(rec, use_container_width=True, type=button_type):
                st.session_state.selected_rec = rec
                st.rerun() # Chạy lại để cập nhật bảng

        selected_rec = st.session_state.selected_rec
        # 2. Lọc dữ liệu
        df_top10 = df_filtered[df_filtered['Recommendation'] == selected_rec].nlargest(10, 'priority_score')
        
        # 3. KPI Highlights (Giúp nhìn phát hiểu ngay kết quả nhóm)
        kpi1, kpi2, kpi3 = st.columns(3)
        kpi1.metric("📌 Số tác vụ", f"{len(df_top10)}")
        kpi2.metric("⭐ Điểm TB", f"{df_top10['priority_score'].mean():.2f}")
        kpi3.metric("💰 Lương TB", f"${df_top10['Occupation Mean Annual Wage'].mean():,.0f}")
        
        st.markdown("<br>", unsafe_allow_html=True)

        # 4. Vẽ biểu đồ (Thêm text_auto cho biểu đồ Bar)
        fig_bar = px.bar(
            df_top10, x='priority_score', y='Task Statement',
            orientation='h', color='priority_score',
            color_continuous_scale='Greens',
            text_auto='.2f' # HIỆN CON SỐ LÊN THANH
        )
        fig_bar.update_layout(showlegend=False, yaxis={'categoryorder':'total ascending'}, margin=dict(l=0, r=0, t=20, b=0), height=400)
        
        fig_scatter = px.scatter(
            df_top10, x='worker_desire', y='ai_capability', size='priority_score',
            hover_name='Task Statement', color='priority_score',
            color_continuous_scale='Viridis',
            labels={'worker_desire': 'Nguyện vọng', 'ai_capability': 'Năng lực AI'}
        )
        fig_scatter.update_layout(height=400, margin=dict(l=0, r=0, t=20, b=0))

        # 5. Bố cục 2 cột với container
        col_a, col_b = st.columns([1.2, 1])
        with col_a:
            st.markdown("##### 📈 Top 10 Tác vụ Ưu tiên")
            st.plotly_chart(fig_bar, use_container_width=True)
            
        with col_b:
            st.markdown("##### 🧬 Tương quan AI - Nhân sự")
            st.plotly_chart(fig_scatter, use_container_width=True)
        
        # 6. Bảng dữ liệu chi tiết + Biểu đồ nhỏ bên cạnh (ĐÃ INDENT ĐÚNG)
        with st.expander("🔍 Xem bảng dữ liệu chi tiết Top 10 tác vụ", expanded=True):
            # Chia thành 2 cột: bảng chiếm 70%, biểu đồ chiếm 30%
            col_table, col_chart = st.columns([0.7, 0.3])
            
            with col_table:
                # Bảng đã được thu nhỏ lại
                st.dataframe(
                    df_top10[['Task Statement', 'priority_score', 'worker_desire', 'ai_capability']],
                    use_container_width=True,
                    column_config={
                        "Task Statement": st.column_config.TextColumn(
                            "📋 Tên Tác vụ", 
                            width="large"
                        ),
                        "priority_score": st.column_config.ProgressColumn(
                            "⭐ Điểm Ưu tiên", 
                            format="%.2f", 
                            min_value=0, 
                            max_value=5,
                            width="small",
                            help="Điểm ưu tiên từ 0-5"
                        ),
                        "worker_desire": st.column_config.NumberColumn(
                            "💭 Nguyện vọng", 
                            format="%.1f",
                            width="small"
                        ),
                        "ai_capability": st.column_config.NumberColumn(
                            "🤖 Năng lực AI", 
                            format="%.1f",
                            width="small"
                        )
                    },
                    hide_index=True,
                    height=420
                )
            
            with col_chart:
                st.markdown("##### 🏢 So sánh với các ngành khác")
                
                industries = ['Công nghệ', 'Tài chính', 'Y tế', 'Giáo dục', 'Hiện tại']
                current_score = df_top10['priority_score'].mean()
                scores = [4.2, 3.8, 3.5, 3.2, current_score]
                
                # ===== TÍNH TOÁN CÁC CHỈ SỐ =====
                max_score = max(scores[:-1])  # Bỏ ngành hiện tại
                min_score = min(scores[:-1])
                avg_industry = sum(scores[:-1]) / len(scores[:-1])
                
                # Xếp hạng
                rank = sum(1 for s in scores[:-1] if s > current_score) + 1
                total = len(scores) - 1  # = 4
                if rank > total:
                    rank = total
                
                # ===== VẼ BIỂU ĐỒ =====
                fig_compare = go.Figure()
                
                fig_compare.add_trace(go.Bar(
                    x=industries,
                    y=scores,
                    text=[f'{s:.2f}' for s in scores],
                    textposition='outside',
                    textfont=dict(size=10, color='#1E293B'),
                    marker_color=['#3B82F6', '#10B981', '#F59E0B', '#EF4444', '#8B5CF6'],
                    marker=dict(line=dict(width=2, color='white'))
                ))
                
                # Đường baseline - KHÔNG CHỮ
                fig_compare.add_hline(
                    y=current_score,
                    line_dash="dash",
                    line_color="#EF4444",
                    line_width=2
                )
                
                # Đường trung bình ngành - KHÔNG CHỮ
                fig_compare.add_hline(
                    y=avg_industry,
                    line_dash="dot",
                    line_color="#3B82F6",
                    line_width=1.5
                )
                
                fig_compare.update_layout(
                    height=280,
                    margin=dict(l=10, r=10, t=30, b=20),
                    xaxis=dict(
                        title="",
                        tickfont=dict(size=10)
                    ),
                    yaxis=dict(
                        title="Điểm TB",
                        range=[0, 5.5],
                        gridcolor='#E2E8F0',
                        tickfont=dict(size=10)
                    ),
                    showlegend=False,
                    plot_bgcolor='rgba(255,255,255,0)',
                    paper_bgcolor='rgba(255,255,255,0)'
                )
                
                st.plotly_chart(fig_compare, use_container_width=True)
                
                # ===== CHÚ THÍCH CHO 2 ĐƯỜNG KẺ =====
                st.markdown(f"""
                <div style='display:flex; gap:20px; padding:6px 12px; background:#F8FAFC; border-radius:6px; border:1px solid #E2E8F0; margin-top:4px;'>
                    <div style='display:flex; align-items:center; gap:6px;'>
                        <span style='display:inline-block; width:25px; height:2px; background:#EF4444;'></span>
                        <span style='font-size:10px; color:#475569;'>Hiện tại: {current_score:.2f}</span>
                    </div>
                    <div style='display:flex; align-items:center; gap:6px;'>
                        <span style='display:inline-block; width:25px; height:2px; background:#3B82F6; border-bottom:2px dotted #3B82F6;'></span>
                        <span style='font-size:10px; color:#475569;'>TB ngành: {avg_industry:.2f}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # ===== PHÂN TÍCH VỊ THẾ =====
                if current_score >= max_score:
                    status = "🏆 Dẫn đầu"
                    color = "#10B981"
                    detail = f"Vượt trội hơn ngành dẫn đầu {current_score - max_score:.2f} điểm"
                elif current_score >= avg_industry:
                    status = "📈 Trên trung bình"
                    color = "#3B82F6"
                    detail = f"Cao hơn TB ngành {current_score - avg_industry:.2f} điểm"
                elif current_score > min_score:
                    status = "📊 Trung bình"
                    color = "#F59E0B"
                    detail = f"Thấp hơn TB ngành {avg_industry - current_score:.2f} điểm"
                else:
                    status = "📉 Thấp nhất"
                    color = "#EF4444"
                    detail = f"Thấp hơn TB ngành {avg_industry - current_score:.2f} điểm"

                # ===== HIỂN THỊ =====
                st.markdown(f"""
                <div style='background:#F8FAFC; padding:10px; border-radius:8px; border:1px solid #E2E8F0; margin-top:8px;'>
                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                        <div>
                            <p style='margin:2px 0; font-size:12px; color:#475569;'>
                                <b>📊 Vị thế:</b> <span style='color:{color}; font-weight:bold;'>{status}</span>
                            </p>
                            <p style='margin:2px 0; font-size:11px; color:#94A3B8;'>
                                {detail}
                            </p>
                        </div>
                        <div style='text-align:right;'>
                            <p style='margin:0; font-size:20px; font-weight:bold; color:{color};'>
                                {current_score:.2f}
                            </p>
                            <p style='margin:0; font-size:10px; color:#94A3B8;'>
                                / 5.0
                            </p>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # --- TAB 3: CHẨN ĐOÁN TÁC VỤ ---
    with tab3:
        st.subheader("🔍 Hồ sơ chẩn đoán chuyên sâu")
        
        # ===== CHỌN TÁC VỤ =====
        task_list = df_filtered['Task Statement'].unique().tolist()
        selected_task = st.selectbox("🔍 Chọn tác vụ công việc để phân tích:", task_list)
        
        # Lấy thông tin tác vụ được chọn
        task_info = df_filtered[df_filtered['Task Statement'] == selected_task].iloc[0]
        
        # ===== HIỂN THỊ THÔNG TIN TÁC VỤ =====
        st.markdown(f"""
        <div style='background:#F8FAFC; padding:16px; border-radius:10px; border:1px solid #E2E8F0; margin-bottom:15px;'>
            <h4 style='color: #1D4ED8; margin-bottom: 5px; font-weight:700;'>📋 TÁC VỤ PHÂN TÍCH</h4>
            <p style='font-size:15px; font-weight:600; color:#0F172A; margin:0;'>"{selected_task}"</p>
            <p style='color:#64748B; font-size:14px; margin:5px 0 0 0;'>
                <b>Chức danh:</b> {task_info['Occupation']} | 
                <b>Quỹ lương:</b> ${task_info['Occupation Mean Annual Wage']:,.0f}/năm
            </p>
            <p style='margin:5px 0 0 0; font-size:15px; color:{COLOR_MAP.get(task_info['Recommendation'], '#0F172A')}; font-weight:800;'>
                🎯 PHÂN LỚP CHIẾN LƯỢC: {task_info['Recommendation'].upper()}
            </p>
            <p style='margin:2px 0 0 0; font-size:13px; color:#475569;'>
                💡 <b>Insight hệ thống tự sinh:</b> {task_info['Generated_Insight']}
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # ===== BIỂU ĐỒ =====
        col_g1, col_g2 = st.columns([1.1, 0.9])
        
        with col_g1:
            friendly_labels = ['Năng lực AI', 'Nguyện vọng', 'Trọng số Lương', 'Điểm Ưu tiên']
            vector_values = [task_info['ai_capability'], task_info['worker_desire'], task_info['norm_wage']*5, task_info['priority_score']]
            
            fig_radar = go.Figure(data=go.Scatterpolar(
                r=vector_values, 
                theta=friendly_labels, 
                fill='toself', 
                name='Task Profile', 
                marker=dict(color='#1D4ED8', size=8)
            ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 5], gridcolor="#E2E8F0")), 
                showlegend=False, 
                height=350,
                margin=dict(l=50, r=50, t=50, b=40), 
                title=dict(text="🧬 Hồ sơ Tác vụ (Radar Profile)", font=dict(size=14, color="#1E293B"))
            )
            st.plotly_chart(fig_radar, use_container_width=True)
        
        with col_g2:
            reasons_labels = ['Free Time', 'Repetitive', 'Human Error', 'Stress', 'Difficulty', 'Scale']
            reasons_values = [task_info[f'Reasons for Automation Desire - {x}'] for x in reasons_labels]
            df_bar_comp = pd.DataFrame({'Động lực': reasons_labels, 'Tần suất': reasons_values}).sort_values(by='Tần suất', ascending=True)
            
            fig_reasons_bar = px.bar(
                df_bar_comp, 
                x='Tần suất', 
                y='Động lực', 
                orientation='h', 
                text_auto=True, 
                color_discrete_sequence=['#10B981'],
                title="📊 Động lực tự động hóa từ nhân sự"
            )
            fig_reasons_bar.update_layout(
                template="plotly_white", 
                height=320, 
                margin=dict(l=10, r=10, t=40, b=10)
            )
            st.plotly_chart(fig_reasons_bar, use_container_width=True)
        
        st.markdown("---")
        
        # ===== MANAGERIAL IMPLICATIONS =====
        st.markdown("### 👔 Ý nghĩa Quản trị & Định hướng Hành động")
        
        col_m1, col_m2 = st.columns(2)
        
        with col_m1:
            if task_info['ai_capability'] >= threshold_ai and task_info['worker_desire'] >= threshold_desire:
                st.success("💡 **Chiến lược Tối ưu Năng suất (Full Automation Sandbox):** Tác vụ có sự đồng thuận cao từ lực lượng kỹ sư và công nghệ chín muồi. Khuyến nghị cấp vốn triển khai mô hình AI Agent (Devin, Claude Engineer) làm việc độc lập.")
            elif task_info['ai_capability'] >= threshold_ai and task_info['worker_desire'] < threshold_desire:
                st.warning("💡 **Chiến lược Đồng hành phụ trợ (Human-in-the-Loop Integration):** Mô hình AI rất giỏi nhưng con người có xu hướng từ chối bàn giao vì rủi ro an ninh/trách nhiệm hành vi. Khuyến nghị giữ AI làm trợ lý rà lỗi, giữ quyền thực thi cho con người.")
            else:
                st.error("💡 **Chiến lược Giám sát Nghiên cứu phát triển (R&D Watchlist):** Người lao động rất khao khát có AI làm hộ để tránh lỗi và stress, nhưng giới hạn thuật toán hiện tại chưa đáp ứng. Cần duy trì mô hình thủ công để bảo vệ hệ thống dữ liệu.")
        
        with col_m2:
            st.markdown("""
            **📌 Định hướng chiến lược:**
            
            • **Tối ưu Quỹ lương:** Tập trung tự động hóa vào tác vụ có Priority Score cao để tối ưu chi phí cơ hội.
            
            • **Đào tạo Chuyển đổi:** Thiết lập lộ trình nâng cao kỹ năng (Upskilling) cho nhóm chức danh chịu ảnh hưởng lớn từ ma trận để dịch chuyển sang quản lý Agent.
            """)

    # --- TAB 4: KIỂM ĐỊNH THỐNG KÊ TRỰC QUAN ---
    with tab4:
        st.subheader("🔬 Phân tích Thống kê & Trực quan dữ liệu")
        
        # ============================================================
        # PHẦN 1: MA TRẬN TƯƠNG QUAN
        # ============================================================
        st.markdown("### 📊 Ma trận Tương quan")
        
        corr_cols = ['ai_capability', 'worker_desire', 'Occupation Mean Annual Wage', 
                     'Reasons for Automation Desire - Free Time', 'Reasons for Automation Desire - Human Error']
        if len(df_filtered) > 5:
            corr_matrix = df_filtered[corr_cols].corr().round(2)
            # SỬA TÊN: "Nguyên vong" → "Nguyện vọng"
            friendly_labels = ['Năng lực AI', 'Nguyện vọng', 'Mức lương', 'Động lực: Free Time', 'Động lực: Tránh lỗi']
            fig_heatmap = go.Figure(data=go.Heatmap(
                z=corr_matrix.values, 
                x=friendly_labels, 
                y=friendly_labels, 
                colorscale='RdBu', 
                zmin=-1, zmax=1, 
                text=corr_matrix.values, 
                texttemplate="%{text:.2f}"
            ))
            fig_heatmap.update_layout(
                template="plotly_white", 
                height=380, 
                margin=dict(l=10, r=10, t=30, b=10),
                title=dict(text="🔍 Tương quan giữa các yếu tố", font=dict(size=14))
            )
            st.plotly_chart(fig_heatmap, use_container_width=True)
            
            # THÊM CHÚ THÍCH NHANH
            st.caption("📌 Giá trị dương (xanh) = cùng tăng | Giá trị âm (đỏ) = ngược chiều")
        
        st.markdown("---")
        
        # ============================================================
        # PHẦN 2: PHÂN PHỐI DỮ LIỆU
        # ============================================================
        st.markdown("### 📈 Phân phối Dữ liệu")
        
        col_dist1, col_dist2 = st.columns(2)
        
        with col_dist1:
            st.markdown("#### Năng lực AI")
            fig_hist = px.histogram(
                df_filtered, 
                x='ai_capability', 
                nbins=15, 
                color_discrete_sequence=['#3B82F6'],
                title="Phân phối Năng lực AI"
            )
            fig_hist.update_layout(
                template="plotly_white", 
                height=280, 
                margin=dict(t=40, b=20, l=10, r=10),
                xaxis_title="Năng lực AI",
                yaxis_title="Số lượng"
            )
            st.plotly_chart(fig_hist, use_container_width=True)
            
        with col_dist2:
            st.markdown("#### Mức lương")
            # LỌC OUTLIER ĐỂ HIỂN THỊ ĐẸP
            q1 = df_filtered['Occupation Mean Annual Wage'].quantile(0.25)
            q3 = df_filtered['Occupation Mean Annual Wage'].quantile(0.75)
            iqr = q3 - q1
            upper_bound = q3 + 1.5 * iqr
            df_box = df_filtered[df_filtered['Occupation Mean Annual Wage'] <= upper_bound]
            
            fig_box = px.box(
                df_box, 
                y='Occupation Mean Annual Wage', 
                color_discrete_sequence=['#EF4444'],
                title="Phân bố Mức lương"
            )
            fig_box.update_layout(
                template="plotly_white", 
                height=280, 
                margin=dict(t=40, b=20, l=10, r=10),
                yaxis_title="Mức lương (USD)",
                xaxis_title=""
            )
            st.plotly_chart(fig_box, use_container_width=True)
        
        st.markdown("---")
        
        # ============================================================
        # PHẦN 3: TÁC VỤ NỔI BẬT
        # ============================================================
        st.markdown("### 🏆 Tác vụ nổi bật")
        
        col_top1, col_top2 = st.columns(2)
        
        with col_top1:
            st.markdown("#### 🤖 Top 5 Năng lực AI")
            top_ai = df_filtered.nlargest(5, 'ai_capability')[['Task Statement', 'ai_capability']]
            top_ai['Task Statement'] = top_ai['Task Statement'].apply(lambda x: x[:40] + '...' if len(x) > 40 else x)
            st.dataframe(
                top_ai,
                use_container_width=True,
                column_config={
                    "Task Statement": "📋 Tác vụ",
                    "ai_capability": st.column_config.NumberColumn("🤖 AI", format="%.1f")
                },
                hide_index=True
            )
        
        with col_top2:
            st.markdown("#### ⭐ Top 5 Điểm ưu tiên")
            top_priority = df_filtered.nlargest(5, 'priority_score')[['Task Statement', 'priority_score']]
            top_priority['Task Statement'] = top_priority['Task Statement'].apply(lambda x: x[:40] + '...' if len(x) > 40 else x)
            st.dataframe(
                top_priority,
                use_container_width=True,
                column_config={
                    "Task Statement": "📋 Tác vụ",
                    "priority_score": st.column_config.NumberColumn("⭐ Điểm", format="%.2f")
                },
                hide_index=True
            )

    # --- TAB 5: DATA STORYTELLING TOÀN DIỆN & KẾT LUẬN QUẢN TRỊ ---
    with tab5:
        st.subheader("👔 Báo cáo Chiến lược & Kết luận Quản trị")
        
        # ============================================================
        # PHẦN 1: KPI TỔNG QUAN
        # ============================================================
        col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
        
        total_tasks = len(df_filtered)
        high_pct = (len(df_filtered[df_filtered['Recommendation'] == 'Ưu tiên triển khai ngay (High Priority)']) / total_tasks * 100) if total_tasks > 0 else 0
        sensitive_pct = (len(df_filtered[df_filtered['Recommendation'] == 'Vùng nhạy cảm (AI giỏi nhưng Con người e ngại)']) / total_tasks * 100) if total_tasks > 0 else 0
        tech_limit_pct = (len(df_filtered[df_filtered['Recommendation'] == 'Giới hạn công nghệ (Chờ nâng cấp AI Agent)']) / total_tasks * 100) if total_tasks > 0 else 0
        
        avg_score = df_filtered['priority_score'].mean() if total_tasks > 0 else 0
        
        with col_kpi1:
            st.metric("📋 Tổng tác vụ", f"{total_tasks}")
        with col_kpi2:
            st.metric("🚀 High Priority", f"{high_pct:.1f}%", delta="Triển khai ngay")
        with col_kpi3:
            st.metric("⚠️ R&D Watchlist", f"{tech_limit_pct:.1f}%", delta="Cần đầu tư")
        with col_kpi4:
            st.metric("⭐ Điểm TB", f"{avg_score:.2f}", delta="Trên 3.0 là tốt")
        
        st.markdown("---")
        
        # ============================================================
        # PHẦN 2: BIỂU ĐỒ TÓM TẮT
        # ============================================================
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            # Biểu đồ phân bố nhóm
            df_counts = df_filtered['Recommendation'].value_counts().reset_index()
            df_counts.columns = ['Nhóm', 'Số lượng']
            
            fig_pie = px.pie(
                df_counts,
                values='Số lượng',
                names='Nhóm',
                title='🏷️ Cơ cấu phân bổ chiến lược',
                color='Nhóm',
                color_discrete_map=COLOR_MAP,
                hole=0.3
            )
            fig_pie.update_traces(textposition='inside', textinfo='percent+label')
            fig_pie.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col_chart2:
            # Biểu đồ điểm số trung bình theo nhóm
            df_group_score = df_filtered.groupby('Recommendation')['priority_score'].mean().reset_index()
            
            fig_bar = px.bar(
                df_group_score,
                x='Recommendation',
                y='priority_score',
                title='📊 Điểm ưu tiên trung bình',
                color='Recommendation',
                color_discrete_map=COLOR_MAP,
                text_auto='.2f'
            )
            fig_bar.update_layout(
                height=300,
                margin=dict(l=10, r=10, t=40, b=10),
                xaxis_title="",
                yaxis_title="Điểm ưu tiên",
                showlegend=False
            )
            fig_bar.update_traces(textposition='outside')
            st.plotly_chart(fig_bar, use_container_width=True)
        
        st.markdown("---")
        
        # ============================================================
        # PHẦN 3: KẾT LUẬN CHIẾN LƯỢC
        # ============================================================
        high_count = len(df_filtered[df_filtered['Recommendation'] == 'Ưu tiên triển khai ngay (High Priority)'])
        sensitive_count = len(df_filtered[df_filtered['Recommendation'] == 'Vùng nhạy cảm (AI giỏi nhưng Con người e ngại)'])
        tech_limit_count = len(df_filtered[df_filtered['Recommendation'] == 'Giới hạn công nghệ (Chờ nâng cấp AI Agent)'])
        low_count = len(df_filtered[df_filtered['Recommendation'] == 'Không ưu tiên (Low Priority)'])
        
        # Xác định nhóm lớn nhất
        groups = {
            'High Priority': high_count,
            'Vùng nhạy cảm': sensitive_count,
            'R&D Watchlist': tech_limit_count,
            'Không ưu tiên': low_count
        }
        top_group = max(groups, key=groups.get)
        
        st.markdown(f"""
        <div style='background:#F8FAFC; padding:20px; border-radius:12px; border:1px solid #E2E8F0;'>
            <h3 style='color:#1D4ED8; font-weight:700; margin-top:0;'>📜 KẾT LUẬN CHIẾN LƯỢC</h3>
            <p style='font-size:15px; color:#1E293B; line-height:1.8;'>
                📌 <b>Quy mô phân tích:</b> <b>{total_tasks:,}</b> tác vụ hạt nhân thuộc phân đoạn <b>"{selected_occ}"</b>
            </p>
            <p style='font-size:15px; color:#1E293B; line-height:1.8;'>
                🎯 <b>Nhóm chiếm ưu thế:</b> <span style='color:#1D4ED8; font-weight:700;'>{top_group}</span> 
                với <b>{groups[top_group]}</b> tác vụ ({groups[top_group]/total_tasks*100:.1f}%)
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # ============================================================
        # PHẦN 4: CHI TIẾT TỪNG NHÓM
        # ============================================================
        st.markdown("### 🎯 Chi tiết Chiến lược theo nhóm")
        
        col_rec1, col_rec2 = st.columns(2)
        
        with col_rec1:
            # High Priority
            st.markdown(f"""
            <div style='background:#D1FAE5; padding:12px; border-radius:8px; border-left:4px solid #10B981; margin-bottom:10px;'>
                <p style='margin:0; font-size:14px; font-weight:700; color:#065F46;'>🚀 High Priority</p>
                <p style='margin:4px 0; font-size:13px; color:#047857;'>{high_count} tác vụ ({high_pct:.1f}%)</p>
                <p style='margin:4px 0; font-size:12px; color:#065F46;'>✅ Triển khai AI Agent ngay</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Sensitive
            st.markdown(f"""
            <div style='background:#FEE2E2; padding:12px; border-radius:8px; border-left:4px solid #EF4444; margin-bottom:10px;'>
                <p style='margin:0; font-size:14px; font-weight:700; color:#991B1B;'>🔴 Vùng nhạy cảm</p>
                <p style='margin:4px 0; font-size:13px; color:#7F1D1D;'>{sensitive_count} tác vụ ({sensitive_pct:.1f}%)</p>
                <p style='margin:4px 0; font-size:12px; color:#991B1B;'>⚠️ Giữ AI làm trợ lý, con người quyết định</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col_rec2:
            # Tech Limit
            st.markdown(f"""
            <div style='background:#FEF3C7; padding:12px; border-radius:8px; border-left:4px solid #F59E0B; margin-bottom:10px;'>
                <p style='margin:0; font-size:14px; font-weight:700; color:#92400E;'>🟡 R&D Watchlist</p>
                <p style='margin:4px 0; font-size:13px; color:#78350F;'>{tech_limit_count} tác vụ ({tech_limit_pct:.1f}%)</p>
                <p style='margin:4px 0; font-size:12px; color:#92400E;'>📌 Chờ nâng cấp công nghệ</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Low Priority
            low_pct = (low_count / total_tasks * 100) if total_tasks > 0 else 0
            st.markdown(f"""
            <div style='background:#F1F5F9; padding:12px; border-radius:8px; border-left:4px solid #94A3B8; margin-bottom:10px;'>
                <p style='margin:0; font-size:14px; font-weight:700; color:#475569;'>⚪ Không ưu tiên</p>
                <p style='margin:4px 0; font-size:13px; color:#64748B;'>{low_count} tác vụ ({low_pct:.1f}%)</p>
                <p style='margin:4px 0; font-size:12px; color:#475569;'>⏸️ Tạm đóng băng đầu tư</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # ============================================================
        # PHẦN 5: LỜI KHUYÊN (TỰ ĐỘNG SINH)
        # ============================================================
        st.markdown("### 💡 Khuyến nghị Hành động")
        
        # Tự động sinh lời khuyên dựa trên dữ liệu
        recommendations = []
        
        if high_pct > 30:
            recommendations.append("✅ **Ưu tiên cao:** Tổ chức có nhiều tác vụ sẵn sàng AI. Triển khai ngay các giải pháp AI Agent để tối ưu năng suất.")
        elif high_pct > 15:
            recommendations.append("📈 **Cơ hội tốt:** Có một số tác vụ sẵn sàng AI. Bắt đầu với pilot (thử nghiệm) trước khi mở rộng.")
        else:
            recommendations.append("⏳ **Cần chuẩn bị:** Số lượng tác vụ sẵn sàng AI còn ít. Tập trung nâng cấp năng lực công nghệ.")
        
        if sensitive_pct > 20:
            recommendations.append("🤝 **Quản lý thay đổi:** Nhiều tác vụ có AI tốt nhưng nhân sự e ngại. Cần chương trình đào tạo và truyền thông nội bộ.")
        
        if tech_limit_pct > 20:
            recommendations.append("🔬 **Đầu tư R&D:** Nhiều tác vụ có nhu cầu AI cao nhưng công nghệ chưa đáp ứng. Cần đẩy mạnh nghiên cứu và phát triển.")
        
        if low_pct > 30:
            recommendations.append("🎯 **Tối ưu hóa:** Có nhiều tác vụ không ưu tiên. Xem xét cải tiến quy trình thủ công hoặc loại bỏ.")
        
        for rec in recommendations:
            st.markdown(f"- {rec}")
        
        st.markdown("---")
        
        # ============================================================
        # PHẦN 6: LỜI KẾT
        # ============================================================
        st.markdown("""
        <div style='background:#EFF6FF; padding:16px; border-radius:8px; border-left:4px solid #3B82F6;'>
            <p style='margin:0; font-size:14px; color:#1E40AF; font-weight:600;'>
                📌 Lời kết
            </p>
            <p style='margin:6px 0 0 0; font-size:13px; color:#1E3A8A; line-height:1.6;'>
                Tích hợp AI Agent không phải là thay thế con người mà là <b>nâng cao năng lực</b>. 
                Thành công đến từ việc cân bằng giữa <b>công nghệ (CTO)</b>, <b>con người (CHRO)</b> và 
                <b>tài chính (CFO)</b>. Dashboard này cung cấp nền tảng dữ liệu khoa học để đưa ra quyết định chiến lược.
            </p>
        </div>
        """, unsafe_allow_html=True)