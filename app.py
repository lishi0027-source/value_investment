import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import akshare as ak
from datetime import datetime, timedelta
import io
import warnings
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.units import inch
import os

warnings.filterwarnings('ignore')

# 页面设置
st.set_page_config(
    page_title="价值投资量化分析平台",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
    }
    .stock-card {
        background-color: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# 您的打分函数保持不变
import pandas as pd
import numpy as np

def buffett_score(row):
    """
    巴菲特质量评分函数 - 向量化版本
    使用NumPy向量化运算替代逐行判断
    """
    try:
        # 提取指标并处理缺失值
        data = {
            'net_margin': row.get('销售净利率', 0),
            'asset_turnover': row.get('总资产周转率', 0) / 3 * 4,
            'gross_margin': row.get('销售毛利率', 0),
            'fcf': row.get('历史自由现金流', 0) / 3 * 4,
            'pe_ttm': row.get('PE(TTM)', 0),
            'roe': row.get('加权平均净资产收益率', 0) / 3 * 4,
            'equity_multiplier': row.get('权益乘数', 0)
        }
        
        # 处理净现比计算（避免除零）
        eps = row.get('基本每股收益', 1)
        cash_flow = row.get('每股经营活动现金流量净额', 0)
        data['net_cash_ratio'] = cash_flow / eps if eps != 0 else 0
        
        # 转换为numpy数组以便向量化操作
        net_margin = np.array(data['net_margin'])
        asset_turnover = np.array(data['asset_turnover'])
        gross_margin = np.array(data['gross_margin'])
        fcf = np.array(data['fcf'])
        net_cash_ratio = np.array(data['net_cash_ratio'])
        pe_ttm = np.array(data['pe_ttm'])
        roe = np.array(data['roe'])
        equity_multiplier = np.array(data['equity_multiplier'])
        
        # 1. 杜邦分解评分 - 使用np.select进行向量化条件判断
        # 1.1 销售净利率评分
        margin_conditions = [
            net_margin >= 20,
            net_margin >= 15,
            net_margin >= 10,
            net_margin >= 5,
            net_margin < 5
        ]
        margin_choices = [100, 90, 70, 40, 0]
        margin_score = np.select(margin_conditions, margin_choices, default=0)
        
        # 1.2 总资产周转率评分
        turnover_conditions = [
            asset_turnover >= 1.5,
            asset_turnover >= 1.0,
            asset_turnover >= 0.5,
            asset_turnover < 0.5
        ]
        turnover_choices = [100, 80, 60, 0]
        turnover_score = np.select(turnover_conditions, turnover_choices, default=0)
        
        # 1.3 权益乘数评分
        multiplier_conditions = [
            equity_multiplier < 1.5,
            equity_multiplier < 2.0,
            equity_multiplier < 3.0,
            equity_multiplier < 4.0,
            equity_multiplier >= 4.0
        ]
        multiplier_choices = [100, 90, 60, 30, 0]
        multiplier_score = np.select(multiplier_conditions, multiplier_choices, default=0)
        
        dupont_score = (margin_score * 0.2) + (turnover_score * 0.2) + (multiplier_score * 0.10)
        
        # 2. 毛利率评分
        gross_conditions = [
            gross_margin >= 50,
            gross_margin >= 40,
            gross_margin >= 30,
            gross_margin >= 20,
            gross_margin < 20
        ]
        gross_choices = [100, 90, 70, 40, 0]
        gross_score = np.select(gross_conditions, gross_choices, default=0) * 0.15
        
        # 3. 现金流验证评分
        # 3.1 净现比评分
        cash_ratio_conditions = [
            net_cash_ratio >= 1.2,
            net_cash_ratio >= 1.0,
            net_cash_ratio >= 0.8,
            net_cash_ratio < 0.8
        ]
        cash_ratio_choices = [100, 80, 40, 0]
        cash_ratio_score = np.select(cash_ratio_conditions, cash_ratio_choices, default=0)
        
        # 3.2 自由现金流评分
        fcf_conditions = [
            (fcf > 0) & (net_cash_ratio >= 1.0),
            (fcf > 0) & (net_cash_ratio < 1.0),
            fcf <= 0
        ]
        fcf_choices = [100, 60, 0]
        fcf_score = np.select(fcf_conditions, fcf_choices, default=0)
        
        cash_score = (fcf_score * 0.10) + (cash_ratio_score * 0.10)
        
        # 4. PE(TTM)评分（与ROE联动）
        pe_conditions = [
            (pe_ttm > 0) & (pe_ttm < 10) & (roe > 15),
            (pe_ttm >= 10) & (pe_ttm < 15) & (roe > 15),
            (pe_ttm >= 15) & (pe_ttm < 20) & (roe > 20),
            (pe_ttm >= 20) & (pe_ttm < 25) & (roe > 25),
            (pe_ttm <= 0) | ((pe_ttm >= 25) & (roe <= 25))
        ]
        pe_choices = [100, 90, 60, 30, 0]
        pe_score = np.select(pe_conditions, pe_choices, default=0) * 0.15
        
        # 综合得分（若任何核心指标为0，总分直接为0）
        core_indicators = np.column_stack([margin_score, gross_score/0.15, cash_ratio_score, pe_score/0.15, multiplier_score])
        invalid_mask = np.any(core_indicators == 0, axis=1)
        
        total_score = dupont_score + gross_score + cash_score + pe_score
        total_score = np.where(invalid_mask, 0, total_score)
        
        return round(float(total_score), 1) if total_score.size == 1 else np.round(total_score, 1)
    
    except Exception as e:
        return 0

def lynch_score(row):
    """
    林奇成长评分函数 - 向量化版本
    """
    try:
        # 提取指标
        peg = np.array(row.get('PEG值', float('inf')))
        growth = np.array(row.get('净利润同比增长率', 0))
        debt_ratio = np.array(row.get('资产负债率', 100))
        market_cap = np.array(row.get('总市值', 0))
        
        # 初始化得分
        score = np.zeros_like(peg, dtype=float)
        
        # 1. PEG价值核心（50分）
        peg_conditions = [
            peg <= 0,
            (peg > 0) & (peg < 0.5),
            (peg >= 0.5) & (peg < 0.7),
            (peg >= 0.7) & (peg < 1.0),
            (peg >= 1.0) & (peg < 1.2),
            (peg >= 1.2) & (peg < 1.5),
            peg >= 1.5
        ]
        peg_choices = [-50, 50, 45, 35, 20, 5, -30]
        
        for condition, points in zip(peg_conditions, peg_choices):
            score = np.where(condition, score + points, score)
        
        # 2. 成长稳定性（30分）
        growth_conditions = [
            (growth >= 10) & (growth <= 25),
            ((growth >= 5) & (growth < 10)) | ((growth > 25) & (growth <= 35)),
            ((growth > 0) & (growth < 5)) | ((growth > 35) & (growth <= 50)),
            growth <= 0,
            growth > 50
        ]
        growth_choices = [30, 20, 10, -20, -10]
        
        for condition, points in zip(growth_conditions, growth_choices):
            score = np.where(condition, score + points, score)
        
        # 3. 财务健康度（15分）
        debt_conditions = [
            debt_ratio < 20,
            (debt_ratio >= 20) & (debt_ratio < 35),
            (debt_ratio >= 35) & (debt_ratio < 50),
            (debt_ratio >= 50) & (debt_ratio < 65),
            debt_ratio >= 65
        ]
        debt_choices = [15, 12, 8, 3, -10]
        
        for condition, points in zip(debt_conditions, debt_choices):
            score = np.where(condition, score + points, score)
        
        # 4. 公司规模加分（5分）
        size_bonus = np.where((market_cap >= 5e9) & (market_cap <= 100e9), 5, 0)
        score += size_bonus
        
        # 分数约束：0-100分
        score = np.clip(score, 0, 100)
        
        return float(score) if score.size == 1 else score
    
    except Exception as e:
        return 0

def score_buf_lyn(df):
    """
    综合评分函数 - 向量化版本
    """
    try:
        result_df = df.copy()
        
        # 向量化计算两个评分
        result_df['lynch_score'] = lynch_score(result_df)
        result_df['buffett_score'] = buffett_score(result_df)
        
        # 计算综合得分
        result_df['integrated_score'] = (
            result_df['buffett_score'] * 0.6 + 
            result_df['lynch_score'] * 0.4
        )
        
        # 筛选合格股票并排序
        qualified_stocks = result_df[result_df['integrated_score'] > 60]
        qualified_stocks = qualified_stocks.sort_values(by='integrated_score', ascending=False)
        
        return qualified_stocks
    
    except Exception as e:
        print(f"评分计算错误: {e}")
        return pd.DataFrame()
    
# 获取历史行情数据
@st.cache_data
def get_stock_history(stock_code, start_date, end_date):
    try:
        symbol = stock_code[2:]
        
        # 格式化日期
        start_str = start_date.strftime('%Y%m%d')
        end_str = end_date.strftime('%Y%m%d')
        
        stock_data = ak.stock_zh_a_hist(symbol=symbol, period="daily", 
                                      start_date=start_str, end_date=end_str,
                                      adjust="hfq")
        
        if not stock_data.empty:
            stock_data['日期'] = pd.to_datetime(stock_data['日期'])
            stock_data = stock_data.set_index('日期')
            return stock_data
        else:
            return pd.DataFrame()
            
    except Exception as e:
        st.error(f"获取 {stock_code} 历史数据失败: {e}")
        return pd.DataFrame()

# 回测分析函数
def backtest_strategy(df, top_n=10, initial_capital=100000, start_date=None, end_date=None):
    results = []
    
    # 设置默认日期
    if end_date is None:
        end_date = datetime.now()
    if start_date is None:
        start_date = end_date - timedelta(days=365)
    
    for i, stock in df.head(top_n).iterrows():
        try:
            stock_code = stock['代码']
            stock_name = stock['名称']
            
            # 获取历史数据
            history_data = get_stock_history(stock_code, start_date, end_date)
            
            if not history_data.empty and len(history_data) > 30:  # 降低最小数据要求
                # 计算收益率
                start_price = history_data['收盘'].iloc[0]
                end_price = history_data['收盘'].iloc[-1]
                total_return = (end_price - start_price) / start_price * 100
                
                # 计算年化收益率
                days_held = (history_data.index[-1] - history_data.index[0]).days
                annual_return = (1 + total_return/100) ** (365/days_held) - 1 if days_held > 0 else 0
                
                # 计算最大回撤
                cumulative_max = history_data['收盘'].cummax()
                drawdown = (history_data['收盘'] - cumulative_max) / cumulative_max * 100
                max_drawdown = drawdown.min()
                
                # 计算波动率
                daily_returns = history_data['收盘'].pct_change().dropna()
                volatility = daily_returns.std() * np.sqrt(252) * 100 if len(daily_returns) > 1 else 0
                
                # 计算夏普比率
                risk_free_rate = 0.03  # 假设无风险利率3%
                sharpe_ratio = (annual_return - risk_free_rate) / (volatility/100) if volatility > 0 else 0
                
                results.append({
                    '代码': stock_code,
                    '名称': stock_name,
                    '综合评分': stock['integrated_score'],
                    '巴菲特评分': stock['buffett_score'],
                    '林奇评分': stock['lynch_score'],
                    '总收益率%': round(total_return, 2),
                    '年化收益率%': round(annual_return * 100, 2),
                    '最大回撤%': round(max_drawdown, 2),
                    '波动率%': round(volatility, 2),
                    '夏普比率': round(sharpe_ratio, 2),
                    '起始价格': round(start_price, 2),
                    '结束价格': round(end_price, 2),
                    '回测期间': f"{start_date.strftime('%Y-%m-%d')} 至 {end_date.strftime('%Y-%m-%d')}",
                    '交易日数': days_held
                })
                
        except Exception as e:
            continue
    
    return pd.DataFrame(results)

# 使用reportlab生成PDF报告
# 注册中文字体
def register_chinese_font():
    """注册中文字体"""
    try:
        # 尝试不同的字体路径
        font_paths = [
            'C:/Windows/Fonts/simsun.ttc',  # Windows
            'C:/Windows/Fonts/simhei.ttf',  # Windows 黑体
            '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',  # Linux
            '/System/Library/Fonts/STHeiti Light.ttc',  # macOS
        ]
        
        for font_path in font_paths:
            if os.path.exists(font_path):
                pdfmetrics.registerFont(TTFont('ChineseFont', font_path))
                return 'ChineseFont'
        
        # 如果找不到中文字体，使用默认字体（英文）
        st.warning("未找到中文字体，PDF将显示英文")
        return 'Helvetica'
        
    except Exception as e:
        st.warning(f"字体注册失败: {e}，使用默认字体")
        return 'Helvetica'

# 使用reportlab生成PDF报告（修复中文支持）
def generate_pdf_report(df, backtest_results=None):
    try:
        # 注册中文字体

        # chinese_font = register_chinese_font()
        pdfmetrics.registerFont(TTFont('ChineseFont', 'fonts/STHeiti Light.ttc'))
        chinese_font = 'ChineseFont'
        # 创建内存中的PDF文档
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4, 
                              topMargin=1*inch, bottomMargin=1*inch,
                              leftMargin=0.5*inch, rightMargin=0.5*inch)
        
        # 创建自定义样式（支持中文）
        styles = getSampleStyleSheet()
        
        # 标题样式
        title_style = ParagraphStyle(
            'ChineseTitle',
            parent=styles['Heading1'],
            fontName=chinese_font,
            fontSize=16,
            spaceAfter=30,
            alignment=1  # 居中
        )
        
        # 标题样式
        heading_style = ParagraphStyle(
            'ChineseHeading',
            parent=styles['Heading2'],
            fontName=chinese_font,
            fontSize=14,
            spaceAfter=12,
            textColor=colors.HexColor('#1f77b4')
        )
        
        # 正文字体样式
        normal_style = ParagraphStyle(
            'ChineseNormal',
            parent=styles['Normal'],
            fontName=chinese_font,
            fontSize=10,
            spaceAfter=6
        )
        
        # 小字体样式
        small_style = ParagraphStyle(
            'ChineseSmall',
            parent=styles['Normal'],
            fontName=chinese_font,
            fontSize=8,
            spaceAfter=6
        )
        
        # 创建内容列表
        story = []
        
        # 标题
        title = Paragraph("价值投资量化分析报告", title_style)
        story.append(title)
        story.append(Spacer(1, 0.2*inch))
        
        # 基本信息
        story.append(Paragraph(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}", normal_style))
        story.append(Paragraph(f"分析股票数量: {len(df)}", normal_style))
        story.append(Paragraph(f"平均综合评分: {df['integrated_score'].mean():.2f}", normal_style))
        story.append(Paragraph(f"平均巴菲特评分: {df['buffett_score'].mean():.2f}", normal_style))
        story.append(Paragraph(f"平均林奇评分: {df['lynch_score'].mean():.2f}", normal_style))
        story.append(Spacer(1, 0.2*inch))
        
        # 评分分布
        story.append(Paragraph("评分分布统计", heading_style))
        score_90_100 = len(df[df['integrated_score'] >= 90])
        score_80_89 = len(df[(df['integrated_score'] >= 80) & (df['integrated_score'] < 90)])
        score_70_79 = len(df[(df['integrated_score'] >= 70) & (df['integrated_score'] < 80)])
        score_60_69 = len(df[(df['integrated_score'] >= 60) & (df['integrated_score'] < 70)])
        
        story.append(Paragraph(f"90-100分: {score_90_100}支", normal_style))
        story.append(Paragraph(f"80-89分: {score_80_89}支", normal_style))
        story.append(Paragraph(f"70-79分: {score_70_79}支", normal_style))
        story.append(Paragraph(f"60-69分: {score_60_69}支", normal_style))
        story.append(Spacer(1, 0.2*inch))
        
        # TOP10股票表格
        story.append(Paragraph("TOP10 推荐股票", heading_style))
        story.append(Spacer(1, 0.1*inch))
        
        # 准备表格数据
        table_data = [['代码', '名称', '综合', '巴菲特', '林奇', 'ROE%', '毛利率%', 'PEG']]
        
        for i, stock in df.head(10).iterrows():
            table_data.append([
                stock['代码'],
                stock['名称'][:6],  # 限制名称长度
                f"{stock['integrated_score']:.1f}",
                f"{stock['buffett_score']:.1f}",
                f"{stock['lynch_score']:.1f}",
                f"{stock.get('加权平均净资产收益率', 0):.1f}",
                f"{stock.get('销售毛利率', 0):.1f}",
                f"{stock.get('PEG值', 0):.2f}"
            ])
        
        # 创建表格
        table = Table(table_data, colWidths=[0.7*inch, 1.0*inch, 0.5*inch, 0.6*inch, 
                                           0.5*inch, 0.5*inch, 0.6*inch, 0.5*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1f77b4')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), chinese_font),
            ('FONTSIZE', (0, 0), (-1, 0), 9),
            ('FONTNAME', (0, 1), (-1, -1), chinese_font),
            ('FONTSIZE', (0, 1), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#dee2e6'))
        ]))
        
        story.append(table)
        story.append(Spacer(1, 0.3*inch))
        
        # 回测结果
        if backtest_results is not None and not backtest_results.empty:
            story.append(Paragraph("策略回测结果", heading_style))
            
            # 回测期间信息
            if '回测期间' in backtest_results.columns:
                story.append(Paragraph(f"回测期间: {backtest_results['回测期间'].iloc[0]}", normal_style))
            
            # 回测统计
            avg_return = backtest_results['总收益率%'].mean()
            avg_annual_return = backtest_results['年化收益率%'].mean()
            avg_drawdown = backtest_results['最大回撤%'].mean()
            win_rate = len(backtest_results[backtest_results['总收益率%'] > 0]) / len(backtest_results) * 100
            
            story.append(Paragraph(f"平均总收益率: {avg_return:.1f}%", normal_style))
            story.append(Paragraph(f"平均年化收益率: {avg_annual_return:.1f}%", normal_style))
            story.append(Paragraph(f"平均最大回撤: {avg_drawdown:.1f}%", normal_style))
            story.append(Paragraph(f"胜率: {win_rate:.1f}%", normal_style))
            story.append(Spacer(1, 0.1*inch))
            
            # 回测详细表格
            backtest_table_data = [['代码', '名称', '总收益%', '年化%', '最大回撤%', '夏普比率']]
            
            for i, result in backtest_results.iterrows():
                backtest_table_data.append([
                    result['代码'],
                    result['名称'][:6],
                    f"{result['总收益率%']:.1f}",
                    f"{result['年化收益率%']:.1f}",
                    f"{result['最大回撤%']:.1f}",
                    f"{result['夏普比率']:.2f}"
                ])
            
            backtest_table = Table(backtest_table_data, 
                                 colWidths=[0.7*inch, 0.9*inch, 0.7*inch, 
                                          0.7*inch, 0.8*inch, 0.7*inch])
            backtest_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#28a745')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), chinese_font),
                ('FONTSIZE', (0, 0), (-1, 0), 9),
                ('FONTNAME', (0, 1), (-1, -1), chinese_font),
                ('FONTSIZE', (0, 1), (-1, -1), 8),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#e8f5e8')),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#c8e6c9'))
            ]))
            
            story.append(backtest_table)
            story.append(Spacer(1, 0.3*inch))
        
        # 投资策略说明
        story.append(Paragraph("投资策略说明", heading_style))
        
        strategy_text = """
        本报告基于巴菲特质量选股与林奇成长选股的复合策略，通过量化分析筛选优质股票。
        
        <b>评分体系：</b>
        1. 巴菲特质量评分（权重60%）
           - 杜邦分解：销售净利率（20%） + 总资产周转率（20%） + 权益乘数：负债水平（10%）
           - 毛利率：衡量护城河（15%）
           - 现金流验证：自由现金流 + 净现比（20%）
           - PE估值：与ROE联动（15%）
        
        
        2. 林奇成长评分（权重40%）
           - PEG价值核心：估值与成长匹配（50分）
           - 成长稳定性：可持续增长能力（30分）
           - 财务健康度：负债水平（15分）
           - 公司规模：中小型成长股偏好（5分）
        
        <b>综合评分 = 巴菲特评分 × 60% + 林奇评分 × 40%</b>
        
        <b>投资建议：</b>
        - 90分以上：强烈推荐，优质标的
        - 80-89分：重点关注，具备投资价值
        - 70-79分：谨慎关注，需进一步分析
        - 60-69分：保持观望，注意风险
        """
        
        strategy_style = ParagraphStyle(
            'StrategyStyle',
            parent=normal_style,
            fontName=chinese_font,
            fontSize=9,
            leading=12,
            spaceAfter=6
        )
        
        strategy_paragraph = Paragraph(strategy_text, strategy_style)
        story.append(strategy_paragraph)
        
        # 构建PDF文档
        doc.build(story)
        
        # 获取PDF内容
        pdf_content = buffer.getvalue()
        buffer.close()
        
        return io.BytesIO(pdf_content)
        
    except Exception as e:
        st.error(f"PDF生成失败: {e}")
        # 返回一个简单的PDF文件作为备用
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4)
        styles = getSampleStyleSheet()
        story = [Paragraph("报告生成失败", styles['Heading1']), 
                Paragraph(f"错误信息: {str(e)}", styles['Normal'])]
        doc.build(story)
        pdf_content = buffer.getvalue()
        buffer.close()
        return io.BytesIO(pdf_content)


# 数据加载和预处理保持不变
@st.cache_data
def load_and_process_data():
    try:
        df_value = pd.read_csv("A股公司估值.csv")
        df_financial = pd.read_csv("A股公司财务指标.csv")
        
        value_columns = ['代码', '名称', '总市值', 'PE(TTM)', 'PEG值']
        financial_columns = ['代码', '加权平均净资产收益率', '销售毛利率', '资产负债率', '净利润同比增长率', '销售净利率', '总资产周转率', '权益乘数', '每股经营活动现金流量净额', '基本每股收益']
        
        value = df_value[value_columns]
        fin = df_financial[financial_columns]
        
        score_data = value.merge(fin, on='代码', how='inner')
        scored_data = score_buf_lyn(score_data)
        
        return scored_data.round(2)
        
    except Exception as e:
        st.error(f"数据加载失败: {e}")
        return pd.DataFrame()

def main():
    # 标题和介绍
    st.markdown('<h1 class="main-header">🎯 价值投资量化分析平台</h1>', unsafe_allow_html=True)
    st.markdown("""
    **基于巴菲特质量选股 × 林奇成长选股的复合策略**
    
    融合杜邦分析、现金流验证、PEG估值等多维度量化评估
    """)
    
    # 加载数据
    df = load_and_process_data()
    
    if df.empty:
        st.warning("请确保数据文件存在于当前目录")
        return
    
    # 侧边栏
    st.sidebar.header("🔧 控制面板")
    
    # 数据筛选选项
    st.sidebar.subheader("数据筛选")
    min_score = st.sidebar.slider("最低综合评分", 0, 100, 70, 5)
    min_buffett = st.sidebar.slider("最低巴菲特评分", 0, 100, 60, 5)
    min_lynch = st.sidebar.slider("最低林奇评分", 0, 100, 50, 5)
    
    # 应用筛选
    filtered_df = df[
        (df['integrated_score'] >= min_score) &
        (df['buffett_score'] >= min_buffett) &
        (df['lynch_score'] >= min_lynch)
    ].copy()
    
    # 顶部KPI指标
    st.markdown("---")
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        avg_score = filtered_df['integrated_score'].mean()
        st.metric("平均综合评分", f"{avg_score:.1f}")
    
    with col2:
        avg_buffett = filtered_df['buffett_score'].mean()
        st.metric("平均巴菲特评分", f"{avg_buffett:.1f}")
    
    with col3:
        avg_lynch = filtered_df['lynch_score'].mean()
        st.metric("平均林奇评分", f"{avg_lynch:.1f}")
    
    with col4:
        high_quality_count = len(filtered_df[filtered_df['integrated_score'] >= 80])
        st.metric("优质股票(80+)", f"{high_quality_count}支")
    
    with col5:
        low_peg_count = len(filtered_df[filtered_df['PEG值'] < 1])
        st.metric("PEG<1股票", f"{low_peg_count}支")
    
    # 主内容区域
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📊 综合概览", "📈 评分分析", "💰 财务指标", "🎯 个股详情", "📈 策略回测", "💾 报告生成"])
    
    with tab1:
        display_overview_tab(filtered_df)
    
    with tab2:
        display_score_analysis_tab(filtered_df)
    
    with tab3:
        display_financial_analysis_tab(filtered_df)
    
    with tab4:
        display_stock_detail_tab(filtered_df)
    
    with tab5:
        display_backtest_tab(filtered_df)
    
    with tab6:
        display_report_generation_tab(filtered_df)

def display_overview_tab(df):
    st.subheader("🏆 股票综合概览")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig = go.Figure()
        top10 = df.head(10)
        fig.add_trace(go.Bar(
            y=top10['名称'] + ' (' + top10['代码'] + ')',
            x=top10['integrated_score'],
            orientation='h',
            marker_color='#1f77b4',
            name='综合评分',
            text=top10['integrated_score'].round(1),
            textposition='auto'
        ))
        fig.update_layout(
            title='TOP10 股票综合评分排行榜',
            xaxis_title='综合评分',
            yaxis_title='股票名称',
            height=500,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📋 快速统计")
        score_ranges = [
            ("90-100分", len(df[df['integrated_score'] >= 90])),
            ("80-89分", len(df[(df['integrated_score'] >= 80) & (df['integrated_score'] < 90)])),
            ("70-79分", len(df[(df['integrated_score'] >= 70) & (df['integrated_score'] < 80)])),
            ("60-69分", len(df[(df['integrated_score'] >= 60) & (df['integrated_score'] < 70)]))
        ]
        
        for range_text, count in score_ranges:
            st.write(f"- {range_text}: {count}支")
        
        st.markdown("---")
        
        st.markdown("**财务质量统计:**")
        st.write(f"- ROE > 15%: {len(df[df['加权平均净资产收益率'] > 15])}支")
        st.write(f"- 毛利率 > 40%: {len(df[df['销售毛利率'] > 40])}支")
        st.write(f"- PEG < 1: {len(df[df['PEG值'] < 1])}支")
        st.write(f"- 利润增长 > 10%: {len(df[df['净利润同比增长率'] > 10])}支")

def display_score_analysis_tab(df):
    st.subheader("📊 评分维度分析")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Box(y=df['buffett_score'], name='巴菲特评分', boxpoints='all'))
        fig.add_trace(go.Box(y=df['lynch_score'], name='林奇评分', boxpoints='all'))
        fig.add_trace(go.Box(y=df['integrated_score'], name='综合评分', boxpoints='all'))
        fig.update_layout(
            title='评分分布对比',
            yaxis_title='分数',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.scatter(df, 
                        x='buffett_score', 
                        y='lynch_score',
                        color='integrated_score',
                        size='总市值',
                        hover_data=['名称', '代码', 'PE(TTM)', 'PEG值'],
                        title='质量 vs 成长 评分分布',
                        labels={
                            'buffett_score': '巴菲特评分 (质量)',
                            'lynch_score': '林奇评分 (成长)',
                            'integrated_score': '综合评分'
                        })
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    fig = go.Figure()
    fig.add_trace(go.Bar(name='巴菲特评分', x=df['名称'], y=df['buffett_score']))
    fig.add_trace(go.Bar(name='林奇评分', x=df['名称'], y=df['lynch_score']))
    fig.add_trace(go.Bar(name='综合评分', x=df['名称'], y=df['integrated_score']))
    fig.update_layout(
        title='TOP10 股票评分构成',
        xaxis_title='股票名称',
        yaxis_title='分数',
        barmode='group'
    )
    st.plotly_chart(fig, use_container_width=True)

def display_financial_analysis_tab(df):
    st.subheader("💰 财务指标深度分析")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.scatter(df, 
                        x='加权平均净资产收益率', 
                        y='净利润同比增长率',
                        color='integrated_score',
                        size='总市值',
                        hover_data=['名称', '代码', '销售毛利率'],
                        title='盈利能力 vs 成长性分析',
                        labels={
                            '加权平均净资产收益率': 'ROE (%)',
                            '净利润同比增长率': '净利润增长率 (%)'
                        })
        fig.add_hline(y=10, line_dash="dash", line_color="green", annotation_text="增长10%")
        fig.add_vline(x=15, line_dash="dash", line_color="blue", annotation_text="ROE15%")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.scatter(df,
                       x='PEG值',
                       y='销售毛利率', 
                       color='lynch_score',
                       size='总市值',
                       hover_data=['名称', '代码', '净利润同比增长率'],
                       title='PEG估值 vs 盈利质量分析',
                       labels={
                           'PEG值': 'PEG (越低越好)',
                           '销售毛利率': '毛利率 (%)'
                       })
        fig.add_vline(x=1, line_dash="dash", line_color="red", annotation_text="PEG=1")
        fig.add_hline(y=40, line_dash="dash", line_color="green", annotation_text="毛利率40%")
        st.plotly_chart(fig, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(df, x='销售净利率', nbins=20, 
                          title='销售净利率分布')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.histogram(df, x='总资产周转率', nbins=20,
                          title='总资产周转率分布')
        st.plotly_chart(fig, use_container_width=True)

def display_stock_detail_tab(df):
    st.subheader("🎯 个股深度分析")
    
    selected_stock = st.selectbox(
        "选择股票查看详情:",
        df['名称'] + ' (' + df['代码'] + ')'
    )
    
    if selected_stock:
        stock_code = selected_stock.split('(')[-1].split(')')[0]
        stock_data = df[df['代码'] == stock_code].iloc[0]
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown(f"### {stock_data['名称']} ({stock_data['代码']})")
            
            st.markdown('<div class="stock-card">', unsafe_allow_html=True)
            st.metric("综合评分", f"{stock_data['integrated_score']:.1f}")
            st.metric("巴菲特评分", f"{stock_data['buffett_score']:.1f}")
            st.metric("林奇评分", f"{stock_data['lynch_score']:.1f}")
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="stock-card">', unsafe_allow_html=True)
            st.write("**关键财务指标:**")
            st.write(f"- ROE: {stock_data['加权平均净资产收益率']:.1f}%")
            st.write(f"- 毛利率: {stock_data['销售毛利率']:.1f}%")
            st.write(f"- 销售净利率: {stock_data['销售净利率']:.1f}%")
            st.write(f"- PE(TTM): {stock_data['PE(TTM)']:.2f}")
            st.write(f"- 总资产周转率: {stock_data['总资产周转率']:.2f}")
            st.write(f"- 权益乘数: {stock_data['权益乘数']:.2f}")
            st.write(f"- PEG: {stock_data['PEG值']:.3f}")
            st.write(f"- 总市值: {stock_data['总市值']/1e8:.1f} 亿元")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            categories = ['盈利能力', '成长性', '估值合理性', '财务健康', '运营效率', '综合质量']
            
            values = [
                min((stock_data['加权平均净资产收益率'] + stock_data['销售毛利率']) / 2, 100),
                min(max(stock_data['净利润同比增长率'] + 50, 0), 100),
                min(max(100 - stock_data['PE(TTM)'] * 2, 0), 100),
                min(100 - stock_data['资产负债率'], 100),
                min(stock_data['总资产周转率'] * 50, 100),  # 假设2.0为满分
                stock_data['integrated_score']
            ]
            
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=values + values[:1],
                theta=categories + categories[:1],
                fill='toself',
                name='能力评估'
            ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 100]
                    )),
                showlegend=False,
                title="个股能力雷达图",
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)

def display_backtest_tab(df):
    st.subheader("📈 投资策略回测分析")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### 回测参数")
        
        st.markdown("**回测期间选择**")
        
        default_end_date = datetime.now()
        default_start_date = default_end_date - timedelta(days=365)
        
        col_start, col_end = st.columns(2)
        with col_start:
            start_date = st.date_input(
                "开始日期",
                value=default_start_date,
                max_value=datetime.now() - timedelta(days=30),  # 至少30天前
                help="选择回测开始日期"
            )
        with col_end:
            end_date = st.date_input(
                "结束日期", 
                value=default_end_date,
                max_value=datetime.now(),
                help="选择回测结束日期"
            )
        
        if start_date >= end_date:
            st.error("❌ 开始日期必须早于结束日期")
            return
        
        if (end_date - start_date).days < 30:
            st.warning("⚠️ 回测期间建议至少30天")
        
        top_n = st.slider("回测股票数量", 1, 20, 10, 1)
        initial_capital = st.number_input("初始资金(元)", 10000, 1000000, 100000, 10000)
        
        if st.button("🚀 开始回测", type="primary"):
            with st.spinner("正在进行回测分析..."):
                start_dt = datetime.combine(start_date, datetime.min.time())
                end_dt = datetime.combine(end_date, datetime.min.time())
                
                backtest_results = backtest_strategy(
                    df, 
                    top_n=top_n, 
                    initial_capital=initial_capital,
                    start_date=start_dt,
                    end_date=end_dt
                )
                
                if not backtest_results.empty:
                    st.session_state.backtest_results = backtest_results
                    st.session_state.backtest_period = f"{start_date} 至 {end_date}"
                    st.success(f"回测完成！共分析 {len(backtest_results)} 支股票")
                    st.info(f"回测期间: {start_date} 至 {end_date} ({(end_date - start_date).days}天)")
                else:
                    st.error("回测失败，请检查数据连接或调整日期范围")
    
    with col2:
        if 'backtest_results' in st.session_state:
            backtest_results = st.session_state.backtest_results
            
            st.markdown("### 回测结果汇总")
            
            if 'backtest_period' in st.session_state:
                st.info(f"📅 回测期间: {st.session_state.backtest_period}")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                avg_return = backtest_results['总收益率%'].mean()
                st.metric("平均总收益率", f"{avg_return:.1f}%")
            with col2:
                avg_annual_return = backtest_results['年化收益率%'].mean()
                st.metric("平均年化收益", f"{avg_annual_return:.1f}%")
            with col3:
                avg_drawdown = backtest_results['最大回撤%'].mean()
                st.metric("平均最大回撤", f"{avg_drawdown:.1f}%")
            with col4:
                win_rate = len(backtest_results[backtest_results['总收益率%'] > 0]) / len(backtest_results) * 100
                st.metric("胜率", f"{win_rate:.1f}%")
            
            st.markdown("### 详细回测结果")
            display_columns = ['代码', '名称', '总收益率%', '年化收益率%', '最大回撤%', '夏普比率', '起始价格', '结束价格']
            st.dataframe(backtest_results[display_columns])
            
            fig = px.bar(backtest_results, 
                        x='名称', 
                        y='总收益率%',
                        color='总收益率%',
                        title=f'各股票总收益率对比 ({st.session_state.get("backtest_period", "")})')
            st.plotly_chart(fig, use_container_width=True)
            
            fig = px.scatter(backtest_results,
                           x='波动率%',
                           y='年化收益率%',
                           size='综合评分',
                           color='总收益率%',
                           hover_data=['名称', '最大回撤%'],
                           title='风险收益分析')
            st.plotly_chart(fig, use_container_width=True)
            
            if st.checkbox("显示示例股票价格走势"):
                sample_stock = backtest_results.iloc[0]
                stock_code = sample_stock['代码']
                start_dt = datetime.combine(start_date, datetime.min.time())
                end_dt = datetime.combine(end_date, datetime.min.time())
                
                price_data = get_stock_history(stock_code, start_dt, end_dt)
                if not price_data.empty:
                    fig = px.line(price_data, x=price_data.index, y='收盘',
                                title=f"{sample_stock['名称']} 价格走势 ({start_date} 至 {end_date})")
                    st.plotly_chart(fig, use_container_width=True)

def display_report_generation_tab(df):
    st.subheader("💾 一键生成分析报告")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### PDF报告生成")
        st.write("生成包含以下内容的专业分析报告：")
        st.write("✅ TOP10推荐股票及详细评分")
        st.write("✅ 杜邦分析和财务指标汇总") 
        st.write("✅ 策略回测结果和风险指标")
        st.write("✅ 投资策略说明和建议")
        
        backtest_results = st.session_state.get('backtest_results', None)
        
        if st.button("📄 生成PDF报告", type="primary"):
            try:
                with st.spinner("正在生成PDF报告..."):
                    pdf_file = generate_pdf_report(df, backtest_results)
                    
                    st.download_button(
                        label="📥 下载PDF报告",
                        data=pdf_file.getvalue(),
                        file_name=f"价值投资分析报告_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                        mime="application/pdf"
                    )
                    
                    st.success("PDF报告生成成功！")
            except Exception as e:
                st.error(f"PDF生成失败: {e}")
    
    with col2:
        st.markdown("### 数据导出")
        
        csv = df.to_csv(index=False)
        st.download_button(
            label="📊 下载CSV数据",
            data=csv,
            file_name=f"价值投资筛选结果_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
        
        if 'backtest_results' in st.session_state:
            backtest_csv = st.session_state.backtest_results.to_csv(index=False)
            st.download_button(
                label="📈 下载回测数据",
                data=backtest_csv,
                file_name=f"策略回测结果_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )

if __name__ == "__main__":
    main()