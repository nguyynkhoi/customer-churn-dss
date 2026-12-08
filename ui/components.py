import json
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

TIER_VERY_HIGH, TIER_HIGH, TIER_SAFE = "Rất cao", "Cao", "An toàn"
RISK_STYLES = {TIER_VERY_HIGH: "pill-rose", TIER_HIGH: "pill-amber", TIER_SAFE: "pill-green"}

PAGE_DESCRIPTIONS = {
    "Bảng điều khiển tổng quan": "Theo dõi tỷ lệ rời bỏ, số dư và đặc điểm của các nhóm khách hàng.",
    "Dự báo khách hàng rời bỏ": "Ước tính xác suất rời bỏ theo hồ sơ khách hàng hoặc tệp CSV.",
    "Tối ưu ngân sách": "Phân bổ Email, Call và Voucher trong giới hạn ngân sách và năng lực chăm sóc.",
    "So sánh kịch bản": "So sánh bốn chiến lược chăm sóc tại các mốc ngân sách đã chọn.",
    "Giải thích mô hình (SHAP)": "Xem mức độ đóng góp của từng đặc trưng vào dự báo Random Forest cơ sở.",
}


def apply_theme():
    css = Path(__file__).with_name("theme.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


def sidebar_navigation():
    with st.sidebar:
        st.container(key="sidebar_brand").markdown(
            "<div class='brand'>Trung tâm hỗ trợ quyết định</div>"
            "<div class='tagline'>Phân tích khách hàng ngân hàng</div>",
            unsafe_allow_html=True,
        )
        with st.container(key="sidebar_navigation"):
            return st.radio(
                "Phân hệ",
                list(PAGE_DESCRIPTIONS),
                key="active_page",
                label_visibility="collapsed",
            )


def page_header(page: str):
    with st.container(key="masthead"):
        st.title(page)
        st.caption(PAGE_DESCRIPTIONS[page])
    st.info("Nguyên mẫu DSS phục vụ thực nghiệm; đề xuất dựa trên giả định mô phỏng.")


def metric_card(parent, key: str, label: str, value, delta=None, **kwargs):
    parent.container(key=key).metric(label, value, delta=delta, **kwargs)


def risk_legend(threshold: float, very_high_cutoff: float):
    ranges = (
        (TIER_SAFE, f"p < {threshold:.4f}"),
        (TIER_HIGH, f"{threshold:.4f} ≤ p < {very_high_cutoff:.4f}"),
        (TIER_VERY_HIGH, f"p ≥ {very_high_cutoff:.4f}"),
    )
    items = "".join(
        f'<span class="risk-range">{pill(tier)} {escape(interval)}</span>'
        for tier, interval in ranges
    )
    with st.container(key="card_risk_legend"):
        st.markdown("**Ngưỡng phân tầng rủi ro**")
        st.html(f'<div class="risk-legend">{items}</div>')


def risk_result(parent, tier: str):
    with parent.container(key="card_risk_result"):
        st.markdown("**Phân tầng rủi ro**")
        st.html(pill(tier))


def show_plot(key: str, fig: go.Figure):
    # Tiêu đề ngoài SVG và bố trí nhãn cho mọi card biểu đồ (đã sửa).
    chart_title = fig.layout.title.text
    # Tiêu đề HTML trong card tránh bị cắt bởi viewport SVG Plotly (đã sửa).
    shap_titles = {
        "card_chart_4": "Beeswarm – mức độ & xu hướng đóng góp",
        "card_chart_5": "Waterfall – đóng góp của từng đặc trưng",
        "card_chart_6": "Tầm quan trọng trung bình |SHAP|",
    }
    # Chừa không gian cho nhãn và tiêu đề các biểu đồ SHAP (đã sửa).
    if key in {"card_chart_4", "card_chart_5", "card_chart_6"}:
        waterfall = key == "card_chart_5"
        fig.update_layout(
            margin=dict(l=240 if waterfall else 150,
                        r=90 if key == "card_chart_4" else 40, t=90, b=90),
            height=540 if waterfall else 520,
        )
        fig.update_xaxes(automargin=True, title_standoff=24,
                         tickfont=dict(size=11), title_font=dict(size=12))
        fig.update_yaxes(automargin=True, tickfont=dict(size=11),
                         ticklabelstandoff=8)
        if key == "card_chart_4":
            fig.update_xaxes(title_text="SHAP value (xác suất RF cơ sở)")
            fig.update_traces(marker_colorbar=dict(
                title=dict(text="Giá trị<br>đặc trưng", font=dict(size=11)),
                tickfont=dict(size=10), x=1.02,
            ), selector=dict(type="scatter"))
    with st.container(key=key):
        if key in shap_titles:
            st.markdown(f"**{shap_titles[key]}**")
            if key == "card_chart_5":
                st.caption("Đỏ: tăng nguy cơ · Xanh: giảm nguy cơ")
            fig.update_layout(title=None, margin=dict(t=30))
        else:
            if chart_title:
                st.markdown(f"**{chart_title}**")
            fig.update_layout(title=None, height=max(fig.layout.height or 380, 420))
            if any(trace.type == "pie" for trace in fig.data):
                fig.update_layout(margin=dict(l=35, r=35, t=20, b=100),
                                  legend=dict(y=-0.12))
                fig.update_traces(textposition="inside", textinfo="percent",
                                  selector=dict(type="pie"))
                fig.update_layout(uniformtext=dict(minsize=10, mode="hide"))
            if any(trace.type == "heatmap" for trace in fig.data):
                fig.update_layout(height=600, margin=dict(l=150, r=70, t=30, b=170))
                fig.update_xaxes(tickangle=-55, tickfont=dict(size=10), automargin=True)
                fig.update_yaxes(tickfont=dict(size=10), automargin=True)
        st.plotly_chart(fig, use_container_width=True, theme=None, config={"displaylogo": False})


def pill(tier: str) -> str:
    cls = RISK_STYLES[tier]
    return f"<span class='pill {cls}'><span class='dot'></span>{tier}</span>"


# ----------------------------------------------------------------------------
# TAB 1
# ----------------------------------------------------------------------------
# Bảng quyết định với status pills và card riêng (mới).
def show_data_card(key: str, data, **kwargs):
    with st.container(key=key):
        if isinstance(data, pd.DataFrame) and "Risk_Tier" in data.columns:
            page_size = 20
            pages = max(1, (len(data) + page_size - 1) // page_size)
            page = st.number_input("Trang dữ liệu", 1, pages, 1, key=f"{key}_page")
            visible = data.iloc[(page - 1) * page_size:page * page_size]
            table = visible.to_html(index=False, escape=True, classes="decision-table", border=0)
            for tier in RISK_STYLES:
                table = table.replace(f"<td>{tier}</td>", f"<td>{pill(tier)}</td>")
            st.markdown(f'<div class="table-scroll" role="region" aria-label="Kết quả phân tầng rủi ro" tabindex="0">{table}</div>', unsafe_allow_html=True)
            st.caption(f"{len(data):,} khách hàng · {page_size} dòng mỗi trang")
        else:
            st.dataframe(data, **kwargs)


def remember_page_scroll(selected_page: str):
    """Restore once, before revealing the newly rendered section."""
    page_json = json.dumps(selected_page, ensure_ascii=True)
    st.html("""
<style>
[data-testid="stMain"] { overflow-anchor: none; }
html.dss-switching [data-testid="stMainBlockContainer"] { visibility: hidden; }
html.dss-switching [data-testid="stMain"]::after {
    content: "Đang chuyển mục…"; position: fixed; top: 45%; left: 55%;
    color: #475569; font: 14px "Segoe UI", sans-serif; pointer-events: none;
}
</style>
<script>
(() => {
    const page = __PAGE__;
    const main = () => document.querySelector('[data-testid="stMain"]')
        || document.scrollingElement;
    const content = () => document.querySelector('[data-testid="stMainBlockContainer"]');
    const state = window.__dssScrollV2 ||= {
        page: null, offsets: new Map(), pending: false, cancel: null
    };
    if (!state.installed) {
        state.installed = true;
        document.addEventListener('scroll', event => {
            if (event.target === main() && state.page && !state.pending) {
                state.offsets.set(state.page, main().scrollTop);
            }
        }, {capture: true, passive: true});
        document.addEventListener('change', event => {
            if (!event.target.matches('input[type="radio"]')
                || !event.target.closest('.st-key-sidebar_navigation')) return;
            if (!state.pending && state.page) state.offsets.set(state.page, main().scrollTop);
            state.cancel?.();
            state.pending = true;
            document.documentElement.classList.add('dss-switching');
            // A failed/disconnected rerun must never leave the page hidden.
            clearTimeout(state.failsafe);
            state.failsafe = setTimeout(() => {
                document.documentElement.classList.remove('dss-switching');
                state.pending = false;
            }, 10000);
        }, true);
    }
    if (state.page === page && !state.pending) return;
    state.cancel?.();
    state.page = page;
    state.pending = true;
    document.documentElement.classList.add('dss-switching');
    const target = state.offsets.get(page) ?? 0;
    let quiet, deadline, frame, observer;
    const cancel = () => {
        clearTimeout(quiet);
        clearTimeout(deadline);
        cancelAnimationFrame(frame);
        observer?.disconnect();
    };
    const reveal = () => {
        cancel();
        clearTimeout(state.failsafe);
        // One scroll write only: do not fight charts, resize or user scrolling.
        main().scrollTo({top: target, behavior: 'instant'});
        state.pending = false;
        state.cancel = null;
        document.documentElement.classList.remove('dss-switching');
    };
    const settle = () => {
        clearTimeout(quiet);
        quiet = setTimeout(() => {
            cancelAnimationFrame(frame);
            frame = requestAnimationFrame(reveal);
        }, 60);
    };
    state.cancel = cancel;
    observer = new MutationObserver(settle);
    if (content()) observer.observe(content(), {childList: true, subtree: true});
    deadline = setTimeout(reveal, 1500);
    settle();
})();
</script>
""".replace("__PAGE__", page_json), unsafe_allow_javascript=True)
