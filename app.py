from pathlib import Path

import pandas as pd
import plotly.express as px

BASELINE = "Baseline"
RECENT = "Recent"
PERIODS = [BASELINE, RECENT]
STAGES = ["picking_minutes", "packing_minutes", "waiting_minutes"]
REQUIRED = [
    "order_id", "warehouse", "zone", "shift", "sku_count",
    "order_time", *STAGES, "deadline", "actual_time", "status"
]


def load_orders(source, excel=False):
    """Read raw data and calculate reliable order-level metrics."""
    df = pd.read_excel(source) if excel else pd.read_csv(source)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("缺少必要字段：" + ", ".join(missing))
    if df[["order_id", "status"]].isna().any().any():
        raise ValueError("订单编号或状态存在缺失值")
    if df["order_id"].duplicated().any():
        raise ValueError("存在重复订单编号")
    df = df[df["status"] == "completed"].copy()
    if df.empty:
        raise ValueError("没有已完成的订单")
    for c in ["order_time", "deadline", "actual_time"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    for c in ["sku_count", *STAGES]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[REQUIRED].isna().any().any():
        raise ValueError("存在缺失值、无效日期或无效数值")
    if (df[["sku_count", *STAGES]] < 0).any().any():
        raise ValueError("商品种类数或作业耗时不能为负数")
    df["total_minutes"] = (
        df["actual_time"] - df["order_time"]
    ).dt.total_seconds() / 60
    if (
        (df["deadline"] < df["order_time"]).any()
        or (df["total_minutes"] < 0).any()
        or ((df["total_minutes"] - df[STAGES].sum(axis=1)).abs() > 1e-6).any()
    ):
        raise ValueError("订单时间逻辑不一致")
    df["is_late"] = df["actual_time"] > df["deadline"]
    df["late_minutes"] = (
        (df["actual_time"] - df["deadline"]).dt.total_seconds() / 60
    ).clip(lower=0)
    df["date"] = df["order_time"].dt.normalize()
    cutoff = df["date"].min() + pd.Timedelta(days=7)
    df["period"] = BASELINE
    df.loc[df["date"] >= cutoff, "period"] = RECENT
    df["shift"] = df["shift"].astype(str)
    df["zone"] = df["zone"].astype(str)
    df["shift_zone"] = df["shift"] + " / " + df["zone"]
    return df


def summarize(df, keys):
    """Aggregate orders, delayed orders, and processing time."""
    result = df.groupby(keys, as_index=False).agg(
        orders=("order_id", "count"),
        late_orders=("is_late", "sum"),
        late_rate=("is_late", "mean"),
        avg_total=("total_minutes", "mean"),
        avg_picking=("picking_minutes", "mean"),
        avg_packing=("packing_minutes", "mean"),
        avg_waiting=("waiting_minutes", "mean"),
    )
    result["late_rate"] *= 100
    return result


def compare(df, group, metric):
    """Rank comparable groups by change in average minutes."""
    long = df.groupby([group, "period"], as_index=False)[metric].mean()
    wide = long.pivot(index=group, columns="period", values=metric)
    wide = wide.reindex(columns=PERIODS).dropna().reset_index()
    wide["Change"] = wide[RECENT] - wide[BASELINE]
    return long, wide.sort_values("Change", ascending=False)


def make_comparison_chart(long, group, metric, title):
    return px.bar(
        long, x=group, y=metric, color="period", barmode="group",
        category_orders={"period": PERIODS},
        color_discrete_map={BASELINE: "#648DA5", RECENT: "#D47A53"},
        title=title,
        labels={group: "Shift" if group == "shift" else "Shift / Zone",
                metric: "Average minutes", "period": "Period"},
    )


def main():
    import streamlit as st

    st.set_page_config(page_title="智能仓储运营看板", layout="wide")
    st.title("智能仓储运营诊断助手")
    st.caption("Warehouse AI Copilot · V0.1 数据可视化原型")
    st.info("当前为确定性数据分析模块；尚未接入大语言模型。默认数据为个人项目模拟数据。")

    st.sidebar.header("数据源与筛选")
    uploaded = st.sidebar.file_uploader(
        "上传订单 CSV / Excel", type=["csv", "xlsx"]
    )
    default = Path(__file__).resolve().parent / "warehouse_orders.csv"
    if uploaded is None and not default.exists():
        st.warning("请上传订单文件，或将 warehouse_orders.csv 放在 app.py 同一文件夹。")
        st.stop()
    try:
        df = load_orders(
            uploaded if uploaded is not None else default,
            excel=uploaded is not None and uploaded.name.lower().endswith(".xlsx"),
        )
    except Exception as e:
        st.error(f"读取或校验数据失败：{e}")
        st.stop()

    st.sidebar.caption(f"当前数据：{uploaded.name if uploaded is not None else default.name}")
    shifts = sorted(df["shift"].unique().tolist())
    zones = sorted(df["zone"].unique().tolist())
    selected_shifts = st.sidebar.multiselect("班次", shifts, default=shifts)
    selected_zones = st.sidebar.multiselect("库区", zones, default=zones)
    period = st.sidebar.selectbox("分析时段", ["全部", "基准期（前7天）", "观察期（第8天起）"])
    scope = df[df["shift"].isin(selected_shifts) & df["zone"].isin(selected_zones)].copy()
    filtered = scope.copy()
    if period != "全部":
        filtered = filtered[filtered["period"] == (BASELINE if period.startswith("基准") else RECENT)]
    if filtered.empty:
        st.warning("当前筛选条件下没有订单，请调整左侧筛选项。")
        st.stop()

    st.subheader("一、核心运营指标")
    late = int(filtered["is_late"].sum())
    a, b, c, d = st.columns(4)
    a.metric("订单总量", f"{len(filtered):,}")
    b.metric("出库及时率", f"{1 - filtered['is_late'].mean():.2%}")
    c.metric("超时订单量", f"{late:,}")
    d.metric("平均处理耗时", f"{filtered['total_minutes'].mean():.2f} min")
    st.caption("以上指标仅统计当前筛选范围内的已完成订单；超时定义为实际出库时间晚于承诺出库时间。")

    st.subheader("二、出库时效分析")
    daily = summarize(filtered, ["date"])
    by_shift = summarize(filtered, ["shift"])
    left, right = st.columns(2)
    with left:
        fig = px.line(
            daily, x="date", y="late_rate", markers=True,
            title="Daily outbound delay rate",
            labels={"date": "Order date", "late_rate": "Delay rate (%)"},
            hover_data=["orders", "late_orders"],
        )
        fig.update_yaxes(range=[0, 100], ticksuffix="%")
        fig.update_traces(line_color="#387F92")
        st.plotly_chart(fig)
    with right:
        fig = px.bar(
            by_shift, x="shift", y="late_rate", color="shift",
            title="Outbound delay rate by shift",
            labels={"shift": "Shift", "late_rate": "Delay rate (%)"},
            hover_data=["orders", "late_orders"],
        )
        fig.update_yaxes(range=[0, 100], ticksuffix="%")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig)

    st.subheader("三、作业环节异常对比")
    st.caption("此模块保留完整基准期和观察期，仅随班次、库区筛选变化，不受上方时段筛选限制。")
    st.caption(f"基准期起始：{df['date'].min():%Y-%m-%d}；观察期起始：{df['date'].min() + pd.Timedelta(days=7):%Y-%m-%d}。")
    for group, metric, title, heading in [
        ("shift", "picking_minutes", "Picking time by shift", "拣选耗时增量排名"),
        ("shift_zone", "waiting_minutes", "Waiting time by shift and zone", "等待耗时增量排名"),
    ]:
        long, wide = compare(scope, group, metric)
        if wide.empty:
            st.info(f"{heading}：没有同时覆盖两个时期的可比组。")
            continue
        long = long[long[group].isin(wide[group])]
        st.plotly_chart(make_comparison_chart(long, group, metric, title))
        st.markdown("**" + heading + "（分钟）**")
        st.dataframe(wide.round(2).rename(columns={
            group: "班次" if group == "shift" else "班次 / 库区",
            BASELINE: "基准期", RECENT: "观察期", "Change": "耗时增量",
        }), hide_index=True)
    st.caption("耗时增量用于排查优先级排序，不代表已经证实根因，也不是统计显著性检验。")

    st.subheader("四、订单明细与异常订单")
    only_late = st.checkbox("仅查看超时订单", value=True)
    detail = filtered[filtered["is_late"]].copy() if only_late else filtered.copy()
    detail = detail.sort_values("late_minutes", ascending=False)
    cols = ["order_id", "shift", "zone", "order_time", *STAGES,
            "total_minutes", "deadline", "actual_time", "late_minutes", "is_late"]
    st.write(f"当前显示 {len(detail):,} 条订单")
    st.dataframe(detail[cols], hide_index=True)
    st.download_button(
        "下载当前订单明细 CSV",
        data=detail[cols].to_csv(index=False).encode("utf-8-sig"),
        file_name="filtered_orders.csv", mime="text/csv"
    )


if __name__ == "__main__":
    from app_v1_3 import main as run_dashboard

    run_dashboard()
