
from pathlib import Path
import pandas as pd

# =====================================
# 1. 数据读取与质量检查
# =====================================

folder = Path(__file__).resolve().parent
df = pd.read_csv(folder / "warehouse_orders.csv")

# 将字符串转换为时间格式
for col in ["order_time", "deadline", "actual_time"]:
    df[col] = pd.to_datetime(df[col], errors="coerce")

# 检查缺失值和重复订单
print("原始订单数量：", len(df))
print("缺失值数量：", df.isnull().sum().sum())
print("重复订单数量：", df["order_id"].duplicated().sum())

if df.isnull().any().any():
    raise ValueError("存在缺失值或无效时间，请检查数据")

if df["order_id"].duplicated().any():
    raise ValueError("存在重复订单，请检查数据")

# 第一版只分析已完成订单
df = df[df["status"] == "completed"].copy()

if df.empty:
    raise ValueError("没有可分析的已完成订单")

# =====================================
# 2. 计算核心运营指标
# =====================================

# 订单实际处理耗时（分钟）
df["total_minutes"] = (
    df["actual_time"] - df["order_time"]
).dt.total_seconds() / 60

# 检查时间逻辑
stages = [
    "picking_minutes",
    "packing_minutes",
    "waiting_minutes"
]

if (
    (df[stages] < 0).any().any()
    or (df["deadline"] < df["order_time"]).any()
    or (df["total_minutes"] != df[stages].sum(axis=1)).any()
):
    raise ValueError("订单作业时间存在逻辑错误")

# 判断订单是否超时
df["is_late"] = df["actual_time"] > df["deadline"]

# 提取订单日期
df["date"] = df["order_time"].dt.normalize()

# 将前7天设为基准期，后3天设为观察期
cutoff = df["date"].min() + pd.Timedelta(days=7)

df["period"] = "baseline"
df.loc[df["date"] >= cutoff, "period"] = "recent"

# 输出整体运营指标
print("\n========== 整体运营指标 ==========")
print("订单总量：", len(df))
print("超时订单量：", df["is_late"].sum())
print(f'出库及时率：{1 - df["is_late"].mean():.2%}')
print(f'出库超时率：{df["is_late"].mean():.2%}')
print(f'平均处理耗时：{df["total_minutes"].mean():.2f}分钟')

# =====================================
# 3. 多维度运营数据分析
# =====================================

def summarize(keys):
    result = df.groupby(keys, as_index=False).agg(
        orders=("order_id", "count"),
        late_orders=("is_late", "sum"),
        late_rate=("is_late", "mean"),
        avg_total=("total_minutes", "mean"),
        avg_picking=("picking_minutes", "mean"),
        avg_packing=("packing_minutes", "mean"),
        avg_waiting=("waiting_minutes", "mean")
    )

    result["late_rate"] *= 100

    return result


# 分别按班次、库区、日期和时期分析
by_shift = summarize(["shift"])
by_zone = summarize(["zone"])
by_date = summarize(["date"])
by_period = summarize(["period"])

# 组合维度分析
by_shift_period = summarize(["shift", "period"])
by_shift_zone_period = summarize(
    ["shift", "zone", "period"]
)

print("\n========== 各班次运营情况 ==========")
print(by_shift.round(2).to_string(index=False))

print("\n========== 各库区运营情况 ==========")
print(by_zone.round(2).to_string(index=False))

print("\n========== 每日运营情况 ==========")
print(by_date.round(2).to_string(index=False))

print("\n========== 前后期运营对比 ==========")
print(by_period.round(2).to_string(index=False))

# =====================================
# 4. 作业环节异常对比
# =====================================

def compare_periods(table, keys):

    metrics = [
        "avg_picking",
        "avg_packing",
        "avg_waiting"
    ]

    before = table[
        table["period"] == "baseline"
    ][keys + metrics]

    after = table[
        table["period"] == "recent"
    ][keys + metrics]

    result = before.merge(
        after,
        on=keys,
        suffixes=("_before", "_after")
    )

    # 计算各作业环节耗时变化
    for metric in metrics:
        result[metric + "_change"] = (
            result[metric + "_after"]
            - result[metric + "_before"]
        )

    return result


shift_compare = compare_periods(
    by_shift_period, ["shift"]
)

zone_compare = compare_periods(
    by_shift_zone_period, ["shift", "zone"]
)

# 按拣选耗时增量排序
print("\n========== 拣选异常排查 ==========")

print(
    shift_compare.sort_values(
        "avg_picking_change", ascending=False
    )[[
        "shift",
        "avg_picking_before",
        "avg_picking_after",
        "avg_picking_change"
    ]].round(2).to_string(index=False)
)

# 按等待耗时增量排序
print("\n========== 等待异常排查 ==========")

print(
    zone_compare.sort_values(
        "avg_waiting_change", ascending=False
    )[[
        "shift",
        "zone",
        "avg_waiting_before",
        "avg_waiting_after",
        "avg_waiting_change"
    ]].round(2).to_string(index=False)
)

# =====================================
# 5. 导出Excel运营分析报告
# =====================================

output = folder / "warehouse_analysis.xlsx"

with pd.ExcelWriter(output, engine="openpyxl") as writer:

    df.round(2).to_excel(
        writer, sheet_name="订单明细", index=False
    )

    by_shift.round(2).to_excel(
        writer, sheet_name="班次分析", index=False
    )

    by_zone.round(2).to_excel(
        writer, sheet_name="库区分析", index=False
    )

    by_date.round(2).to_excel(
        writer, sheet_name="每日分析", index=False
    )

    by_period.round(2).to_excel(
        writer, sheet_name="前后期分析", index=False
    )

    shift_compare.round(2).to_excel(
        writer, sheet_name="班次环节对比", index=False
    )

    zone_compare.round(2).to_excel(
        writer, sheet_name="班次库区环节对比", index=False
    )

print("\n========== 分析完成 ==========")
print("运营分析报告已成功生成！")
print("保存位置：", output)
