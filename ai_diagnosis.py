
from pathlib import Path
import json
import pandas as pd

# 复用之前已经开发好的数据分析函数
from app import load_orders, summarize

folder = Path(__file__).resolve().parent


# 1. 构建运营数据摘要
def build_summary(df):

    summary = {
        "data_type": "模拟仓储订单数据",
        "total_orders": len(df),
        "late_orders": int(df["is_late"].sum()),
        "late_rate_percent": round(
            df["is_late"].mean() * 100, 2
        ),
        "on_time_rate_percent": round(
            (1 - df["is_late"].mean()) * 100, 2
        ),
        "avg_total_minutes": round(
            df["total_minutes"].mean(), 2
        ),
        "by_period": summarize(
            df, ["period"]
        ).round(2).to_dict("records"),
        "by_shift_period": summarize(
            df, ["shift", "period"]
        ).round(2).to_dict("records"),
        "by_shift_zone_period": summarize(
            df, ["shift", "zone", "period"]
        ).round(2).to_dict("records")
    }

    return summary


# 2. 构建专业提示词
def build_prompt(summary):

    data = json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )

    prompt = f"""
你是一名电商物流仓储运营分析专家，
擅长运营数据分析、异常诊断和流程优化。

【业务背景】

仓库采用A、B、C三个班次，
设有多个库区。

订单总处理耗时由拣选、打包、
等待三个环节构成。

Baseline表示基准期，
Recent表示观察期。

late_rate表示超时率，单位为百分比。
各avg指标的单位均为分钟。

以下为个人项目生成的模拟数据，
不是真实企业运营数据。

【运营数据】

{data}

【分析任务】

1. 总结整体仓储运营情况。
2. 对比基准期和观察期的运营指标。
3. 识别异常班次、库区及作业环节。
4. 根据数据证据确定排查优先级。
5. 提出可能原因及相应的验证方法。
6. 制定短期应急改善措施。
7. 提出长期流程优化建议。
8. 设置后续监控指标。

【约束条件】

1. 不得编造未提供的数据。
2. 不得将原因假设表述为已确认事实。
3. 每项异常结论必须提供数据依据。
4. 注意不同分组的订单样本量。
5. 区分百分比与百分点。
6. 不得虚构改善后的实际收益。
7. 数据不足时明确说明。
8. 改善措施需要兼顾效率、质量和安全。

【输出格式】

请使用中文和Markdown格式输出：

# 仓储运营智能诊断报告

## 一、整体运营概况
## 二、核心异常及数据证据
## 三、潜在原因与验证方法
## 四、短期应急措施
## 五、长期流程优化方案
## 六、改善效果监控指标
## 七、数据局限与人工复核事项
"""

    return prompt


# 3. 测试运行
if __name__ == "__main__":

    df = load_orders(
        folder / "warehouse_orders.csv"
    )

    summary = build_summary(df)
    prompt = build_prompt(summary)

    # 保存结构化运营数据
    (folder / "operations_summary.json").write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    # 保存完整提示词
    (folder / "ai_prompt.txt").write_text(
        prompt,
        encoding="utf-8"
    )

    print("运营数据摘要生成成功！")
    print("AI诊断提示词生成成功！")
    print("文件保存位置：", folder)
