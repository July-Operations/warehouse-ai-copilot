
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

# 1. 固定随机种子，保证实验可以复现
rng = random.Random(42)

# 2. 设置基本业务参数
start_date = datetime(2026, 11, 1)
zones = ["Z01", "Z02", "Z03"]

# 班次名称、开始小时、每日订单数量
shifts = [
    ("A", 8, 40),
    ("B", 16, 35),
    ("C", 0, 25)
]

orders = []

# 3. 生成连续10天的订单数据
for day in range(10):
    for shift, start_hour, count in shifts:
        for _ in range(count):

            zone = rng.choice(zones)
            sku_count = rng.randint(1, 8)

            # 随机生成班次内的接单时间
            order_time = start_date + timedelta(
                days=day,
                hours=start_hour,
                minutes=rng.randint(0, 479)
            )

            # 正常情况下的作业耗时
            picking = rng.randint(12, 22) + 3 * sku_count
            packing = rng.randint(5, 10) + sku_count // 2
            waiting = rng.randint(3, 15)

            # 异常场景一：第8-10天B班次拣选异常
            if day >= 7 and shift == "B":
                picking += rng.randint(25, 40)

            # 异常场景二：第8-10天C班次Z02等待异常
            if day >= 7 and shift == "C" and zone == "Z02":
                waiting += rng.randint(30, 45)

            # 计算承诺出库时间
            deadline = order_time + timedelta(minutes=65)

            # 计算实际出库时间
            total_minutes = picking + packing + waiting

            actual_time = order_time + timedelta(
                minutes=total_minutes
            )

            # 保存单条订单信息
            orders.append({
                "order_id": f"ORD{len(orders) + 1:04d}",
                "warehouse": "W01",
                "zone": zone,
                "shift": shift,
                "sku_count": sku_count,
                "order_time": order_time,
                "picking_minutes": picking,
                "packing_minutes": packing,
                "waiting_minutes": waiting,
                "deadline": deadline,
                "actual_time": actual_time,
                "status": "completed"
            })

# 4. 将数据保存为CSV文件
output_path = Path(__file__).resolve().parent / "warehouse_orders.csv"

with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=orders[0].keys()
    )
    writer.writeheader()
    writer.writerows(orders)

# 5. 输出运行结果
print("仓储订单数据生成成功！")
print(f"订单总数量：{len(orders)}")
print(f"文件保存位置：{output_path}")
