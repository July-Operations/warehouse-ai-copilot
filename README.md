# Warehouse Copilot · AI 智能仓储运营工作台

基于 Python、Pandas、Plotly、Streamlit 与 DeepSeek API 的仓储运营辅助诊断个人项目（AI 辅助开发）。

## 项目功能

- 使用 1,000 条模拟仓储订单计算出库及时率、超时率、平均耗时与作业指标。
- 按日期、班次、库区及环节分析，提供动态筛选、对照趋势、规则预警及明细导出。
- Python 确定性计算和规则筛查，JSON / Prompt 提供结构化证据，DeepSeek 辅助解释、提出待验证原因及改善建议。
- V1.3 采用紧凑的运营工作台布局；核心规则沿用 V1.1。

## 结果与验证边界

模拟订单共 1,000 条，出库及时率 85%，超时 150 单。
前后期超时率由 3.86% 增至 41%，定位 B 班次拣选耗时和 C 班次 Z02 等待耗时两处预设异常。
A 班次 400 单正常场景复测中，异常类标签由 4 项降至 0 项，排序错误得到纠正；B 与 C/Z02 的回归报告仍能识别预设异常。
这是同一组模拟数据上的版本对比，不代表普遍准确率、误报率或真实企业运营收益。
演示阈值并非行业标准，报告需要人工复核。V1.1 全仓库已验证 Python 规则，未获得该版本全仓库实际 AI 报告。

## 快速体验

公开版 (`app.py`) 动态计算指标、预警与提示词，并展示历史 DeepSeek 实测报告，不发起付费 API 请求，不接收外部上传或密钥。
本地完整版 (`app_local.py`) 保留上传与实时 DeepSeek 调用功能，请勿把它作为公开部署入口。

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

本地实时 API 版：
```bash
python -m streamlit run app_local.py
```

密钥通过密码输入框或本地环境变量提供，不要写进代码、提交仓库或公开分享。

## 部署

将本目录内容上传 GitHub 仓库，使用 Streamlit Community Cloud 选择该仓库、实际分支及入口 `app.py`。
建议 Python 3.12；无需配置 Secrets。
部署成功后可从 Streamlit 获取公开演示网址。

## 文件说明

| 文件 | 作用 |
|---|---|
| app.py | 公网安全演示入口 |
| app_local.py | 本地完整实时 API 功能 |
| warehouse_orders.csv | 模拟订单数据 |
| demo_reports.json | 四份历史实测报告，标注测试版本与范围 |
| requirements.txt | Python 依赖 |
| .streamlit/config.toml | 主题与运行配置 |
| .gitignore | 防止意外提交本地密钥和缓存 |

所有报告仅供学习与演示，不代表真实企业数据或项目部署成果。
