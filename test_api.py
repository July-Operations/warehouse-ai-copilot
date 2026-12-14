
from openai import OpenAI
from getpass import getpass

# 1. 安全输入API密钥
api_key = getpass("请输入DeepSeek API Key：")

# 2. 创建API客户端
client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com",
    timeout=120,
    max_retries=0
)

# 3. 调用DeepSeek大语言模型
response = client.chat.completions.create(
    model="deepseek-flash",
    messages=[
        {
            "role": "system",
            "content": "你是一名仓储物流运营专家。"
        },
        {
            "role": "user",
            "content": "请用一句话解释仓储出库及时率。"
        }
    ],
    extra_body={
        "thinking": {"type": "disabled"}
    },
    max_tokens=300
)

# 4. 输出模型回答
answer = response.choices[0].message.content

if not answer:
    raise ValueError("模型未返回有效回答")

print("\nDeepSeek回答：")
print(answer)

# 5. 输出Token消耗
if response.usage:
    print("\n输入Token：", response.usage.prompt_tokens)
    print("输出Token：", response.usage.completion_tokens)
    print("总Token：", response.usage.total_tokens)

print("\nAPI连接测试成功！")
