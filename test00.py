import os
from dotenv import load_dotenv, find_dotenv
from openai import OpenAI
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

# 1. 加载环境变量
load_dotenv(find_dotenv())

# 2. 配置被测模型（DeepSeek）
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

# 3. 配置裁判模型（也让 DeepSeek 来当裁判）
os.environ["OPENAI_API_KEY"] = os.getenv("DEEPSEEK_API_KEY")
os.environ["OPENAI_BASE_URL"] = "https://api.deepseek.com/v1"
os.environ["OPENAI_MODEL_NAME"] = "deepseek-chat"


# 4. 编写测试用例（以 pytest 格式）
def test_refund_question():
    question = "退货需要保留发票吗？"

    # 动态调取模型的真实回答
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": question}],
        temperature=0.1
    )
    real_answer = response.choices[0].message.content

    print(f"\n--- 模型回答 ---\n{real_answer}\n")

    # 用 DeepEval 进行质检
    test_case = LLMTestCase(input=question, actual_output=real_answer)

    # 设定相关性阈值为 0.7（满分1.0）
    metric = AnswerRelevancyMetric(threshold=0.7)

    # 断言：如果不达标，测试直接报错
    assert_test(test_case, [metric])