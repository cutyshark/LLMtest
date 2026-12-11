import os
import pytest
import pandas as pd

# ==========================================
# 1. 环境与依赖配置 (必须在导入其他包之前)
# ==========================================
# 禁用 Windows 缓存 Bug
os.environ["DEEPEVAL_FILE_SYSTEM"] = "READ_ONLY"

from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

# 配置 DeepSeek 作为被测模型
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

# 配置 DeepSeek 作为裁判模型 (注意 base_url 必须带 /v1)
os.environ["OPENAI_API_KEY"] = os.getenv("DEEPSEEK_API_KEY")
os.environ["OPENAI_BASE_URL"] = "https://api.deepseek.com/v1"
os.environ["OPENAI_MODEL_NAME"] = "deepseek-chat"

# 导入 DeepEval 相关模块
from deepeval import assert_test
from deepeval.metrics import GEval, HallucinationMetric
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

# ==========================================
# 2. 读取并清洗 Excel 数据
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
excel_path = os.path.join(current_dir, "test_cases.xlsx")

# 读取 Excel，转换为字典列表
df = pd.read_excel(excel_path)
test_data = df.to_dict(orient="records")


# ==========================================
# 3. 批量执行测试
# ==========================================
@pytest.mark.parametrize("data", test_data, ids=[str(d["id"]) for d in test_data])
def test_qa_batch_chinese(data):
    question = data["question"]

    # --- A. 处理动态评判标准 (criteria) ---
    case_criteria = data.get("criteria")
    # 如果 Excel 里没填、是 NaN、或者空字符串，就使用兜底标准
    if not isinstance(case_criteria, str) or not case_criteria.strip():
        case_criteria = "请判断回答是否直接、切题，并用中文给出评分理由。"

    dynamic_metric = GEval(
        name="动态业务裁判",
        criteria=case_criteria,
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.7
    )

    # --- B. 处理引用来源 (context) ---
    context_text = data.get("context")
    # 如果没填，设为 None
    if not isinstance(context_text, str) or not context_text.strip():
        context_text = None

    # --- C. 调用被测模型获取真实回答 ---
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": question}],
        temperature=0.1
    )
    real_answer = response.choices[0].message.content

    # --- D. 构造测试用例 ---
    if context_text:
        # 如果有引用来源，一起塞进去
        test_case = LLMTestCase(
            input=question,
            actual_output=real_answer,
            context=[context_text]
        )
    else:
        test_case = LLMTestCase(
            input=question,
            actual_output=real_answer
        )

    # --- E. 组装裁判并执行断言 ---
    metrics_to_run = [dynamic_metric]

    # 如果 Excel 提供了引用来源，就启用幻觉检测
    if context_text:
        metrics_to_run.append(HallucinationMetric(threshold=0.5))

        # 执行测试，只要有一个指标不达标，就会 FAILED
    assert_test(test_case, metrics_to_run)