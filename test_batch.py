import os
import pytest
import pandas as pd
import platform
import logging

# 👇 强制设置日志级别，防止被 deepeval 覆盖
logging.basicConfig(level=logging.WARNING, force=True)

# ==========================================
# 1. 环境与依赖配置
# ==========================================
if platform.system() == "Windows":
    os.environ["DEEPEVAL_FILE_SYSTEM"] = "READ_ONLY"

from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

os.environ["OPENAI_API_KEY"] = os.getenv("DEEPSEEK_API_KEY")
os.environ["OPENAI_BASE_URL"] = "https://api.deepseek.com/v1"
os.environ["OPENAI_MODEL_NAME"] = "deepseek-chat"

from deepeval import assert_test
from deepeval.metrics import GEval, HallucinationMetric
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

# ==========================================
# 2. 读取 Excel
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
excel_path = os.path.join(current_dir, "test_cases.xlsx")
df = pd.read_excel(excel_path)
test_data = df.to_dict(orient="records")


# ==========================================
# 3. 测试函数
# ==========================================
@pytest.mark.parametrize("data", test_data, ids=[str(d["id"]) for d in test_data])
def test_llm_quality(data):
    case_id = data.get("id", "Unknown")
    question = data["question"]

    case_criteria = data.get("criteria")
    if not isinstance(case_criteria, str) or not case_criteria.strip():
        case_criteria = "请判断回答是否直接、切题，并用中文给出评分理由。"

    dynamic_metric = GEval(
        name="动态业务裁判",
        criteria=case_criteria,
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.7
    )

    context_text = data.get("context")
    if not isinstance(context_text, str) or not context_text.strip():
        context_text = None

    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": question}],
        temperature=0.1
    )
    real_answer = response.choices[0].message.content

    if context_text:
        test_case = LLMTestCase(input=question, actual_output=real_answer, context=[context_text])
    else:
        test_case = LLMTestCase(input=question, actual_output=real_answer)

    metrics_to_run = [dynamic_metric]
    if context_text:
        metrics_to_run.append(HallucinationMetric(threshold=0.5))

    for metric in metrics_to_run:
        metric.measure(test_case)

    # 👇 关键修改：把 info 换成 warning，这级别它绝对拦不住！
    logging.warning(f"\n--- 测试用例 [{case_id}] ---")
    logging.warning(f"【用户提问】: {question}")
    logging.warning(f"【模型回答】: {real_answer}")
    for metric in metrics_to_run:
        logging.warning(f"[裁判打分] 指标: {metric.name} | 得分: {metric.score}")
        logging.warning(f"[裁判理由] {metric.reason}")
    logging.warning("=========================================\n")

    assert_test(test_case, metrics_to_run)