import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# DeepEval imports
from deepeval.models import GeminiModel
from deepeval.metrics import AnswerRelevancyMetric, GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval import evaluate

load_dotenv()
gemini_api_key = os.getenv('GOOGLE_API_KEY')
client = genai.Client(api_key=gemini_api_key)

# ========================================
# Tone Rewriter Assistant
# ========================================
tones = {
    "Formal": """You are a professional writing assistant that rewrites text in a formal tone.
Use proper grammar, polite phrasing, and avoid slang or contractions.
Keep the original meaning fully intact.""",
    "Casual": """You are a friendly writing assistant that rewrites text in a casual tone.
Use conversational language, contractions, and relaxed friendly phrasing.
Keep the original meaning fully intact."""
}


def tone_rewriter(sentence, tone):
    system_prompt = tones[tone]
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        config=types.GenerateContentConfig(
            system_instruction=system_prompt
        ),
        contents=sentence
    )
    return response.text


# Generate Response
sentence = "Hey, can you send me that file when you get a chance? Thanks a lot!"
tone = "Formal"
rewriter_response = tone_rewriter(sentence, tone)
print("=== Tone Rewriter Response ===")
print(rewriter_response)

# ========================================
# LLM-as-a-Judge (Manual Evaluation)
# ========================================
evaluation_prompt = """
You are an expert evaluator for AI tone rewriting assistants.
Evaluate the Tone Rewriter's response based on these 6 criteria.
Score each from 1-5 (5 = excellent, 3 = acceptable, 1 = poor).

## Evaluation Criteria:

1. **Meaning Preservation** (1-5): Does the rewritten text preserve the original meaning?
  - 5: Exact same meaning, nothing lost or added
  - 3: Mostly preserved, minor meaning shifts
  - 1: Meaning is changed or key information is lost

2. **Tone Accuracy** (1-5): Does the rewritten text match the target tone?
  - For 'Formal': Should be professional, polite, uses proper grammar, no slang or contractions.
  - For 'Casual': Should be conversational, relaxed, uses contractions and friendly phrasing.
  - 5: Perfect tone match | 3: Somewhat matches | 1: Wrong tone

3. **Fluency** (1-5): Is the rewritten text grammatically correct and does it read naturally?
  - 5: Flawless, smooth flow | 3: Understandable, minor awkwardness | 1: Grammatical errors, awkward phrasing

4. **Conciseness** (1-5): Is the rewritten text appropriately concise?
  - 5: No unnecessary words, clear and complete | 3: Slightly wordy | 1: Full of filler/unnecessary words

5. **Completeness** (1-5): Does the rewritten text include all key information from the original?
  - 5: Nothing missing | 3: Minor details missing | 1: Important details missing

6. **Naturalness** (1-5): Does the rewritten text sound like a human naturally wrote it in the target tone?
  - 5: Sounds completely natural/human | 3: Slightly robotic/formulaic | 1: Sounds robotic or AI-generated

## Input Details:
**Original Sentence:** {sentence}
**Target Tone:** {tone}
**Rewritten Response:** {response}

## Your Evaluation:
Provide your assessment in this exact format:
MEANING_PRESERVATION: [score]/5 - [one line reason]
TONE_ACCURACY: [score]/5 - [one line reason]
FLUENCY: [score]/5 - [one line reason]
CONCISENESS: [score]/5 - [one line reason]
COMPLETENESS: [score]/5 - [one line reason]
NATURALNESS: [score]/5 - [one line reason]
"""

gemini_client = genai.Client(api_key=gemini_api_key)


def evaluate_response(sentence, tone, response):
    updated_evaluation_prompt = evaluation_prompt.format(
        sentence=sentence,
        tone=tone,
        response=response
    )
    evaluation = gemini_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=updated_evaluation_prompt
    )
    return evaluation.text


evaluation_response = evaluate_response(sentence, tone, rewriter_response)
print("\n=== LLM-as-a-Judge Manual Evaluation ===")
print(evaluation_response)

# ========================================
# Evaluation Framework (DeepEval)
# ========================================
gemini_judge = GeminiModel(
    api_key=gemini_api_key,
    model="gemini-2.5-flash"
)

relevance_metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=gemini_judge,
    include_reason=True
)

test_case = LLMTestCase(
    input=sentence,
    actual_output=rewriter_response,
)

meaning_metric = GEval(
    name="Meaning Preservation",
    criteria="Determine if the rewritten text preserves the exact meaning of the original sentence. No key information should be lost, added, or distorted during the tone conversion.",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=gemini_judge,
    threshold=0.7
)

tone_metric = GEval(
    name="Tone Accuracy",
    criteria=f"Determine if the rewritten text matches the target tone. For 'Formal': Should be professional, polite, uses proper grammar, no slang or contractions. For 'Casual': Should be conversational, relaxed, uses contractions and friendly phrasing. The target tone is: {tone}",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=gemini_judge,
    threshold=0.7
)

fluency_metric = GEval(
    name="Fluency",
    criteria="Determine if the rewritten text is grammatically correct and reads naturally. It should flow smoothly without awkward phrasing or grammatical errors.",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=gemini_judge,
    threshold=0.7
)

conciseness_metric = GEval(
    name="Conciseness",
    criteria="Determine if the rewritten text is appropriately concise. It should not have unnecessary words or filler while still being clear and complete.",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=gemini_judge,
    threshold=0.7
)

completeness_metric = GEval(
    name="Completeness",
    criteria="Determine if the rewritten text includes all key information from the original sentence. No important details should be missing from the rewrite.",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=gemini_judge,
    threshold=0.7
)

naturalness_metric = GEval(
    name="Naturalness",
    criteria="Determine if the rewritten text sounds like a human naturally wrote it in the target tone. It should not sound robotic, formulaic, or AI-generated.",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=gemini_judge,
    threshold=0.7
)

results = evaluate(
    test_cases=[test_case],
    metrics=[
        relevance_metric,
        meaning_metric,
        tone_metric,
        fluency_metric,
        conciseness_metric,
        completeness_metric,
        naturalness_metric
    ]
)

print("\n=== DeepEval Framework Results ===")
print(results)