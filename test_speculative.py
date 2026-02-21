import mlx.core as mx
from mlx_lm import load, generate
from pathlib import Path
import time

# ==========================================
# 1. Load Models
# ==========================================
# [Check your paths]
base_path = Path("/Users/a0000/Documents/mlxModel")
target_path = base_path / "Llama-3.1-8B"
draft_path = base_path / "Llama-3.2-1B"

print(f"[Smart Router System] Initializing...")
print("  - Loading Expert (8B)...")
expert_model, tokenizer = load(str(target_path))
print("  - Loading Router/Drafter (1B)...")
router_model, _ = load(str(draft_path))
print("Engine Ready!\n")


# ==========================================
# 2. Smart Router (Few-Shot Prompting)
# ==========================================
def route_request(prompt):
    # Use 1B model with few-shot examples to set criteria
    router_prompt = f"""
    Classify the following User Prompt into 'SIMPLE' or 'COMPLEX'.

    [Rules]
    - SIMPLE: Greetings, short jokes, simple questions.
    - COMPLEX: Coding, programming, math, reasoning, long explanations, summarization.

    [Examples]
    User: "Hello" -> SIMPLE
    User: "Tell me a joke" -> SIMPLE
    User: "Write a Python script" -> COMPLEX
    User: "Explain Quantum Physics" -> COMPLEX
    User: "Calculate 24 * 522" -> COMPLEX

    [Task]
    User: "{prompt}"
    Category:"""

    # Judgment by 1B model
    decision = generate(
        router_model,
        tokenizer,
        prompt=router_prompt,
        max_tokens=5,
        verbose=False
    ).strip().upper()

    # Safety net: Force COMPLEX if coding-related keywords are present (Hybrid approach)
    # Even if 1B makes a mistake, these keywords will catch it.
    keywords = ["코드", "code", "python", "script", "짜줘", "만들어", "함수"]
    if any(k in prompt for k in keywords):
        return "COMPLEX"

    if "COMPLEX" in decision:
        return "COMPLEX"
    else:
        return "SIMPLE"


# ==========================================
# 3. Main Execution Function (TPS added)
# ==========================================
def chat_system(user_input):
    print("-" * 60)
    print(f"User: {user_input}")

    # [Step 1] Routing
    intent = route_request(user_input)
    print(f"Router(1B) Decision: Entering [{intent}] mode.")

    start_time = time.time()

    # [Step 2] Branching execution
    if intent == "SIMPLE":
        # Execute 1B only
        mode_name = "Fast Mode (1B Only)"
        formatted_prompt = tokenizer.apply_chat_template([{"role": "user", "content": user_input}], tokenize=False,
                                                         add_generation_prompt=True)
        response = generate(router_model, tokenizer, prompt=formatted_prompt, max_tokens=256, verbose=False)

    else:  # COMPLEX
        # 8B + 1B Speculative Decoding
        mode_name = "Expert Mode (8B + 1B Speculative)"
        formatted_prompt = tokenizer.apply_chat_template([{"role": "user", "content": user_input}], tokenize=False,
                                                         add_generation_prompt=True)
        response = generate(
            expert_model,
            tokenizer,
            prompt=formatted_prompt,
            draft_model=router_model,
            max_tokens=1024,
            verbose=False
        )

    end_time = time.time()
    duration = end_time - start_time

    # [Step 3] Calculate TPS
    # Note: Depending on mlx_lm version, response might be a string or object.
    # Assuming string based on your previous fix.
    if hasattr(response, 'text'):
        text_response = response.text
    else:
        text_response = response

    output_tokens = len(tokenizer.encode(text_response))
    tps = output_tokens / duration

    print(f"Answer:\n{text_response.strip()[:200]} ... (truncated)")
    print("-" * 60)
    print(f"Statistics Summary")
    print(f"  - Execution Mode  : {mode_name}")
    print(f"  - Elapsed Time    : {duration:.2f}s")
    print(f"  - Generated Tokens: {output_tokens} tokens")
    print(f"  - Processing Speed: {tps:.2f} tokens/sec")
    print("=" * 60 + "\n")


# ==========================================
# 4. Test Cases
# ==========================================

# Case A: Very simple greeting
chat_system("안녕? 좋은 아침이야.")

# Case B: Moderately difficult coding (Should be handled by 8B)
chat_system("파이썬으로 주식 데이터를 크롤링해서 그래프를 그리는 코드 짜줘.")

# Case C: Very difficult logic/math (8B required)
chat_system("피보나치 수열을 구하는 파이썬 코드를 작성하되, 재귀함수와 동적계획법 두 가지 방식으로 구현하고 시간복잡도를 비교해서 설명해줘.")