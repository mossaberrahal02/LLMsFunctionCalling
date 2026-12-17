"""Pipeline demo (from Step 1): walk through one generation step.

Prompt -> Tokenization -> Input IDs -> LLM -> Logits -> Next token.
Run it with: uv run python scripts/pipeline_demo.py
"""

from llm_sdk import Small_LLM_Model


def main() -> None:
    """Load the model and show each stage of one generation step."""
    print("Loading model (first run downloads ~1.2 GB)...")
    model = Small_LLM_Model()

    prompt = "The capital of Morocco is"
    print(f"\n1. Prompt:     {prompt!r}")

    ids: list[int] = model.encode(prompt)[0].tolist()
    print(f"2. Input IDs:  {ids}")
    print(f"   Tokens:     {[model.decode([i]) for i in ids]}")

    logits = model.get_logits_from_input_ids(ids)
    print(f"3. Logits:     {len(logits)} scores (one per vocab token)")

    top = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)
    print("4. Top 5 candidates for the next token:")
    for tok_id in top[:5]:
        print(f"     id={tok_id:<7} score={logits[tok_id]:6.2f} "
              f"text={model.decode([tok_id])!r}")

    # Greedy loop: pick the best token, append it, repeat.
    for _ in range(8):
        logits = model.get_logits_from_input_ids(ids)
        ids.append(max(range(len(logits)), key=lambda i: logits[i]))
    print(f"\n5. After 8 greedy steps: {model.decode(ids)!r}")


if __name__ == "__main__":
    main()
