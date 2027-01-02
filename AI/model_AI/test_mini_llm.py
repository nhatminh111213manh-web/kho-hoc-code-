from pathlib import Path

import torch

from AI.model_AI.mini_llm import (
    CharacterTokenizer,
    MiniLLM,
    generate,
    load_jsonl,
    load_checkpoint,
    make_demo_examples,
    parse_response,
    save_checkpoint,
)


def test_jsonl_examples_encode_separate_reasoning_and_answer():
    examples = load_jsonl(
        Path(__file__).resolve().parents[1] / "data/mini_llm_examples.jsonl"
    )
    tokenizer = CharacterTokenizer(examples)
    encoded = tokenizer.encode_example(examples[0])

    assert len(examples) == 8
    assert tokenizer.token_to_id["<think>"] in encoded
    assert tokenizer.token_to_id["<answer>"] in encoded
    assert tokenizer.token_to_id["</answer>"] in encoded


def test_parse_response_extracts_reasoning_and_answer_independently():
    result = parse_response(
        "<think>Check the sum.</think><answer>42</answer>"
    )

    assert result == {"reasoning": "Check the sum.", "answer": "42"}


def test_mini_llm_forward_returns_next_token_logits():
    examples = make_demo_examples()[:4]
    tokenizer = CharacterTokenizer(examples)
    model = MiniLLM(len(tokenizer.tokens), tokenizer.pad_id)
    input_ids = torch.tensor([tokenizer.encode_example(examples[0])[:-1]])

    logits = model(input_ids)

    assert logits.shape == (1, input_ids.shape[1], len(tokenizer.tokens))


def test_generation_returns_split_fields():
    examples = make_demo_examples()[:4]
    tokenizer = CharacterTokenizer(examples)
    model = MiniLLM(len(tokenizer.tokens), tokenizer.pad_id)

    result = generate(
        model,
        tokenizer,
        examples[0].question,
        max_new_tokens=4,
        device=torch.device("cpu"),
    )

    assert set(result) == {"reasoning", "answer"}


def test_generation_parses_reasoning_that_started_in_the_prompt():
    example = make_demo_examples()[23]
    tokenizer = CharacterTokenizer([example])
    prompt_length = len(tokenizer.encode_prompt(example.question))
    continuation = tokenizer.encode_text(
        f"{example.reasoning}</think><answer>{example.answer}</answer>"
    )

    class PresetDecoder(torch.nn.Module):
        max_seq_len = 256

        def forward(self, input_ids):
            step = input_ids.shape[1] - prompt_length
            token_id = continuation[step] if step < len(continuation) else tokenizer.eos_id
            logits = torch.full(
                (1, input_ids.shape[1], len(tokenizer.tokens)),
                fill_value=-100.0,
                device=input_ids.device,
            )
            logits[0, -1, token_id] = 100.0
            return logits

    result = generate(
        PresetDecoder(),
        tokenizer,
        example.question,
        max_new_tokens=len(continuation),
        device=torch.device("cpu"),
    )

    assert result == {"reasoning": example.reasoning, "answer": example.answer}


def test_checkpoint_round_trip_preserves_model_and_vocabulary(tmp_path):
    examples = make_demo_examples()[:4]
    tokenizer = CharacterTokenizer(examples)
    model = MiniLLM(len(tokenizer.tokens), tokenizer.pad_id)
    checkpoint = tmp_path / "mini-llm.pt"

    save_checkpoint(checkpoint, model, tokenizer, seed=7)
    restored, restored_tokenizer = load_checkpoint(checkpoint, torch.device("cpu"))

    assert restored_tokenizer.tokens == tokenizer.tokens
    assert restored.max_seq_len == model.max_seq_len
    assert restored(
        torch.tensor([tokenizer.encode_example(examples[0])[:-1]])
    ).shape[-1] == len(tokenizer.tokens)
