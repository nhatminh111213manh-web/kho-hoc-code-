from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

AI_ROOT = Path(__file__).resolve().parent
SPECIAL_TOKENS = (
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<user>",
    "</user>",
    "<think>",
    "</think>",
    "<answer>",
    "</answer>",
)
SPECIAL_TOKEN_PATTERN = re.compile(
    "(" + "|".join(re.escape(token) for token in sorted(SPECIAL_TOKENS, key=len, reverse=True)) + ")"
)


@dataclass(frozen=True)
class Example:
    question: str
    reasoning: str
    answer: str


def load_jsonl(path: Path) -> list[Example]:
    examples: list[Example] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record: Any = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL lỗi tại dòng {line_number}: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Dòng {line_number} phải là một JSON object.")

            values = [record.get(field) for field in ("question", "reasoning", "answer")]
            if not all(isinstance(value, str) and value.strip() for value in values):
                raise ValueError(
                    f"Dòng {line_number} cần question, reasoning, answer là chuỗi không rỗng."
                )
            examples.append(Example(*(value.strip() for value in values)))

    if len(examples) < 4:
        raise ValueError("Cần ít nhất 4 ví dụ để chia train/evaluation.")
    return examples


def make_demo_examples() -> list[Example]:
    """Tạo dữ liệu phép cộng nhỏ để thử quy trình end-to-end."""
    examples = []
    for left, right in product(range(10), repeat=2):
        total = left + right
        examples.append(
            Example(
                question=f"What is {left} plus {right}?",
                reasoning=f"{left} plus {right} equals {total}.",
                answer=str(total),
            )
        )
    return examples


class CharacterTokenizer:
    def __init__(self, examples: list[Example]):
        characters = sorted(
            {
                character
                for example in examples
                for text in (example.question, example.reasoning, example.answer)
                for character in text
            }
        )
        self.tokens = [*SPECIAL_TOKENS, *characters]
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}
        self.id_to_token = self.tokens
        self.pad_id = self.token_to_id["<pad>"]
        self.unk_id = self.token_to_id["<unk>"]
        self.eos_id = self.token_to_id["<eos>"]

    def encode_text(self, text: str) -> list[int]:
        token_ids: list[int] = []
        for part in SPECIAL_TOKEN_PATTERN.split(text):
            if not part:
                continue
            if part in self.token_to_id and part in SPECIAL_TOKENS:
                token_ids.append(self.token_to_id[part])
            else:
                token_ids.extend(self.token_to_id.get(char, self.unk_id) for char in part)
        return token_ids

    def encode_example(self, example: Example) -> list[int]:
        text = (
            f"<bos><user>{example.question}</user>"
            f"<think>{example.reasoning}</think>"
            f"<answer>{example.answer}</answer><eos>"
        )
        return self.encode_text(text)

    def encode_prompt(self, question: str) -> list[int]:
        return self.encode_text(f"<bos><user>{question}</user><think>")

    def decode_continuation(self, token_ids: list[int]) -> str:
        pieces: list[str] = []
        for token_id in token_ids:
            token = self.id_to_token[token_id]
            if token == "<eos>":
                break
            if token not in {"<pad>", "<bos>", "<unk>", "<user>", "</user>"}:
                pieces.append("�" if token == "<unk>" else token)
        return "".join(pieces)


def parse_response(text: str) -> dict[str, str]:
    """Tách các đoạn được sinh; reasoning ở đây là văn bản mô hình tạo ra."""
    reasoning_match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    answer_match = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL)
    return {
        "reasoning": reasoning_match.group(1).strip() if reasoning_match else "",
        "answer": answer_match.group(1).strip() if answer_match else "",
    }


class MiniLLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        max_seq_len: int = 256,
    ):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model phải chia hết cho n_heads.")
        self.pad_id = pad_id
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_embedding.weight[pad_id].zero_()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.output_norm = nn.LayerNorm(d_model)
        self.language_head = nn.Linear(d_model, vocab_size, bias=False)
        self.language_head.weight = self.token_embedding.weight

    def forward(self, input_ids: Tensor) -> Tensor:
        _, sequence_length = input_ids.shape
        if sequence_length > self.max_seq_len:
            raise ValueError(
                f"Chuỗi dài {sequence_length} token vượt giới hạn {self.max_seq_len}."
            )
        positions = torch.arange(sequence_length, device=input_ids.device).unsqueeze(0)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=input_ids.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )
        hidden = self.transformer(
            hidden,
            mask=causal_mask,
            src_key_padding_mask=input_ids.eq(self.pad_id),
        )
        return self.language_head(self.output_norm(hidden))


def split_examples(
    examples: list[Example],
    seed: int,
    eval_fraction: float = 0.15,
) -> tuple[list[Example], list[Example]]:
    shuffled = examples.copy()
    random.Random(seed).shuffle(shuffled)
    eval_count = max(1, round(len(shuffled) * eval_fraction))
    return shuffled[eval_count:], shuffled[:eval_count]


def make_batch(
    examples: list[Example],
    tokenizer: CharacterTokenizer,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    encoded = [torch.tensor(tokenizer.encode_example(item), dtype=torch.long) for item in examples]
    inputs = pad_sequence(
        [sequence[:-1] for sequence in encoded],
        batch_first=True,
        padding_value=tokenizer.pad_id,
    )
    targets = pad_sequence(
        [sequence[1:] for sequence in encoded],
        batch_first=True,
        padding_value=tokenizer.pad_id,
    )
    return inputs.to(device), targets.to(device)


def train_model(
    examples: list[Example],
    tokenizer: CharacterTokenizer,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> MiniLLM:
    torch.manual_seed(seed)
    model = MiniLLM(len(tokenizer.tokens), tokenizer.pad_id).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(examples)).tolist()
        total_loss = 0.0
        batches = 0
        for start in range(0, len(order), batch_size):
            batch = [examples[index] for index in order[start : start + batch_size]]
            input_ids, targets = make_batch(batch, tokenizer, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.detach().item())
            batches += 1

        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            print(f"Epoch {epoch:>4}/{epochs} | loss={total_loss / batches:.4f}")
    return model


@torch.inference_mode()
def generate(
    model: MiniLLM,
    tokenizer: CharacterTokenizer,
    question: str,
    max_new_tokens: int,
    device: torch.device,
) -> dict[str, str]:
    model.eval()
    generated = tokenizer.encode_prompt(question)
    token_tensor = torch.tensor([generated], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        context = token_tensor[:, -model.max_seq_len :]
        next_logits = model(context)[:, -1, :]
        next_id = int(torch.argmax(next_logits, dim=-1).item())
        token_tensor = torch.cat(
            [token_tensor, torch.tensor([[next_id]], dtype=torch.long, device=device)],
            dim=1,
        )
        if next_id in {tokenizer.eos_id, tokenizer.token_to_id["</answer>"]}:
            break

    generated_text = tokenizer.decode_continuation(token_tensor[0].tolist())
    return parse_response(generated_text)


def evaluate(
    model: MiniLLM,
    tokenizer: CharacterTokenizer,
    examples: list[Example],
    max_new_tokens: int,
    device: torch.device,
    limit: int,
) -> float:
    selected = examples[:limit]
    correct = 0
    for example in selected:
        result = generate(
            model,
            tokenizer,
            example.question,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        correct += result["answer"] == example.answer
    accuracy = correct / len(selected)
    print(f"Exact-match answer trên holdout: {correct}/{len(selected)} ({accuracy:.1%})")
    return accuracy


def save_checkpoint(
    path: Path,
    model: MiniLLM,
    tokenizer: CharacterTokenizer,
    seed: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "tokens": tokenizer.tokens,
            "model_config": {
                "vocab_size": len(tokenizer.tokens),
                "pad_id": tokenizer.pad_id,
                "d_model": model.token_embedding.embedding_dim,
                "n_heads": model.transformer.layers[0].self_attn.num_heads,
                "n_layers": len(model.transformer.layers),
                "max_seq_len": model.max_seq_len,
            },
            "seed": seed,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> tuple[MiniLLM, CharacterTokenizer]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    tokenizer = CharacterTokenizer.__new__(CharacterTokenizer)
    tokenizer.tokens = checkpoint["tokens"]
    tokenizer.token_to_id = {token: index for index, token in enumerate(tokenizer.tokens)}
    tokenizer.id_to_token = tokenizer.tokens
    tokenizer.pad_id = tokenizer.token_to_id["<pad>"]
    tokenizer.unk_id = tokenizer.token_to_id["<unk>"]
    tokenizer.eos_id = tokenizer.token_to_id["<eos>"]

    model = MiniLLM(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện và thử một MiniLLM decoder có thẻ <think>/<answer>."
    )
    parser.add_argument("--data", type=Path, help="JSONL gồm question, reasoning, answer.")
    parser.add_argument("--question", help="Câu hỏi cần sinh lời giải và câu trả lời.")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=AI_ROOT / "artifacts" / "mini_llm.pt",
    )
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.eval_samples < 1:
        parser.error("--epochs, --batch-size và --eval-samples phải từ 1 trở lên.")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens phải từ 1 trở lên.")
    return args


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    examples = load_jsonl(args.data) if args.data else make_demo_examples()
    train_examples, eval_examples = split_examples(examples, args.seed)
    tokenizer = CharacterTokenizer(examples)
    print(
        f"Thiết bị: {device} | train={len(train_examples)} | "
        f"holdout={len(eval_examples)} | vocab={len(tokenizer.tokens)}"
    )

    model = train_model(
        train_examples,
        tokenizer,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=device,
    )
    evaluate(
        model,
        tokenizer,
        eval_examples,
        max_new_tokens=args.max_new_tokens,
        device=device,
        limit=args.eval_samples,
    )

    question = args.question or eval_examples[0].question
    result = generate(
        model,
        tokenizer,
        question,
        max_new_tokens=args.max_new_tokens,
        device=device,
    )
    print(f"\nCâu hỏi: {question}")
    print(f"Suy luận được sinh: {result['reasoning'] or '[chưa sinh đủ thẻ suy luận]'}")
    print(f"Câu trả lời: {result['answer'] or '[chưa sinh đủ thẻ câu trả lời]'}")

    if not args.no_save:
        save_checkpoint(args.checkpoint, model, tokenizer, args.seed)
        print(f"Checkpoint: {args.checkpoint}")


if __name__ == "__main__":
    main()
