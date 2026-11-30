"""Smoke test: train one job and print the mean answer-token loss before and after.

    python check_single.py          # Qwen3-0.6B if it is in the local cache, else tiny model
    python check_single.py --tiny   # tiny random model on any machine, nothing is downloaded
    python check_single.py --job job.json

The "after" loss is measured on a freshly loaded base plus PeftModel.from_pretrained,
which also checks that the saved adapter loads unchanged.
"""
import argparse
import json
import os
import tempfile

import torch
from peft import PeftModel
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

import trainer
from server import ADAPTER_FILES, validate

# Same layout as the Qwen3 chat template for plain user/assistant turns.
TINY_CHAT_TEMPLATE = (
    "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' }}"
    "{% if m['role'] == 'assistant' %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif %}"
    "{{ m['content'] + '<|im_end|>\\n' }}{% endfor %}"
)


def make_tiny_model(path):
    """Write a random 2-layer Qwen3 and a byte-level tokenizer to path."""
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.add_special_tokens(specials)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<|endoftext|>",
                                        eos_token="<|im_end|>", chat_template=TINY_CHAT_TEMPLATE)
    tokenizer.save_pretrained(path)

    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=16, max_position_embeddings=1024, tie_word_embeddings=True)
    Qwen3ForCausalLM(config).save_pretrained(path)


def demo_job():
    examples = [{"instruction": f"What is {i} plus {i}?", "output": f"The answer is {2 * i}."}
                for i in range(32)]
    return {"tier": "fast",
            "lora": {"r": 8, "alpha": 16, "targets": ["q_proj", "v_proj"]},
            "train": {"lr": 2e-4, "epochs": 2, "batch_size": 8, "max_len": 128, "seed": 42},
            "examples": examples}


def qwen_is_cached():
    from huggingface_hub import snapshot_download
    try:
        path = snapshot_download(trainer.MODEL_ID, local_files_only=True)
    except OSError:
        return False
    return any(name.endswith(".safetensors") for name in os.listdir(path))


def mean_answer_loss(base, model, job):
    examples = trainer.encode_examples(job["examples"], base.tokenizer, job["train"]["max_len"])
    pad_id = base.tokenizer.pad_token_id or 0
    total = 0.0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(examples), trainer.MICRO_BATCH_SIZE):
            micro = examples[i:i + trainer.MICRO_BATCH_SIZE]
            if trainer.count_answer_tokens(micro):
                total += trainer.answer_loss_sum(model, micro, pad_id, base.device).item()
    return total / trainer.count_answer_tokens(examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true", help="use the tiny random model")
    parser.add_argument("--job", help="job JSON file (default: a built-in demo job)")
    parser.add_argument("--out", help="keep the adapter in this directory")
    args = parser.parse_args()

    if args.job:
        with open(args.job, encoding="utf-8") as f:
            job = validate(json.load(f))
    else:
        job = validate(demo_job())

    with tempfile.TemporaryDirectory() as tmp:
        if args.tiny or not qwen_is_cached():
            model_path = os.path.join(tmp, "tiny-model")
            make_tiny_model(model_path)
            print("model: tiny random Qwen3 (the loss values say nothing about quality)")
        else:
            model_path = trainer.MODEL_ID
            print("model:", model_path)
        out_dir = args.out or os.path.join(tmp, "adapter")

        base = trainer.load_base(model_path)
        print("device:", base.device, "| base dtype:", next(base.model.parameters()).dtype)
        print(f"loss before training: {mean_answer_loss(base, base.model, job):.4f}")

        def on_step(done, loss):
            print(f"  step {done}/{job['total_steps']}  loss {loss}")

        trainer.train_one_job(job, out_dir, base=base, on_step=on_step)
        missing = [name for name in ADAPTER_FILES if not os.path.isfile(os.path.join(out_dir, name))]
        assert not missing, f"adapter files missing: {missing}"

        fresh = trainer.load_base(model_path)
        adapted = PeftModel.from_pretrained(fresh.model, out_dir)
        print(f"mean answer-token loss after training: {mean_answer_loss(fresh, adapted, job):.4f}")


if __name__ == "__main__":
    main()
