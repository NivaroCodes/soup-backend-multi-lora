"""Trains one LoRA adapter on the frozen base model (brief sections 1.3 and 1.4).

Labels come from soup-cli, so tokenisation and loss masking are the same as the reference.
"""
import random
import threading
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from soup_cli.data.formats import format_to_messages
from soup_cli.data.loss_mask import (NoCausalLossTargetError, build_assistant_only_labels,
                                     ensure_causal_loss_target)
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-0.6B"
IGNORE_INDEX = -100
# A step of batch_size examples is processed in chunks of this size (gradient accumulation).
# It limits memory only: the gradient does not depend on it.
MICRO_BATCH_SIZE = 4
# Most positions that go through the lm_head at once. It limits memory only. With the 151,936
# entries of Qwen3's vocabulary, one position takes about 0.3 MB of fp16 logits plus 0.6 MB for
# each fp32 copy (logits, log-probabilities, gradient). At 256 positions each fp32 tensor is
# about 150 MiB; at 1024 it would be about 600 MiB, and several are alive at once.
LOSS_CHUNK_SIZE = 256
# Backward runs through fp16 layers, where small gradients underflow to zero. The loss is
# multiplied by this factor before backward and the LoRA gradients are divided by it after.
INITIAL_LOSS_SCALE = 1024.0
# Request threads and the training worker share one tokenizer. Hugging Face fast tokenizers
# can raise "Already borrowed" under concurrent use, so, as a precaution, one caller at a time.
TOKENIZER_LOCK = threading.Lock()
# torch.manual_seed and the random LoRA initialisation use process-global generators. One
# worker at a time, so that another job cannot reseed between a job's seed and its weights.
# A base reload holds it too (see server._load_clean_base).
LORA_INIT_LOCK = threading.Lock()


@dataclass
class Base:
    """The frozen base model and its tokenizer. Used by every job of one worker until a job
    fails; the worker then loads a new one from model_path."""
    model: torch.nn.Module
    tokenizer: object
    device: torch.device
    model_path: Optional[str] = None  # set by load_base


def training_devices():
    """One entry per visible CUDA device. Without CUDA: the CPU (smoke test and unit tests)."""
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return [f"cuda:{i}" for i in range(count)] or ["cpu"]


def load_base(model_path=MODEL_ID, device=None):
    """Load from local files only: run.sh downloads the model before the service starts."""
    device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    # fp16 on GPU as the brief requires. CPU is only for the smoke test and uses fp32.
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, local_files_only=True)
    model.requires_grad_(False)
    return Base(model.to(device), tokenizer, device, model_path)


def encode_examples(examples, tokenizer, max_len):
    """Alpaca records -> list of {"input_ids", "labels", "attention_mask"}.

    Raises ValueError, naming the row, if a record cannot be encoded.
    """
    encoded = []
    for i, row in enumerate(examples):
        converted = format_to_messages(row, "alpaca")  # None for a malformed row
        if converted is None:
            raise ValueError(f"examples[{i}]: malformed row")
        try:
            with TOKENIZER_LOCK:
                encoded.append(build_assistant_only_labels(
                    converted["messages"], tokenizer, max_length=max_len))
        except Exception as exc:  # e.g. a non-string "system" field breaks the chat template
            raise ValueError(f"examples[{i}]: cannot be encoded ({type(exc).__name__})") from exc
    return encoded


def check_examples(examples, tokenizer, max_len):
    """Raise ValueError for a dataset that must be rejected when the job is submitted.

    Like soup-cli's SFT data path, every row needs at least one answer token left after
    truncation to max_len.
    """
    encoded = encode_examples(examples, tokenizer, max_len)
    if count_answer_tokens(encoded) == 0:
        raise ValueError("no example has an answer token left within max_len")
    for i, example in enumerate(encoded):
        try:
            ensure_causal_loss_target(example["labels"], max_length=max_len)
        except NoCausalLossTargetError as exc:
            raise ValueError(f"examples[{i}]: no answer token left within max_len") from exc


def step_batches(n_examples, batch_size, epochs, seed):
    """Example indices of every step: ceil(n / batch_size) * epochs steps in total.

    Each epoch is reshuffled with the job seed. The last step of an epoch takes the remainder.
    """
    rng = random.Random(seed)
    batches = []
    for _ in range(epochs):
        order = list(range(n_examples))
        rng.shuffle(order)
        batches += [order[i:i + batch_size] for i in range(0, n_examples, batch_size)]
    return batches


def count_answer_tokens(examples):
    """Number of loss targets. Position 0 is never a target: nothing comes before it."""
    return sum(label != IGNORE_INDEX for ex in examples for label in ex["labels"][1:])


def _pad(rows, value, device):
    width = max(len(row) for row in rows)
    return torch.tensor([row + [value] * (width - len(row)) for row in rows], device=device)


def answer_loss_sum(model, examples, pad_id, device):
    """SUM of the cross-entropy over all answer tokens of one micro-batch, in fp32.

    The transformer body runs once. The lm_head sees only the positions that predict an answer
    token, at most LOSS_CHUNK_SIZE at a time.
    """
    input_ids = _pad([ex["input_ids"] for ex in examples], pad_id, device)
    attention_mask = _pad([ex["attention_mask"] for ex in examples], 0, device)
    labels = _pad([ex["labels"] for ex in examples], IGNORE_INDEX, device)
    # A PEFT model injects its LoRA layers into the wrapped model, so they stay active here.
    causal_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = causal_lm.model(input_ids=input_ids, attention_mask=attention_mask,
                             use_cache=False).last_hidden_state
    # The hidden state at position t predicts the token at position t + 1.
    targets = labels[:, 1:]
    is_answer = targets != IGNORE_INDEX
    head = causal_lm.get_output_embeddings()

    def chunk_loss(states, chunk_targets):
        return F.cross_entropy(head(states).float(), chunk_targets, reduction="sum")

    # checkpoint: without it, autograd would keep the fp32 log-probabilities of every chunk
    # until backward. With it, backward recomputes one chunk at a time.
    losses = [checkpoint(chunk_loss, states, chunk_targets, use_reentrant=False,
                         preserve_rng_state=False)  # the head draws no random numbers
              for states, chunk_targets in zip(
                  hidden[:, :-1][is_answer].split(LOSS_CHUNK_SIZE),
                  targets[is_answer].split(LOSS_CHUNK_SIZE))]
    return torch.stack(losses).sum()


def backward_step(model, batch, pad_id, device, loss_scale, micro_batch_size=MICRO_BATCH_SIZE):
    """Set the gradients of one optimizer step. Returns (step loss, loss scale).

    Step loss = sum of CE over the answer tokens of ALL micro-batches, divided ONCE by the
    total answer-token count of the step. If fp16 overflows, the same step is recomputed
    with a smaller scale, so no optimizer step is ever skipped.

    A step without any answer token has no loss (returned as None) and a zero gradient,
    as under TRL's SFTTrainer. The caller still takes the optimizer step.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    n_tokens = count_answer_tokens(batch)
    if n_tokens == 0:
        # Real zero tensors: AdamW leaves out parameters whose grad is None, but with a
        # zero grad it still applies momentum and weight decay.
        for p in params:
            p.grad = torch.zeros_like(p)
        return None, loss_scale
    while loss_scale >= 1:
        model.zero_grad(set_to_none=True)
        total = 0.0
        for i in range(0, len(batch), micro_batch_size):
            micro = batch[i:i + micro_batch_size]
            if count_answer_tokens(micro) == 0:
                continue
            loss_sum = answer_loss_sum(model, micro, pad_id, device)
            (loss_sum * (loss_scale / n_tokens)).backward()
            total += loss_sum.item()
        for p in params:
            p.grad.div_(loss_scale)
        if all(torch.isfinite(p.grad).all() for p in params):
            return total / n_tokens, loss_scale
        loss_scale /= 2
    raise FloatingPointError("non-finite gradients even without loss scaling")


def train_one_job(job, out_dir, base=None, on_step=None):
    """Train one adapter from scratch and write it to out_dir in PEFT format.

    job is the dict returned by server.validate(). on_step(done_steps, loss) is called
    after every step; loss is that of the latest step that had one (None before the first).
    Returns the last such loss. It temporarily adds LoRA layers to the base model, so
    concurrent calls must each have their own base.
    """
    base = base or load_base()
    lora, train = job["lora"], job["train"]
    examples = encode_examples(job["examples"], base.tokenizer, train["max_len"])
    if count_answer_tokens(examples) == 0:  # defensive: check_examples rejects this earlier
        raise ValueError("no example has an answer token left within max_len")
    pad_id = base.tokenizer.pad_token_id or 0  # padded positions are masked, any id works

    config = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], target_modules=list(lora["targets"]),
                        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    with LORA_INIT_LOCK:
        torch.manual_seed(train["seed"])  # fixes the LoRA initialisation
        model = get_peft_model(base.model, config)  # new LoRA weights, PEFT default init
    try:
        params = [p for p in model.parameters() if p.requires_grad]  # LoRA only
        for p in params:
            p.data = p.data.float()  # LoRA weights and AdamW states stay in fp32
        optimizer = torch.optim.AdamW(params, lr=train["lr"], betas=(0.9, 0.999),
                                      eps=1e-8, weight_decay=0.01)
        model.train()
        loss, loss_scale = None, INITIAL_LOSS_SCALE
        batches = step_batches(len(examples), train["batch_size"], train["epochs"], train["seed"])
        for step, indices in enumerate(batches, start=1):
            batch = [examples[i] for i in indices]
            step_loss, loss_scale = backward_step(model, batch, pad_id, base.device, loss_scale)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()  # every step is taken, also one with a zero gradient
            if step_loss is not None:
                loss = step_loss
            if on_step:
                on_step(step, loss)
        # save_embedding_layers=False: LoRA never touches them, and "auto" may query the Hub.
        model.save_pretrained(out_dir, safe_serialization=True, save_embedding_layers=False)
        return loss
    finally:
        model.unload()  # remove this job's LoRA layers: the next job gets a clean base
