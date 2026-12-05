"""Trains LoRA adapters on the frozen base model (brief sections 1.3 and 1.4).

train_one_job trains one adapter (the default). train_job_group trains the adapters of several
jobs in shared forward passes (see batched_lora.py), with the same math for each job.

Labels come from soup-cli, so tokenisation and loss masking are the same as the reference.
"""
import copy
import math
import os
import random
import threading
import time
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from soup_cli.data.formats import format_to_messages
from soup_cli.data.loss_mask import (NoCausalLossTargetError, build_assistant_only_labels,
                                     ensure_causal_loss_target)
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

import jobtrace
from batched_lora import AdapterStack

MODEL_ID = "Qwen/Qwen3-0.6B"
IGNORE_INDEX = -100
# A step of batch_size examples is processed in chunks of this size (gradient accumulation).
# It limits memory only: the gradient does not depend on it.
MICRO_BATCH_SIZE = 4
# Most rows that one forward pass of a job group may hold (the same as one job's micro-batch).
# It limits memory only: the gradient does not depend on it.
MAX_GROUP_ROWS = MICRO_BATCH_SIZE
# Hypothesis B (off by default, SOUP_SORT_ROWS=1): the rows of a group are sorted by length before
# they are cut into passes, so that a pass holds rows of similar length and less padding. Each row
# keeps its job, so the loss and the gradients of every job are the same up to rounding.
SORT_ROWS = os.environ.get("SOUP_SORT_ROWS") == "1"
# Most padded tokens of one forward pass of a job group: rows times the length of the longest row
# of the pass. Rows are packed up to this, so a pass is big enough to keep the GPU busy. Memory is
# kept by gradient checkpointing of the blocks (see train_job_group). A single row longer than the
# limit runs alone.
MAX_GROUP_TOKENS = int(os.environ.get("SOUP_MAX_GROUP_TOKENS", "8192"))
# Per-thread timing state (the end of the latest pass), used only with the trace on.
_TIMING = threading.local()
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
    return _head_loss_sum(causal_lm, hidden, labels)


def _head_loss_sum(causal_lm, hidden, labels):
    """SUM of the cross-entropy over the answer tokens of these rows of the body's output."""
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


def _training_examples(job, base):
    examples = encode_examples(job["examples"], base.tokenizer, job["train"]["max_len"])
    if count_answer_tokens(examples) == 0:  # defensive: check_examples rejects this earlier
        raise ValueError("no example has an answer token left within max_len")
    return examples


def _lora_config(job):
    lora = job["lora"]
    return LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], target_modules=list(lora["targets"]),
                      lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")


def _optimizer(params, lr):
    return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)


def _save_adapter(model, out_dir):
    # save_embedding_layers=False: LoRA never touches them, and "auto" may query the Hub.
    model.save_pretrained(out_dir, safe_serialization=True, save_embedding_layers=False)


def train_one_job(job, out_dir, base=None, on_step=None):
    """Train one adapter from scratch and write it to out_dir in PEFT format.

    job is the dict returned by server.validate(). on_step(done_steps, loss) is called
    after every step; loss is that of the latest step that had one (None before the first).
    Returns the last such loss. It temporarily adds LoRA layers to the base model, so
    concurrent calls must each have their own base.
    """
    base = base or load_base()
    train = job["train"]
    examples = _training_examples(job, base)
    pad_id = base.tokenizer.pad_token_id or 0  # padded positions are masked, any id works

    config = _lora_config(job)

    def build():
        torch.manual_seed(train["seed"])  # fixes the LoRA initialisation
        return get_peft_model(base.model, config)  # new LoRA weights, PEFT default init

    model = _locked_lora_init(build)
    try:
        params = [p for p in model.parameters() if p.requires_grad]  # LoRA only
        for p in params:
            p.data = p.data.float()  # LoRA weights and AdamW states stay in fp32
        optimizer = _optimizer(params, train["lr"])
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
        _save_adapter(model, out_dir)
        return loss
    finally:
        model.unload()  # remove this job's LoRA layers: the next job gets a clean base


class _Member:
    """The state of one job in a group: everything that train_one_job keeps for its job."""

    def __init__(self, index, job, out_dir, base):
        train = job["train"]
        self.index, self.out_dir = index, out_dir
        self.examples = _training_examples(job, base)
        self.config = _lora_config(job)
        self.adapter = _fast_initial_adapter(base, self.config, train["seed"])
        # The order of model.parameters() in train_one_job: module by module, A before B.
        self.params = [p for a, b, _ in self.adapter.values() for p in (a, b)]
        self.optimizer = _optimizer(self.params, train["lr"])
        self.batches = step_batches(len(self.examples), train["batch_size"], train["epochs"],
                                    train["seed"])
        self.loss_scale = INITIAL_LOSS_SCALE
        self.loss = None  # of the latest step that had one
        self.step = 0  # steps done by this job: a job that joins a running group starts at 0


def _peft_lora_layers(model):
    """(name in the plain base model, PEFT LoRA layer), in the order of the model."""
    return [(name, module) for name, module in model.get_base_model().named_modules()
            if hasattr(module, "lora_A")]


def _locked_lora_init(build):
    """build() under LORA_INIT_LOCK. With the trace on, logs lora_init_wait (the time spent
    waiting for the lock) and lora_init (the time build() takes). Without the trace: no timers."""
    if not jobtrace.enabled():
        with LORA_INIT_LOCK:
            return build()
    started = time.perf_counter()
    with LORA_INIT_LOCK:
        acquired = time.perf_counter()
        result = build()
        done = time.perf_counter()
    jobtrace.event("lora_init_wait", seconds=round(acquired - started, 6))
    jobtrace.event("lora_init", seconds=round(done - acquired, 6))
    return result


def _initial_adapter(base, config, seed):
    """{module name: (A, B, scaling)} with the starting weights of train_one_job, in fp32.

    PEFT creates them after the same seed. They are copied out of the model before its LoRA
    layers are removed again.
    """
    def build():
        torch.manual_seed(seed)
        model = get_peft_model(base.model, config)
        try:
            adapter = {}
            for name, layer in _peft_lora_layers(model):
                a, b = (torch.nn.Parameter(side["default"].weight.detach().float().clone())
                        for side in (layer.lora_A, layer.lora_B))
                adapter[name] = (a, b, layer.scaling["default"])
            return adapter
        finally:
            model.unload()

    return _locked_lora_init(build)


def _target_module_names(base, config):
    """Names, in model order, of the Linear modules that PEFT wraps for config: a module is a
    target when its name ends with one of config.target_modules."""
    targets = tuple(config.target_modules)
    return [name for name, module in base.model.named_modules()
            if isinstance(module, torch.nn.Linear)
            and any(name == t or name.endswith("." + t) for t in targets)]


def _fast_initial_adapter(base, config, seed):
    """The same weights as _initial_adapter, without building a PEFT model (which costs time on
    every job). PEFT draws each A with kaiming_uniform_(a=sqrt(5)) in model order after
    torch.manual_seed(seed) and sets B to zero; so does this. The test checks they are equal."""
    def build():
        torch.manual_seed(seed)
        adapter = {}
        for name in _target_module_names(base, config):
            layer = base.model.get_submodule(name)
            # PEFT builds lora_A and lora_B as nn.Linear modules, which draw their weights when
            # they are constructed (B's draw too), and then draws A again. The RNG must follow.
            torch.nn.init.kaiming_uniform_(torch.empty(config.r, layer.in_features), a=math.sqrt(5))
            torch.nn.init.kaiming_uniform_(torch.empty(layer.out_features, config.r),
                                           a=math.sqrt(5))
            a = torch.empty(config.r, layer.in_features)
            torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            b = torch.zeros(layer.out_features, config.r)
            adapter[name] = (torch.nn.Parameter(a), torch.nn.Parameter(b),
                             config.lora_alpha / config.r)
        return adapter

    return _locked_lora_init(build)


def _save_member(base, member):
    """Write the adapter of a finished job of a group: the two PEFT files, with the keys and the
    config that save_pretrained writes, without building a PEFT model. No base layers are touched."""
    config = copy.deepcopy(member.config)
    config.base_model_name_or_path = base.model_path
    config.inference_mode = True  # as save_pretrained writes it
    weights = {}
    for name, (a, b, _) in member.adapter.items():
        weights[f"base_model.model.{name}.lora_A.weight"] = a.detach().to("cpu")
        weights[f"base_model.model.{name}.lora_B.weight"] = b.detach().to("cpu")
    config.save_pretrained(member.out_dir)
    save_file(weights, os.path.join(member.out_dir, "adapter_model.safetensors"),
              metadata={"format": "pt"})


def _chunk_by_tokens(entries, max_tokens):
    """Consecutive chunks of entries (the last item of each is a row) such that a chunk's rows
    times its longest row stay within max_tokens. A row longer than max_tokens is a chunk alone."""
    chunks, current, longest = [], [], 0
    for entry in entries:
        length = len(entry[-1]["input_ids"])
        if current and (len(current) + 1) * max(longest, length) > max_tokens:
            chunks.append(current)
            current, longest = [], 0
        current.append(entry)
        longest = max(longest, length)
    if current:
        chunks.append(current)
    return chunks


def group_backward_step(stack, work, pad_id, device, max_tokens=MAX_GROUP_TOKENS, sort_rows=None):
    """backward_step for several jobs at once. work is a list of (member, step batch).

    The rows of all jobs (those with an answer token) are put in one list, job after job, and
    cut into chunks of at most max_rows rows. Each chunk is one forward pass and one backward;
    the gradients of a job's parameters add up over the chunks. Each job's loss is divided by
    that job's own answer-token count and multiplied by that job's own loss scale. If a job's
    gradients overflow, only that job is recomputed with a smaller scale.

    Returns ({index: step loss or None}, [members without finite gradients at any scale]).
    """
    causal_lm = stack.model
    losses, failed, pending = {}, [], []
    for member, batch in work:
        n_tokens = count_answer_tokens(batch)
        if n_tokens == 0:  # as in backward_step: no loss, a real zero gradient
            for p in member.params:
                p.grad = torch.zeros_like(p)
            losses[member.index] = None
        else:
            pending.append((member, batch, n_tokens))
    while pending:
        for member, _, _ in pending:
            for p in member.params:
                p.grad = None
        totals = {member.index: 0.0 for member, _, _ in pending}
        # A row without an answer token has no loss and no gradient: it is left out.
        entries = [(member, n_tokens, row) for member, batch, n_tokens in pending
                   for row in batch if count_answer_tokens([row])]
        if (SORT_ROWS if sort_rows is None else sort_rows):
            entries.sort(key=lambda entry: len(entry[2]["input_ids"]))  # stable: ties keep order
        for chunk in _chunk_by_tokens(entries, max_tokens):
            parts = []  # (member, n_tokens, rows of that job in this chunk), in row order
            for member, n_tokens, row in chunk:
                if parts and parts[-1][0] is member:
                    parts[-1][2].append(row)
                else:
                    parts.append((member, n_tokens, [row]))
            rows = [row for _, _, job_rows in parts for row in job_rows]
            input_ids = _pad([ex["input_ids"] for ex in rows], pad_id, device)
            attention_mask = _pad([ex["attention_mask"] for ex in rows], 0, device)
            labels = _pad([ex["labels"] for ex in rows], IGNORE_INDEX, device)
            sizes = [len(job_rows) for _, _, job_rows in parts]
            row_slot = torch.tensor([slot for slot, size in enumerate(sizes)
                                     for _ in range(size)], device=device)
            if jobtrace.enabled():
                last_end = getattr(_TIMING, "pass_end", None)
                if last_end is not None:
                    jobtrace.event("between_passes_cpu",
                                   seconds=round(time.perf_counter() - last_end, 6))
            stats = jobtrace.pass_stats([len(ex["input_ids"]) for ex in rows])
            stats.update(members=[member.index for member, _, _ in parts], rows_per_job=sizes,
                         memory_before=jobtrace.device_memory(device))
            jobtrace.event("pass", **stats)  # logged before the pass, so an OOM has its state
            try:
                # The rows stay routed through the backward too: with gradient checkpointing the
                # blocks are recomputed during backward, and they read the routing again.
                with stack.rows([member.adapter for member, _, _ in parts], row_slot):
                    hidden = causal_lm.model(input_ids=input_ids, attention_mask=attention_mask,
                                             use_cache=False).last_hidden_state
                    sums = [_head_loss_sum(causal_lm, job_hidden, job_labels)
                            for job_hidden, job_labels in zip(hidden.split(sizes),
                                                              labels.split(sizes))]
                    torch.stack([loss_sum * (member.loss_scale / n_tokens)
                                 for loss_sum, (member, n_tokens, _) in zip(sums, parts)]
                                ).sum().backward()
            except RuntimeError as e:
                if "out of memory" in str(e):
                    jobtrace.event("pass_oom", members=stats["members"], rows=stats["rows"],
                                   padded_tokens=stats["padded_tokens"],
                                   memory_before=stats["memory_before"], error=str(e)[:200])
                raise
            for loss_sum, (member, _, _) in zip(sums, parts):
                totals[member.index] += loss_sum.item()
            if jobtrace.enabled():
                _TIMING.pass_end = time.perf_counter()
        retry = []
        for member, batch, n_tokens in pending:
            for p in member.params:
                p.grad.div_(member.loss_scale)
            if all(torch.isfinite(p.grad).all() for p in member.params):
                losses[member.index] = totals[member.index] / n_tokens
                continue
            member.loss_scale /= 2
            if member.loss_scale >= 1:
                retry.append((member, batch, n_tokens))
            else:
                failed.append(member)
        pending = retry
    return losses, failed


def train_job_group(jobs, out_dirs, base, on_step=None, on_done=None, on_failed=None,
                    take_more=None, on_joined=None, on_join_failed=None):
    """Train the adapters of several jobs in shared forward passes of one base model.

    Job i is written to out_dirs[i]. on_step(i, done_steps, loss) is called after each of its
    steps, on_done(i, loss) as soon as its adapter is written: a job with fewer steps does not
    wait for the others. A job without finite gradients at any loss scale is dropped,
    on_failed(i, error) is called and the others continue. Any other error is raised and ends
    the whole group: jobs for which neither callback was called have no result.

    take_more(n_active) is called before every step: it returns a list of (job, out_dir) to add
    to the running group. A job that joins starts at its own step 0 with its own batches; its
    index is the next free one, reported with on_joined(index, out_dir) once it is in the group.
    If a job cannot join (for example out of memory while its LoRA is created), on_join_failed(
    out_dir, error) is called instead, nothing is added, and the group goes on. Without
    on_join_failed such an error ends the group, as any other error.

    Returns the last loss of each job, in order (None for a dropped job). It temporarily
    replaces layers of the base model, so concurrent calls must each have their own base.
    """
    _TIMING.pass_end = None  # the first pass of a call has no previous pass to measure from
    # Blocks keep only their inputs and recompute the rest in backward: memory for big passes.
    base.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    members = [_Member(i, job, out_dir, base)
               for i, (job, out_dir) in enumerate(zip(jobs, out_dirs, strict=True))]
    pad_id = base.tokenizer.pad_token_id or 0
    results = [None] * len(members)
    stack = AdapterStack(base.model, {name for m in members for name in m.adapter})
    try:
        stack.install()
        base.model.train()
        active = list(members)
        while active:
            for job, out_dir in (take_more(len(active)) if take_more else ()):
                index = len(members)
                try:
                    with stack.removed():  # PEFT needs the plain base to create the new LoRA
                        member = _Member(index, job, out_dir, base)
                    stack.add(member.adapter)  # wraps only the modules new to the stack
                except Exception as error:
                    if on_join_failed is None:
                        raise
                    jobtrace.event("join_failed", index=index, error=str(error)[:200])
                    on_join_failed(out_dir, error)
                    continue
                members.append(member)
                results.append(None)
                active.append(member)
                jobtrace.event("member_added", index=member.index, active=len(active))
                if on_joined:
                    on_joined(index, out_dir)
            work = [(m, [m.examples[i] for i in m.batches[m.step]]) for m in active]
            losses, failed = group_backward_step(stack, work, pad_id, base.device)
            for member in failed:
                active.remove(member)
                if on_failed:
                    on_failed(member.index, FloatingPointError(
                        "non-finite gradients even without loss scaling"))
            timing, loop_seconds, jobs_in_step = jobtrace.enabled(), 0.0, len(active)
            for member in list(active):
                started = time.perf_counter() if timing else 0.0
                torch.nn.utils.clip_grad_norm_(member.params, 1.0)  # this job's norm only
                member.optimizer.step()  # every step is taken, also one with a zero gradient
                if timing:
                    loop_seconds += time.perf_counter() - started
                if losses[member.index] is not None:
                    member.loss = losses[member.index]
                member.step += 1
                if on_step:
                    on_step(member.index, member.step, member.loss)
                if member.step == len(member.batches):
                    with stack.removed():
                        _save_member(base, member)
                    results[member.index] = member.loss
                    active.remove(member)
                    if on_done:
                        on_done(member.index, member.loss)
            if timing:
                jobtrace.event("adapter_step_loop", seconds=round(loop_seconds, 6),
                               jobs=jobs_in_step)
        return results
    finally:
        stack.remove()
        base.model.gradient_checkpointing_disable()  # the single-adapter path does not use it
