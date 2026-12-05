"""LoRA layers that hold several adapters, for one forward pass over the rows of several jobs.

Every job keeps its own fp32 A and B parameters, so its optimizer and its gradient clipping see
nothing of the other jobs. Each forward stacks the parameters of the adapters in the pass, and
a per-row index picks the A and B of every row.
"""
import contextlib

import torch
import torch.nn.functional as F
from torch import nn


class BatchedLoraLinear(nn.Module):
    """A frozen linear layer plus, for each row, the LoRA update of that row's adapter."""

    def __init__(self, base_layer, name, stack):
        super().__init__()
        self.base_layer = base_layer
        self.name = name
        # In a list, so that the stack is not registered as a part of this module.
        self._stack = [stack]

    def forward(self, x):
        result = self.base_layer(x)
        adapters, row_slot = self._stack[0].current_pass()
        if x.dim() != 3 or x.shape[0] != row_slot.shape[0]:
            raise ValueError(f"{self.name}: expected (rows, sequence, features) with "
                             f"{row_slot.shape[0]} rows, got {tuple(x.shape)}")
        own = [adapter.get(self.name) for adapter in adapters]  # None: not a target of that job
        ranks = [entry[0].shape[0] for entry in own if entry is not None]
        if not ranks:
            return result
        rank = max(ranks)
        in_features, out_features = self.base_layer.in_features, self.base_layer.out_features
        stacked_a, stacked_b, scaling = [], [], []
        for entry in own:
            if entry is None:
                stacked_a.append(x.new_zeros((rank, in_features), dtype=torch.float32))
                stacked_b.append(x.new_zeros((out_features, rank), dtype=torch.float32))
                scaling.append(0.0)
            else:
                a, b, scale = entry
                pad = rank - a.shape[0]  # a smaller rank is filled up with zeros
                stacked_a.append(F.pad(a, (0, 0, 0, pad)))
                stacked_b.append(F.pad(b, (0, pad)))
                scaling.append(scale)
        row_a = torch.stack(stacked_a).index_select(0, row_slot)  # (rows, rank, in)
        row_b = torch.stack(stacked_b).index_select(0, row_slot)  # (rows, out, rank)
        row_scaling = torch.tensor(scaling, device=x.device).index_select(0, row_slot)
        # As in PEFT: LoRA in fp32, added to the base output in fp32, then cast back.
        delta = torch.bmm(torch.bmm(x.float(), row_a.transpose(1, 2)), row_b.transpose(1, 2))
        return (result + delta * row_scaling[:, None, None]).to(result.dtype)


class AdapterStack:
    """Puts BatchedLoraLinear layers into a base model and tells them which rows are whose.

    An adapter is a dict: module name -> (A, B, scaling). One stack per base model; a base
    model belongs to one worker, so there is no locking.
    """

    def __init__(self, model, module_names):
        self.model = model
        self.module_names = sorted(module_names)
        self._originals = {}
        self._pass = None
        self._installed = False

    def install(self):
        """Wrap every module of the stack that is not wrapped yet (a wrapped one is left alone)."""
        self._installed = True
        for name in self.module_names:
            if name in self._originals:
                continue
            parent_name, _, child = name.rpartition(".")
            parent = self.model.get_submodule(parent_name)
            original = getattr(parent, child)
            setattr(parent, child, BatchedLoraLinear(original, name, self))
            self._originals[name] = (parent, child, original)

    def add(self, module_names):
        """Add modules to the stack. While the stack is installed, only the new ones are wrapped
        and the modules that are already wrapped are not touched. If wrapping fails, the modules
        this call wrapped are put back and the stack is as it was before the call."""
        old = self.module_names
        new = sorted(set(module_names) - set(old))
        self.module_names = sorted(set(old) | set(new))
        if not self._installed:
            return
        try:
            self.install()
        except BaseException:
            for name in new:
                if name in self._originals:
                    parent, child, original = self._originals.pop(name)
                    setattr(parent, child, original)
            self.module_names = old
            raise

    def remove(self):
        """Put the original layers back. Safe to call after a partial install."""
        self._installed = False
        while self._originals:
            _, (parent, child, original) = self._originals.popitem()
            setattr(parent, child, original)

    @contextlib.contextmanager
    def removed(self):
        """The plain base model for the duration of the block."""
        self.remove()
        try:
            yield
        finally:
            self.install()

    @contextlib.contextmanager
    def rows(self, adapters, row_slot):
        """row_slot[i] is the position in adapters of the adapter that row i uses.

        Backward does not need the block: autograd keeps what it needs from the forward.
        """
        self._pass = (adapters, row_slot)
        try:
            yield
        finally:
            self._pass = None

    def current_pass(self):
        if self._pass is None:
            raise RuntimeError("a batched forward needs AdapterStack.rows()")
        return self._pass
