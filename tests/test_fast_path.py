"""CPU tests of the PEFT-free paths of a group: the LoRA initialisation and the adapter files.
Both must equal what PEFT itself gives (the single-adapter path is still PEFT). A tiny random
model stands in for Qwen3-0.6B."""
import json
import os
import tempfile
import unittest

import torch
from safetensors.torch import load_file

import check_single
import trainer
from tests.test_batched import FOUR, QV, SEVEN, make_job


def setUpModule():
    global TMP, BASE, MODEL_PATH
    TMP = tempfile.TemporaryDirectory()
    MODEL_PATH = os.path.join(TMP.name, "tiny-model")
    check_single.make_tiny_model(MODEL_PATH)
    BASE = trainer.load_base(MODEL_PATH, device="cpu")


def tearDownModule():
    TMP.cleanup()


class FastInit(unittest.TestCase):
    def check(self, targets, r, seed):
        job = make_job(seed, r=r, targets=targets)
        config = trainer._lora_config(job)
        want = trainer._initial_adapter(BASE, config, seed)  # PEFT
        got = trainer._fast_initial_adapter(BASE, config, seed)
        self.assertEqual(got.keys(), want.keys())
        for name in want:
            for index in (0, 1):  # A, then B
                self.assertTrue(torch.equal(got[name][index].data, want[name][index].data),
                                f"{name} {'AB'[index]}")
            self.assertEqual(got[name][2], want[name][2])  # scaling

    def test_equal_to_peft_for_every_target_set_and_rank(self):
        for targets in (QV, FOUR, SEVEN):
            for r, seed in ((4, 1), (16, 2), (64, 3)):
                with self.subTest(targets=targets, r=r):
                    self.check(targets, r, seed)

    def test_the_base_is_untouched_by_the_fast_init(self):
        before = {k: v.clone() for k, v in BASE.model.state_dict().items()}
        trainer._fast_initial_adapter(BASE, trainer._lora_config(make_job(4)), 4)
        for k, v in BASE.model.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]), k)
        self.assertFalse(any(hasattr(m, "lora_A") for m in BASE.model.modules()))


class SavedFiles(unittest.TestCase):
    def test_a_group_adapter_is_the_same_file_as_peft_writes(self):
        job = make_job(5, r=8, targets=FOUR)
        with tempfile.TemporaryDirectory() as tmp:
            mine, peft_dir = os.path.join(tmp, "mine"), os.path.join(tmp, "peft")
            os.makedirs(mine)
            os.makedirs(peft_dir)
            member = trainer._Member(0, job, mine, BASE)
            # Non-zero B, so that the values are checked too.
            generator = torch.Generator().manual_seed(9)
            for name, (a, b, scaling) in member.adapter.items():
                b.data = torch.randn(b.shape, generator=generator) * 0.05
            trainer._save_member(BASE, member)

            with trainer.LORA_INIT_LOCK:
                model = trainer.get_peft_model(BASE.model, member.config)
            try:
                for name, layer in trainer._peft_lora_layers(model):
                    a, b, _ = member.adapter[name]
                    layer.lora_A["default"].weight.data = a.detach().clone()
                    layer.lora_B["default"].weight.data = b.detach().clone()
                model.save_pretrained(peft_dir, safe_serialization=True,
                                      save_embedding_layers=False)
            finally:
                model.unload()

            with open(os.path.join(mine, "adapter_config.json"), encoding="utf-8") as f:
                got = json.load(f)
            with open(os.path.join(peft_dir, "adapter_config.json"), encoding="utf-8") as f:
                want = json.load(f)
            for config in (got, want):
                config["target_modules"] = sorted(config["target_modules"])
            self.assertEqual(got, want)

            got_t = load_file(os.path.join(mine, "adapter_model.safetensors"))
            want_t = load_file(os.path.join(peft_dir, "adapter_model.safetensors"))
            self.assertEqual(sorted(got_t), sorted(want_t))
            for key in want_t:
                self.assertEqual(got_t[key].shape, want_t[key].shape, key)
                self.assertEqual(got_t[key].dtype, want_t[key].dtype, key)
                self.assertTrue(torch.equal(got_t[key], want_t[key]), key)


if __name__ == "__main__":
    unittest.main()
