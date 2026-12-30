"""CPU-only interruption check with random weights and synthetic tokens."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from new.experiments.train import RouterMLP, collate, train, wrap_lora
from dlr.data import PackedTextDataset
from dlr.train_loop import load_progress, save_progress


def run(path=None):
    torch.manual_seed(45)
    config = Qwen2Config(vocab_size=16, hidden_size=32, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, intermediate_size=48)
    model = wrap_lora(Qwen2ForCausalLM(config), rank=2, expanded=True)
    router = RouterMLP(32, 2)
    data = PackedTextDataset([[i, 3, 4, 5] for i in range(1, 8)])
    cfg = SimpleNamespace(variant_type="token_dlr_30", data_seed=45, device="cpu",
                          batch_size=2, lr=0.001, max_steps=28, warmup_steps=2,
                          always_keep=2, target_skip=0.3, kd_weight=0.2,
                          skip_weight=1, l1_weight=0.01, kd_temp=2, tau=1, log_every=10)
    result = train(model, router, data, data, cfg, collate, resume_file=path)
    return result["logs"], result["eval_ppl"]


if __name__ == "__main__":
    torch.set_num_threads(1)
    expected = run()
    with TemporaryDirectory() as folder:
        path = Path(folder)/"resume.pt"
        save = torch.save

        def interrupt(state, dest):
            if len(state["logs"]) > 25:
                raise KeyboardInterrupt
            save(state, dest)

        with patch("dlr.train_loop.torch.save", interrupt):
            try:
                run(path)
            except KeyboardInterrupt:
                pass
        assert torch.load(path, weights_only=True)["logs"] == expected[0][:25]
        assert run(path) == expected
        assert run(path) == expected
        path.write_bytes(b"truncated")
        assert load_progress(path)["logs"] == expected[0][:25]
        assert run(path) == expected
        with patch("dlr.train_loop.torch.save", lambda state, stream: stream.write(b"bad")):
            import zipfile
            try:
                save_progress(path, {})
            except zipfile.BadZipFile:
                pass
        assert load_progress(path)["logs"] == expected[0]
        broken = Path(folder)/"broken.pt"
        broken.write_bytes(b"incomplete")
        assert load_progress(broken) is None
        assert next(Path(folder).glob("broken.damaged-*")).read_bytes() == b"incomplete"

