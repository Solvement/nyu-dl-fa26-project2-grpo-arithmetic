import csv
import json
import sys
import types

import pytest
import torch

from grpo_arith import inference, predict, profile
from grpo_arith.model import BASE_MODEL


class BatchEncoding(dict):
    def to(self, _device):
        return self


class FakeTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        assert add_generation_prompt is True
        return "PROMPT:" + messages[0]["content"]

    def __call__(self, prompts, **_kwargs):
        return BatchEncoding(input_ids=torch.zeros((len(prompts), 1), dtype=torch.long))

    def batch_decode(self, _tokens, skip_special_tokens=True):
        return ["FINAL: 5"] * len(_tokens)


class FakeHF(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.config = types.SimpleNamespace(use_cache=False)
        self.args = None

    def generate(self, input_ids, **kwargs):
        self.args = kwargs
        return torch.cat((input_ids, torch.ones_like(input_ids)), dim=1)


class FakeVLLM:
    def __init__(self):
        self.prompts = None
        self.params = None

    def generate(self, prompts, params, use_tqdm=False):
        self.prompts = prompts
        self.params = params
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="FINAL: 5", finish_reason="stop")]) for _ in prompts]


class Recorder:
    def __init__(self):
        self.finished = None

    def finish(self, history, trainable_parameters, **extra):
        self.finished = (history, trainable_parameters, extra)


def _metadata(backend="hf"):
    return {"adapter_parameters": 12, "frozen_parameters": 100, "backend": backend,
            "temporary_model_dir": None}


def test_max_completion_length_cap_and_adapter_count(capsys):
    assert inference.validate_max_tokens(128) == 128
    with pytest.raises(ValueError, match="between 1 and 128"):
        inference.validate_max_tokens(129)
    assert inference.validate_adapter_parameter_count(7) == 7
    assert "Adapter parameters: 7" in capsys.readouterr().out
    with pytest.raises(ValueError, match="inference cap"):
        inference.validate_adapter_parameter_count(inference.ADAPTER_PARAMETER_CAP + 1)


def test_local_grpo_lora_adapter_without_sft_marker_is_accepted(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": BASE_MODEL,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": 4,
        "target_modules": ["q_proj", "v_proj"],
    }), encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    assert not (tmp_path / "grpo_arith_sft.json").exists()
    assert inference.validate_local_adapter(tmp_path) == tmp_path


def test_shared_loader_selects_and_freezes_sft_adapter(tmp_path, monkeypatch):
    (tmp_path / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": BASE_MODEL,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": 1,
        "target_modules": ["q_proj"],
    }), encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    loaded = {}

    class Adapted(FakeHF):
        def __init__(self):
            super().__init__()
            self.lora_A = torch.nn.Parameter(torch.ones(5))

    class FakePeft:
        @staticmethod
        def from_pretrained(model, path, is_trainable):
            loaded.update(path=path, is_trainable=is_trainable)
            return Adapted()

    monkeypatch.setattr("grpo_arith.model.load_base", lambda: (FakeHF(), FakeTokenizer(), False))
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=FakePeft))
    model, _, metadata = inference.load_inference({"backend": "hf", "adapter": str(tmp_path)})
    assert loaded == {"path": str(tmp_path), "is_trainable": False}
    assert metadata["adapter_parameters"] == 5
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert metadata["frozen_parameters"] == 6


def test_local_adapter_rejects_wrong_type_or_base(tmp_path):
    (tmp_path / "adapter_model.bin").write_bytes(b"weights")
    config = {"base_model_name_or_path": BASE_MODEL, "peft_type": "PREFIX_TUNING",
              "task_type": "CAUSAL_LM"}
    (tmp_path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="LoRA"):
        inference.validate_local_adapter(tmp_path)
    config["peft_type"] = "LORA"
    config["base_model_name_or_path"] = "someone/else"
    (tmp_path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="base model"):
        inference.validate_local_adapter(tmp_path)


def test_hf_and_vllm_greedy_protocol_match_on_cpu(monkeypatch):
    tokenizer = FakeTokenizer()
    rows = [{"id": "v1", "expression": "2 + 3"}]
    prompts = inference.format_prompts(tokenizer, rows)
    hf = FakeHF()
    hf_texts = inference.generate_completions(
        hf, tokenizer, prompts, backend="hf", max_tokens=32
    )
    assert hf.args["do_sample"] is False
    assert hf.args["repetition_penalty"] == 1.0
    assert hf.args["num_beams"] == 1
    assert hf.args["num_return_sequences"] == 1

    class Params:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=Params))

    vllm = FakeVLLM()
    vllm_texts = inference.generate_completions(
        vllm, tokenizer, prompts, backend="vllm", max_tokens=32
    )
    assert hf_texts == vllm_texts == ["FINAL: 5"]
    assert vllm.prompts == prompts
    assert vllm.params.kwargs == {"temperature": 0.0, "max_tokens": 32, "n": 1,
                                  "repetition_penalty": 1.0, "stop_token_ids": inference.QWEN_EOS_IDS}


def test_vllm_loader_counts_base_without_loading_weights(monkeypatch):
    class AutoConfig:
        @staticmethod
        def from_pretrained(_path):
            return object()

    class AutoModel:
        @staticmethod
        def from_config(_config):
            return FakeHF()

    class LLM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(inference.platform, "system", lambda: "Linux")
    monkeypatch.setattr("grpo_arith.model.load_tokenizer", lambda: FakeTokenizer())
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoConfig=AutoConfig, AutoModelForCausalLM=AutoModel
    ))
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=object))
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM))
    engine, _, metadata = inference.load_inference({"backend": "vllm"})
    assert engine.kwargs == {"model": BASE_MODEL, "tokenizer": BASE_MODEL}
    assert metadata["adapter_parameters"] == 0
    assert metadata["frozen_parameters"] == 1
    assert metadata["temporary_model_dir"] is None


def test_predict_stage_writes_equivalent_outputs_for_hf_and_vllm(tmp_path, monkeypatch):
    class Params:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=Params))
    source = tmp_path / "validation.csv"
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "expression", "answer", "difficulty"])
        writer.writeheader()
        writer.writerows([
            {"id": "a", "expression": "2+3", "answer": "5", "difficulty": "easy"},
            {"id": "b", "expression": "9-4", "answer": "4", "difficulty": "hard"},
        ])
    outcomes = {}
    for backend in ("hf", "vllm"):
        recorder = Recorder()
        engine = FakeHF() if backend == "hf" else FakeVLLM()
        monkeypatch.setattr(predict, "load_inference", lambda _cfg, e=engine, b=backend: (e, FakeTokenizer(), _metadata(b)))
        outdir = tmp_path / backend
        predict.run({"data": str(source), "output_dir": str(outdir), "backend": backend,
                     "batch_size": 2, "max_completion_length": 32}, recorder)
        outcomes[backend] = ((outdir / "submission.csv").read_text(encoding="utf-8"),
                             (outdir / "traces.jsonl").read_text(encoding="utf-8"))
        assert recorder.finished[2]["accuracy"] == {"all": 0.5, "easy": 1.0, "medium": None, "hard": 0.0}
        assert recorder.finished[2]["adapter_parameters"] == 12
    assert outcomes["hf"] == outcomes["vllm"]


def test_profile_uses_sft_adapter_and_emits_selection_schema(tmp_path, monkeypatch):
    rows = [
        {"id": "t1", "expression": "1+0", "answer": "1"},
        {"id": "t2", "expression": "2+0", "answer": "2"},
    ]
    monkeypatch.setattr("grpo_arith.data.load_train_rows", lambda: rows)
    sft_adapter = tmp_path / "sft-adapter"
    captured = {}

    def loader(cfg):
        captured["adapter"] = cfg.get("adapter")
        return FakeHF(), FakeTokenizer(), _metadata()

    monkeypatch.setattr(profile, "load_inference", loader)
    recorder = Recorder()
    output = profile.run({"output_dir": str(tmp_path), "profile_path": str(tmp_path / "profile.json"),
                          "adapter": str(sft_adapter), "batch_size": 2, "k": 2,
                          "max_completion_length": 32, "seed": 9}, recorder)
    assert captured["adapter"] == str(sft_adapter)
    assert output == [
        {"id": "t1", "expression": "1+0", "p": 0.0, "k": 2, "correct": 0},
        {"id": "t2", "expression": "2+0", "p": 0.0, "k": 2, "correct": 0},
    ]
    assert json.loads((tmp_path / "profile.json").read_text(encoding="utf-8")) == output
    assert "grpo_arith.sft" not in sys.modules


def test_sampled_profile_generation_sets_temperature_and_disables_top_k():
    model, tokenizer = FakeHF(), FakeTokenizer()
    inference.generate_completions(model, tokenizer, ["prompt"], backend="hf",
                                   max_tokens=12, sampled=True)
    assert model.args["do_sample"] is True
    assert model.args["temperature"] == 1.0
    assert model.args["top_k"] == 0
    assert model.args["num_beams"] == 1
    assert model.args["num_return_sequences"] == 1
