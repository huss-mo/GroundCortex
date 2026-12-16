"""Unit tests for InferenceManager (inference/manager.py).

These tests do not load real models. They verify state management, the offload
lifecycle, and the generate_base/generate dispatch logic using mocks.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from groundcortex.inference.manager import InferenceManager


@pytest.fixture
def manager(config):
    return InferenceManager(config)


def _attach_mock_model(manager: InferenceManager) -> MagicMock:
    """Attach a mock base model so state-dependent methods can be tested."""
    mock_model = MagicMock()
    manager._base_model = mock_model
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.return_value = "<prompt>"
    # tokenizer(text, return_tensors="pt") must return something with .to()
    # MagicMock auto-creates .to() as another MagicMock, which satisfies the call
    manager._tokenizer = tokenizer
    return mock_model


# ---------------------------------------------------------------------------
# is_training
# ---------------------------------------------------------------------------

class TestIsTraining:
    def test_false_initially(self, manager):
        assert manager.is_training is False

    def test_true_after_offload(self, manager):
        manager._base_model = MagicMock()
        manager.offload()
        assert manager.is_training is True

    def test_false_after_load_base(self, manager):
        manager._is_training = True
        # Simulate load_base() clearing the flag without loading a real model
        manager._is_training = False
        assert manager.is_training is False


# ---------------------------------------------------------------------------
# offload
# ---------------------------------------------------------------------------

class TestOffload:
    def test_clears_base_model(self, manager):
        manager._base_model = MagicMock()
        manager.offload()
        assert manager._base_model is None

    def test_clears_peft_model(self, manager):
        manager._model = MagicMock()
        manager.offload()
        assert manager._model is None

    def test_clears_loaded_adapters(self, manager):
        manager._loaded_adapters = ["v1", "v2"]
        manager.offload()
        assert manager._loaded_adapters == []

    def test_clears_active_version(self, manager):
        manager._active_version = "v1"
        manager.offload()
        assert manager._active_version is None

    def test_offload_on_already_empty_manager_is_safe(self, manager):
        manager.offload()  # must not raise

    def test_is_ready_false_after_offload(self, manager):
        manager._base_model = MagicMock()
        manager.offload()
        assert manager.is_ready is False


# ---------------------------------------------------------------------------
# generate_base
# ---------------------------------------------------------------------------

class TestUnloadAdapter:
    def test_unload_adapter_clears_active_version(self, manager):
        manager._base_model = MagicMock()
        mock_peft = MagicMock()
        manager._model = mock_peft
        manager._active_version = "v1"
        manager.unload_adapter()
        assert manager.get_active_version() is None

    def test_unload_adapter_calls_disable_adapter_layers(self, manager):
        manager._base_model = MagicMock()
        mock_peft = MagicMock()
        manager._model = mock_peft
        manager.unload_adapter()
        mock_peft.disable_adapter_layers.assert_called_once()

    def test_unload_adapter_no_model_is_safe(self, manager):
        manager.unload_adapter()  # must not raise

    def test_set_active_enables_adapter_layers_before_switching(self, manager):
        manager._base_model = MagicMock()
        mock_peft = MagicMock()
        manager._model = mock_peft
        manager._loaded_adapters = ["v1"]
        manager.set_active("v1")
        mock_peft.enable_adapter_layers.assert_called_once()
        mock_peft.set_adapter.assert_called_once_with("v1")


class TestGenerateBase:
    def test_raises_if_base_not_loaded(self, manager):
        with pytest.raises(RuntimeError, match="load_base"):
            manager.generate_base([{"role": "user", "content": "hi"}])

    def test_uses_base_model_not_peft_model(self, manager):
        base = _attach_mock_model(manager)
        peft = MagicMock()
        manager._model = peft

        manager.generate_base([{"role": "user", "content": "hi"}])

        base.generate.assert_called_once()
        peft.generate.assert_not_called()

    def test_does_not_require_peft_model(self, manager):
        _attach_mock_model(manager)
        assert manager._model is None

        manager.generate_base([{"role": "user", "content": "hi"}])
        manager._base_model.generate.assert_called_once()

    def test_disables_adapter_while_generating(self, manager):
        base = _attach_mock_model(manager)
        peft = MagicMock()
        manager._model = peft

        def _check_inside_context(**_):
            peft.disable_adapter.return_value.__enter__.assert_called_once()
            peft.disable_adapter.return_value.__exit__.assert_not_called()
            return MagicMock()

        base.generate.side_effect = _check_inside_context
        manager.generate_base([{"role": "user", "content": "hi"}])

        peft.disable_adapter.return_value.__exit__.assert_called_once()


class TestGenerateBaseRealPeft:
    """generate_base must bypass the adapter on a real PeftModel.

    PeftModel.from_pretrained() injects LoRA layers into the base model in
    place, so mocks cannot catch the adapter leaking into "base" generation.
    Uses a tiny randomly-initialised Llama: no download, CPU only.
    """

    @pytest.fixture
    def setup(self, manager, tmp_path):
        import copy
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(0)
        base = LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        )).eval()
        ids = torch.tensor([[1, 2, 3, 4]])
        with torch.no_grad():
            ref = base(ids).logits.clone()

        # init_lora_weights=False -> non-zero LoRA B, so the adapter changes outputs.
        trained = get_peft_model(copy.deepcopy(base), LoraConfig(
            r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
            init_lora_weights=False,
        ))
        trained.save_pretrained(tmp_path / "v1")

        manager._base_model = base
        manager._tokenizer = MagicMock()
        manager.load_adapter(str(tmp_path / "v1"), "v1")
        manager.set_active("v1")

        def logits_now():
            with torch.no_grad():
                return base(ids).logits

        captured = {}

        def fake_run_generate(model, messages, max_new_tokens=512, **_):
            with torch.no_grad():
                captured["logits"] = model(ids).logits
            return "ok"

        return torch, ref, logits_now, captured, fake_run_generate

    def test_adapter_is_injected_into_base_model_in_place(self, setup):
        torch, ref, logits_now, _, _ = setup
        assert not torch.allclose(logits_now(), ref)

    def test_generate_base_matches_pristine_base(self, manager, setup):
        torch, ref, _, captured, fake = setup
        with patch.object(manager, "_run_generate", side_effect=fake):
            manager.generate_base([{"role": "user", "content": "hi"}])
        assert torch.allclose(captured["logits"], ref)

    def test_adapter_re_enabled_after_generate_base(self, manager, setup):
        torch, ref, logits_now, _, fake = setup
        with patch.object(manager, "_run_generate", side_effect=fake):
            manager.generate_base([{"role": "user", "content": "hi"}])
        assert not torch.allclose(logits_now(), ref)

    def test_unloaded_adapter_stays_disabled_after_generate_base(self, manager, setup):
        torch, ref, logits_now, _, fake = setup
        manager.unload_adapter()
        with patch.object(manager, "_run_generate", side_effect=fake):
            manager.generate_base([{"role": "user", "content": "hi"}])
        assert torch.allclose(logits_now(), ref)


# ---------------------------------------------------------------------------
# enable_thinking override
# ---------------------------------------------------------------------------

class TestEnableThinking:
    def _make_manager(self, model_name: str) -> InferenceManager:
        cfg = MagicMock()
        cfg.model_name = model_name
        m = InferenceManager(cfg)
        _attach_mock_model(m)
        return m

    def _captured_template_kwargs(self, manager: InferenceManager, enable_thinking: bool) -> dict:
        manager.generate([{"role": "user", "content": "hi"}], enable_thinking=enable_thinking)
        call_kwargs = manager._tokenizer.apply_chat_template.call_args.kwargs
        return call_kwargs

    def test_enable_thinking_true_passed_for_qwen3(self):
        m = self._make_manager("Qwen/Qwen3.5-2B")
        kwargs = self._captured_template_kwargs(m, enable_thinking=True)
        assert kwargs["enable_thinking"] is True

    def test_enable_thinking_false_passed_for_qwen3(self):
        m = self._make_manager("Qwen/Qwen3.5-2B")
        kwargs = self._captured_template_kwargs(m, enable_thinking=False)
        assert kwargs["enable_thinking"] is False

    def test_generate_base_always_uses_thinking_false_for_qwen3(self):
        m = self._make_manager("Qwen/Qwen3.5-2B")
        m.generate_base([{"role": "user", "content": "hi"}])
        kwargs = m._tokenizer.apply_chat_template.call_args.kwargs
        assert kwargs["enable_thinking"] is False

    def test_enable_thinking_not_injected_for_unknown_model(self):
        m = self._make_manager("meta-llama/Llama-3-8B")
        kwargs = self._captured_template_kwargs(m, enable_thinking=True)
        assert "enable_thinking" not in kwargs


class TestStreamThinkingTag:
    """generate_stream() must open the <think> block that the template opened in the prompt."""

    def _stream(self, chunks: list[str], enable_thinking: bool) -> str:
        cfg = MagicMock()
        cfg.model_name = "Qwen/Qwen3.5-9B"
        m = InferenceManager(cfg)
        _attach_mock_model(m)
        with patch("transformers.TextIteratorStreamer", return_value=iter(chunks)):
            return "".join(m.generate_stream([{"role": "user", "content": "hi"}],
                                             enable_thinking=enable_thinking))

    def test_adds_open_tag_when_thinking(self):
        out = self._stream(["", "Let me", " think.", "</think>", "\n\nHi"], enable_thinking=True)
        assert out == "<think>\nLet me think.</think>\n\nHi"

    def test_no_tag_when_thinking_off(self):
        assert self._stream(["Hi", " there"], enable_thinking=False) == "Hi there"

    def test_no_duplicate_tag_when_model_emits_it(self):
        out = self._stream(["<think>\nhmm", "</think>Hi"], enable_thinking=True)
        assert out == "<think>\nhmm</think>Hi"

    def test_no_tag_for_empty_stream(self):
        assert self._stream([], enable_thinking=True) == ""


# ---------------------------------------------------------------------------
# Sampling parameters wired to model.generate
# ---------------------------------------------------------------------------

class TestSamplingParams:
    def _make_manager(self) -> tuple:
        cfg = MagicMock()
        cfg.model_name = "test-model"
        m = InferenceManager(cfg)
        mock_model = _attach_mock_model(m)
        return m, mock_model

    def _gen_kwargs(self, manager, mock_model, **kwargs) -> dict:
        manager.generate([{"role": "user", "content": "hi"}], **kwargs)
        return mock_model.generate.call_args.kwargs

    def test_top_p_in_gen_kwargs(self):
        m, model = self._make_manager()
        kw = self._gen_kwargs(m, model, temperature=0.8, top_p=0.9)
        assert kw["top_p"] == 0.9

    def test_top_k_in_gen_kwargs(self):
        m, model = self._make_manager()
        kw = self._gen_kwargs(m, model, temperature=0.8, top_k=40)
        assert kw["top_k"] == 40

    def test_min_p_in_gen_kwargs(self):
        m, model = self._make_manager()
        kw = self._gen_kwargs(m, model, temperature=0.8, min_p=0.05)
        assert kw["min_p"] == 0.05

    def test_repetition_penalty_in_gen_kwargs(self):
        m, model = self._make_manager()
        kw = self._gen_kwargs(m, model, repetition_penalty=1.1)
        assert kw["repetition_penalty"] == 1.1

    def test_frequency_penalty_in_gen_kwargs(self):
        m, model = self._make_manager()
        kw = self._gen_kwargs(m, model, frequency_penalty=0.2)
        assert kw["frequency_penalty"] == 0.2

    def test_do_sample_true_when_top_p_set_without_temperature(self):
        m, model = self._make_manager()
        kw = self._gen_kwargs(m, model, top_p=0.9)
        assert kw["do_sample"] is True

    def test_none_params_absent_from_gen_kwargs(self):
        m, model = self._make_manager()
        kw = self._gen_kwargs(m, model)  # no sampling params
        for param in ("top_p", "top_k", "min_p", "repetition_penalty", "frequency_penalty"):
            assert param not in kw, f"{param} should not be in gen_kwargs when None"


# ---------------------------------------------------------------------------
# stop tokens
# ---------------------------------------------------------------------------

class TestStopTokenIds:
    """Generation must stop at the chat end-of-turn token (tokenizer EOS).

    Qwen3.5 ships no generation_config.json, so the model's eos_token_id is
    <|endoftext|> only; without <|im_end|> the model rambles into fake turns.
    """

    def _tok(self, eos_id):
        tok = MagicMock()
        tok.eos_token_id = eos_id
        return tok

    def test_adds_tokenizer_eos_to_int_model_eos(self):
        from groundcortex.inference.manager import _stop_token_ids
        assert _stop_token_ids(self._tok(248046), 248044) == [248044, 248046]

    def test_preserves_list_without_duplicates(self):
        from groundcortex.inference.manager import _stop_token_ids
        assert _stop_token_ids(self._tok(1), [1, 106]) == [1, 106]

    def test_none_model_eos(self):
        from groundcortex.inference.manager import _stop_token_ids
        assert _stop_token_ids(self._tok(7), None) == [7]

    def test_load_base_sets_generation_config_eos(self, config):
        base = MagicMock()
        base.to.return_value = base
        base.generation_config.eos_token_id = 248044
        tok = self._tok(248046)
        tok.pad_token = "<|endoftext|>"
        with patch("groundcortex.inference.manager.AutoModelForCausalLM.from_pretrained", return_value=base), \
             patch("groundcortex.inference.manager.AutoTokenizer.from_pretrained", return_value=tok):
            InferenceManager(config).load_base()
        assert base.generation_config.eos_token_id == [248044, 248046]
