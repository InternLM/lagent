import sys
from types import ModuleType, SimpleNamespace
from unittest import TestCase, mock


class _FakeTokenizer:
    pad_token_id = 0
    eos_token = '</s>'
    pad_token = None


class _FakeModel:
    def eval(self):
        return self


def _install_fake_transformers(from_pretrained_tokenizer, from_pretrained_model=None):
    transformers = ModuleType('transformers')
    generation = ModuleType('transformers.generation')
    generation_utils = ModuleType('transformers.generation.utils')

    class AutoTokenizer:
        from_pretrained = staticmethod(from_pretrained_tokenizer)

    class AutoModel:
        from_pretrained = staticmethod(from_pretrained_model or (lambda *a, **k: _FakeModel()))

    class AutoModelForCausalLM:
        from_pretrained = staticmethod(from_pretrained_model or (lambda *a, **k: _FakeModel()))

    class GenerationConfig:
        pad_token_id = 0

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return cls()

    class LogitsProcessorList(list):
        pass

    class StoppingCriteriaList(list):
        pass

    transformers.AutoTokenizer = AutoTokenizer
    transformers.AutoModel = AutoModel
    transformers.AutoModelForCausalLM = AutoModelForCausalLM
    generation.GenerationConfig = GenerationConfig
    generation_utils.LogitsProcessorList = LogitsProcessorList
    generation_utils.StoppingCriteriaList = StoppingCriteriaList
    transformers.generation = generation
    transformers.generation.utils = generation_utils
    modules = {
        'transformers': transformers,
        'transformers.generation': generation,
        'transformers.generation.utils': generation_utils,
        'torch': SimpleNamespace(float16='fp16'),
    }
    return mock.patch.dict(sys.modules, modules)


class TestTrustRemoteCodeAndRevision(TestCase):

    def test_hf_transformer_default_keeps_trust_remote_code_true(self):
        captured = {}

        def fake_from_pretrained(path, **kwargs):
            captured['kwargs'] = kwargs
            return _FakeTokenizer()

        with _install_fake_transformers(fake_from_pretrained):
            from lagent.llms.huggingface import HFTransformer
            HFTransformer(path='dummy/model', tokenizer_only=True)

        self.assertTrue(captured['kwargs']['trust_remote_code'])
        self.assertNotIn('revision', captured['kwargs'])

    def test_hf_transformer_forwards_disabled_trust_and_revision(self):
        captured = {}

        def fake_from_pretrained(path, **kwargs):
            captured['kwargs'] = kwargs
            return _FakeTokenizer()

        with _install_fake_transformers(fake_from_pretrained):
            from lagent.llms.huggingface import HFTransformer
            HFTransformer(
                path='dummy/model',
                tokenizer_only=True,
                trust_remote_code=False,
                revision='abc123')

        self.assertFalse(captured['kwargs']['trust_remote_code'])
        self.assertEqual(captured['kwargs']['revision'], 'abc123')

    def test_hf_transformer_kwargs_can_disable_trust_remote_code(self):
        captured = {}

        def fake_from_pretrained(path, **kwargs):
            captured['kwargs'] = kwargs
            return _FakeTokenizer()

        with _install_fake_transformers(fake_from_pretrained):
            from lagent.llms.huggingface import HFTransformer
            HFTransformer(
                path='dummy/model',
                tokenizer_only=True,
                tokenizer_kwargs=dict(trust_remote_code=False))

        self.assertFalse(captured['kwargs']['trust_remote_code'])

    def test_causal_lm_forwards_flags_to_from_pretrained(self):
        captured = {}

        def fake_tok(path, **kwargs):
            return _FakeTokenizer()

        def fake_model(path, **kwargs):
            captured['kwargs'] = kwargs
            return _FakeModel()

        with _install_fake_transformers(fake_tok, fake_model):
            from lagent.llms.huggingface import HFTransformerCasualLM
            HFTransformerCasualLM(
                path='dummy/model',
                trust_remote_code=False,
                revision='def456',
                model_kwargs=dict())

        self.assertFalse(captured['kwargs']['trust_remote_code'])
        self.assertEqual(captured['kwargs']['revision'], 'def456')

    def test_vllm_model_forwards_flags(self):
        captured = {}

        class FakeLLM:
            def __init__(self, **kwargs):
                captured['kwargs'] = kwargs

        fake_vllm = SimpleNamespace(LLM=FakeLLM)
        with mock.patch.dict(sys.modules, {'vllm': fake_vllm}):
            from lagent.llms.vllm_wrapper import VllmModel
            VllmModel(
                path='dummy/model',
                trust_remote_code=False,
                revision='ghi789')

        self.assertEqual(captured['kwargs']['model'], 'dummy/model')
        self.assertFalse(captured['kwargs']['trust_remote_code'])
        self.assertEqual(captured['kwargs']['revision'], 'ghi789')

    def test_async_vllm_model_forwards_flags(self):
        captured = {}

        class FakeEngineArgs:
            def __init__(self, **kwargs):
                captured['kwargs'] = kwargs

        class FakeEngine:
            @classmethod
            def from_engine_args(cls, engine_args):
                return cls()

        fake_vllm = SimpleNamespace(
            AsyncEngineArgs=FakeEngineArgs, AsyncLLMEngine=FakeEngine)
        with mock.patch.dict(sys.modules, {'vllm': fake_vllm}):
            from lagent.llms.vllm_wrapper import AsyncVllmModel
            AsyncVllmModel(
                path='dummy/model',
                trust_remote_code=False,
                revision='jkl012')

        self.assertEqual(captured['kwargs']['model'], 'dummy/model')
        self.assertFalse(captured['kwargs']['trust_remote_code'])
        self.assertEqual(captured['kwargs']['revision'], 'jkl012')

    def test_vllm_cfg_can_disable_trust_remote_code(self):
        captured = {}

        class FakeLLM:
            def __init__(self, **kwargs):
                captured['kwargs'] = kwargs

        fake_vllm = SimpleNamespace(LLM=FakeLLM)
        with mock.patch.dict(sys.modules, {'vllm': fake_vllm}):
            from lagent.llms.vllm_wrapper import VllmModel
            VllmModel(
                path='dummy/model',
                vllm_cfg=dict(trust_remote_code=False))

        self.assertFalse(captured['kwargs']['trust_remote_code'])

