"""Typed pipeline configuration (YAML -> PipelineConfig) and environment settings."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from video_captioning.config import ConfigError, PipelineConfig
from video_captioning.inference import ModelConfigError, load_model_config
from video_captioning.inference import ModelSettings
from video_captioning.preprocessing import (
    EncodingConfig,
    PreprocessingConfig,
    PruningConfig,
    ReadingConfig,
    SamplingConfig,
)

FULL_YAML = """
preprocessing:
  reading:
    max_dim: 384
  sampling:
    method: uniform
    fps: 2.0
    max_frames: 16
    context_frames: 2
    seed: 7
  pruning:
    threshold: 8.0
  encoding:
    upload_mode: frames
    grid_cols: 2
    grid_rows: 3
inference:
  analysis:
    provider: Fireworks
    model: accounts/fireworks/models/test-vlm
    temperature: 0.1
    max_tokens: 900
    timeout_seconds: 45
    prompt: concise_factual
  captions:
    provider: fireworks
    model: accounts/fireworks/models/default-caption
    temperature: 0.2
    max_tokens: 400
    styles:
      formal: {}
      sarcastic:
        provider: openrouter
        model: creative-caption
        temperature: null
execution:
  max_download_workers: 1
  max_preprocess_workers: 2
  max_inference_workers: 4
"""


def _write(tmpdir: str, text: str) -> Path:
    path = Path(tmpdir) / "pipeline.yaml"
    path.write_text(text, encoding="utf-8")
    return path


class PipelineConfigTests(unittest.TestCase):
    def test_loads_full_yaml_into_component_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = PipelineConfig.from_yaml(_write(tmpdir, FULL_YAML))

        self.assertEqual(
            cfg.preprocessing,
            PreprocessingConfig(
                reading=ReadingConfig(max_dim=384),
                sampling=SamplingConfig(
                    method="uniform", fps=2.0, max_frames=16, context_frames=2, seed=7
                ),
                pruning=PruningConfig(threshold=8.0),
                encoding=EncodingConfig(upload_mode="frames", grid_cols=2, grid_rows=3),
            ),
        )
        analysis = cfg.inference.analysis
        self.assertEqual((analysis.provider, analysis.prompt), ("fireworks", "concise_factual"))
        self.assertEqual(analysis.stage().max_tokens, 900)
        self.assertNotIn("prompt", analysis.stage().model_dump())
        self.assertEqual(
            (cfg.execution.max_download_workers, cfg.execution.max_preprocess_workers,
             cfg.execution.max_inference_workers),
            (1, 2, 4),
        )

    def test_style_overrides_replace_only_the_given_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            captions = PipelineConfig.from_yaml(_write(tmpdir, FULL_YAML)).inference.captions

        formal = captions.model_for_style("formal")
        sarcastic = captions.model_for_style("sarcastic")
        self.assertEqual(captions.configured_styles(), ["formal", "sarcastic"])
        self.assertEqual(
            (formal.provider, formal.model, formal.temperature, formal.max_tokens),
            ("fireworks", "accounts/fireworks/models/default-caption", 0.2, 400),
        )
        # An explicit null resets the inherited value; omitted keys are inherited.
        self.assertEqual(
            (sarcastic.provider, sarcastic.model, sarcastic.temperature, sarcastic.max_tokens),
            ("openrouter", "creative-caption", None, 400),
        )
        # Styles outside the mapping use the captions defaults.
        self.assertEqual(captions.model_for_style("humorous_tech"), captions.stage())
        self.assertEqual(hash(formal), hash(captions.stage()))

    def test_empty_and_partial_files_use_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            empty = PipelineConfig.from_yaml(_write(tmpdir, ""))
            partial = PipelineConfig.from_yaml(
                _write(tmpdir, "preprocessing:\n  sampling:\n    fps: 0.5\n")
            )
        self.assertEqual(empty, PipelineConfig())
        self.assertEqual(partial.preprocessing.sampling.fps, 0.5)
        self.assertEqual(partial.preprocessing.encoding, PipelineConfig().preprocessing.encoding)
        self.assertEqual(partial.preprocessing.sampling.method, "adaptive")
        self.assertEqual(partial.inference.analysis.prompt, "detailed_chronological")
        self.assertIsNone(partial.inference.captions.configured_styles())
        self.assertIsNone(partial.inference.analysis.provider)

    def test_invalid_values_are_rejected_with_their_location(self) -> None:
        cases = {
            "preprocessing:\n  encoding:\n    upload_mode: video\n": "preprocessing.encoding.upload_mode",
            "preprocessing:\n  sampling:\n    method: fancy\n": "preprocessing.sampling.method",
            "preprocessing:\n  strategy: smart\n": "strategy -> sampling.method",
            "preprocessing:\n  encoding:\n    max_dim: 384\n": "encoding.max_dim -> reading.max_dim",
            "preprocessing:\n  sampling:\n    prune_threshold: 5\n": "pruning.threshold",
            "preprocessing:\n  sampling:\n    fps: .inf\n": "preprocessing.sampling.fps",
            "preprocessing:\n  pruning:\n    threshold: .nan\n": "preprocessing.pruning.threshold",
            "preprocessing:\n  reading:\n    max_dim: 8\n": "preprocessing.reading.max_dim",
            "preprocessing:\n  sampling:\n    seed: -1\n": "preprocessing.sampling.seed",
            "inference:\n  captions:\n    timeout_seconds: .inf\n": "inference.captions.timeout_seconds",
            "preprocessing:\n  sampling:\n    fps: 0\n": "preprocessing.sampling.fps",
            "preprocessing:\n  sampling:\n    max_frames: 0\n": "preprocessing.sampling.max_frames",
            "preprocessing:\n  encoding:\n    grid_cols: 0\n": "preprocessing.encoding.grid_cols",
            "preprocessing:\n  sampling:\n    fps: fast\n": "preprocessing.sampling.fps",
            "inference:\n  analysis:\n    prompt: nope\n": "unknown analysis prompt",
            "inference:\n  analysis:\n    provider: acme\n": "inference.analysis.provider",
            "inference:\n  analysis:\n    temperature: 3\n": "inference.analysis.temperature",
            "inference:\n  captions:\n    styles: [formal, nope]\n": "unknown caption style",
            "inference:\n  captions:\n    styles: [formal, formal]\n": "unique",
            "inference:\n  captions:\n    styles: []\n": "at least one style",
            "inference:\n  captions:\n    styles:\n      formal:\n        tempreature: 1\n": "tempreature",
            "execution:\n  max_inference_workers: 0\n": "execution.max_inference_workers",
            "preprocessing:\n  typo: 1\n": "preprocessing.typo",
            "- just\n- a list\n": "must be a mapping",
            "preprocessing: [\n": "Invalid YAML",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            for text, expected in cases.items():
                with self.subTest(text=text), self.assertRaisesRegex(ConfigError, expected):
                    PipelineConfig.from_yaml(_write(tmpdir, text))

    def test_legacy_layout_and_paths_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            for text in ("input:\n  tasks: x.json\n", "pipeline:\n  fps: 1\n", "vlm:\n  model: m\n"):
                with self.subTest(text=text), self.assertRaisesRegex(ConfigError, "CLI arguments"):
                    PipelineConfig.from_yaml(_write(tmpdir, text))

    def test_validation_needs_no_environment_or_keys(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            for name in ("pipeline.yaml", "pipeline.example.yaml"):
                path = Path(__file__).resolve().parent.parent / "config" / name
                with self.subTest(config=name):
                    self.assertIsInstance(PipelineConfig.from_yaml(path), PipelineConfig)


class ModelSettingsTests(unittest.TestCase):
    def test_reads_env_and_dotenv_with_env_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dotenv = Path(tmpdir) / ".env"
            dotenv.write_text(
                "OPENROUTER_API_KEY=from-file\nOPENROUTER_MODEL=file-model\nMODEL_TIMEOUT_SECONDS=12\n",
                encoding="utf-8",
            )
            env = {"OPENROUTER_API_KEY": " from-env ", "MODEL_MAX_TOKENS": ""}
            with patch.dict(os.environ, env, clear=True):
                settings = ModelSettings.load(dotenv)
        self.assertEqual(settings.openrouter_api_key.get_secret_value(), "from-env")
        self.assertEqual(settings.model_for("openrouter"), "file-model")
        self.assertEqual(settings.model_timeout_seconds, 12)
        self.assertEqual(settings.model_max_tokens, 512)  # empty value -> default
        self.assertNotIn("from-env", repr(settings))

    def test_invalid_numeric_setting_is_rejected(self) -> None:
        with patch.dict(os.environ, {"MODEL_TEMPERATURE": "hot"}, clear=True):
            with self.assertRaises(ValueError):
                ModelSettings(_env_file=None)

    def test_load_model_config_validates_provider_and_keys(self) -> None:
        with patch.dict(os.environ, {"OPENROUTER_MODEL": "m", "OPENROUTER_API_KEY": "   "}, clear=True):
            settings = ModelSettings(_env_file=None)
        with self.assertRaisesRegex(ModelConfigError, "OPENROUTER_API_KEY"):
            load_model_config(settings=settings)
        with self.assertRaisesRegex(ModelConfigError, "Unsupported model provider 'acme'"):
            load_model_config(provider="acme", settings=settings)

        with patch.dict(os.environ, {"FIREWORKS_API_KEY": "fw-secret-value"}, clear=True):
            settings = ModelSettings(_env_file=None)
        config = load_model_config(provider="fireworks", model="m", temperature=0.0, settings=settings)
        self.assertEqual((config.provider, config.api_key, config.temperature), ("fireworks", "fw-secret-value", 0.0))
        self.assertTrue(config.base_url.startswith("https://api.fireworks.ai"))
        self.assertNotIn("fw-secret-value", repr(config))


if __name__ == "__main__":
    unittest.main()
