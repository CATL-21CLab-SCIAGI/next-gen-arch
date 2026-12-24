# next-gen-arch

Source code for language-model architecture experiments, custom TileLang kernels, pretraining, post-training, and evaluation harnesses.

## Layout

- `src/archlab/architectures`: model definitions, attention/loop modules, quantization, and decode kernels.
- `src/archlab/optimizers`: optimizer implementations.
- `src/archlab/data`: streaming dataset readers and data-processing utilities.
- `src/archlab/training`: training entry points and experiment utilities.
- `src/archlab/evaluation`: evaluation harnesses, verifiers, and publication checks.
- `scripts`: environment preparation scripts.
- `tests`: unit and integration tests.
- `third_party/verl`: pinned upstream RL framework submodule.

## Install

```bash
pip install -e ".[dev]"
```

## Test

```bash
pytest
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
