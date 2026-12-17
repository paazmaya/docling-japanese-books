# Unlimited-SVG worker

This directory is an intentionally isolated runtime for
`baidu/Unlimited-SVG`. Its pinned Torch and Transformers versions must not be
installed into the main project environment.

The worker supports the official x86-64 Linux, NVIDIA CUDA, BF16-capable path.
Create it from the repository root with:

```bash
uv sync --project workers/unlimited_svg --python 3.12
```

The main application starts this environment's Python automatically when
processing is invoked with `--svg`. The first conversion downloads the model
at the reviewed `config.svg.model_revision` into the normal Hugging Face cache.
Remote custom model code remains disabled until `config.svg.trust_remote_code`
is explicitly enabled. To use a different environment or script, set
`config.svg.worker_python` and `config.svg.worker_script`.
