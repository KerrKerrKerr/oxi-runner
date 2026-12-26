# oxi-runner — Model Weights Mirror (`weights` branch)

Optional Git LFS mirror of the MIT-licensed Terrain Diffusion 30 m weight bundle
for [`KerrKerrKerr/oxi-runner`](https://github.com/KerrKerrKerr/oxi-runner)
(primary host: [`BurntSynapse/oxi-terrain-diffusion`](https://huggingface.co/BurntSynapse/oxi-terrain-diffusion) on Hugging Face).

This branch is intentionally kept separate from `master` so normal clones of
`oxi-runner` do not download ~167 MB of model weights.

## Download via Git LFS

```bash
git lfs install
git clone --branch weights --single-branch --depth 1 https://github.com/KerrKerrKerr/oxi-runner.git ./weights
cd weights && sha256sum -c SHA256SUMS
```

Then run `oxi-runner`:

```bash
oxi-runner serve --model-dir ./weights --seed 12345
```

## License

MIT License — see [`LICENSE`](LICENSE). Based on Terrain Diffusion
(`xandergos/terrain-diffusion-30m`, MIT, Copyright (c) 2025 Alexander Goslin).
