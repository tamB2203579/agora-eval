# Baseline setup

Run these commands from the `agora-eval` root with Git and Conda installed.
Remove `.gitkeep` from the placeholder folders before cloning.

## Clone

```console
git clone https://github.com/foundationagents/metagpt.git vendor/metagpt
git clone https://github.com/jdm4pku/iReDev.git vendor/iReDev
git clone https://github.com/markustyj/Agent4RE_ASE-2026.git vendor/agent4re
```

## Setup

```console
# MetaGPT
conda create -n eval-metagpt python=3.11 pip -y
conda run -n eval-metagpt python -m pip install -e . -e vendor/metagpt

# iReDev
conda create -n eval-iredev python=3.11 pip -y
conda run -n eval-iredev python -m pip install -e . anthropic tiktoken google-generativeai pyyaml

# AGENT4RE
conda create -n eval-agent4re python=3.11 pip -y
conda run -n eval-agent4re python -m pip install -e . -r vendor/agent4re/requirements.txt litellm
```

Set `LLM_BASE_URL` and `LLM_API_KEY` in `agora-eval/.env` before running evaluation.
