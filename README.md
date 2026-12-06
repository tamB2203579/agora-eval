# Agora Evaluation

This repository contains the evaluation pipeline and experimental results for Agora, a multi-agent requirements engineering platform that uses stakeholder conversations and a temporal knowledge graph to produce software requirements specifications (SRS). It evaluates Agora, its ablations and baseline systems on actor and use-case modelling, SRS generation and requirements elicitation. The platform implementation is available in the [original Agora repository](https://github.com/tamB2203579/sdlc-simulation-platform).

Agora is compared with three baselines: MetaGPT, iReDev, and Agent4RE. See the [README file in vendor](vendor/README.md) to know the setup.

## Datasets

- **5-RMC (Five Requirement Modeling Cases)** contains five classic requirements modelling cases with requirements descriptions and reference modelling elements, used here to evaluate actor and use-case Precision, Recall and F1. Source: [UCD-LLM repository](https://github.com/UCD-LLM/UCD-LLM).
- **RE-E2E** provides project summaries paired with human-written SRS documents. This repository uses the 29 IEEE 830-1998 cases for SRS generation evaluation. Sources: [RE-E2E dataset](https://doi.org/10.5281/zenodo.22815961), [Agent4RE source repository](https://github.com/markustyj/Agent4RE_ASE-2026).
- **ReqElicitBench (ReqElicitGym)** contains 101 website requirements scenarios with initial and implicit requirements. The reported experiments use 10 selected cases for artifact-level implicit-requirement coverage and scope evaluation. Sources: [ReqElicitBench repository](https://github.com/jdm4pku/ReqElicitBench), [original dataset](https://github.com/jdm4pku/ReqElicitBench/blob/main/ReqElicitGym/data/test.json).

## Results

<a href="assets/modelling.svg"><img src="assets/modelling.svg" alt="Requirements modelling results" width="100%"></a>

*Figure 1. Actor and use-case Precision, Recall and F1 on 5-RMC, with weighted and macro overall F1 across the compared methods.*

<a href="assets/srs_generation.svg"><img src="assets/srs_generation.svg" alt="SRS generation results" width="100%"></a>

*Figure 2. SRS generation results on RE-E2E using text and semantic similarity metrics and LLM judge scores for completeness, correctness and consistency on a 1–4 scale.*

<a href="assets/elicitation.svg"><img src="assets/elicitation.svg" alt="Requirements elicitation results" width="100%"></a>

*Figure 3. Artifact-level requirements elicitation results on the selected ReqElicitBench cases using IRE, Latent Precision, Latent F1 and Scope Precision.*

<a href="assets/token_usage.svg"><img src="assets/token_usage.svg" alt="Token usage" width="100%"></a>

*Figure 4. Mean total token usage per case, in thousands of tokens, across the baseline and Agora variants.*

<a href="assets/inference_time.svg"><img src="assets/inference_time.svg" alt="Cumulative API time" width="100%"></a>

*Figure 5. Mean cumulative API time per case, in seconds, across the baseline and Agora variants.*

<a href="assets/cost_summary.svg"><img src="assets/cost_summary.svg" alt="Cost summary" width="100%"></a>

*Figure 6. Output tokens, total tokens, API time and monetary cost for Agora and its ablations.*

<a href="assets/pareto.svg"><img src="assets/pareto.svg" alt="Macro F1 versus token usage" width="100%"></a>

*Figure 7. Requirements modelling macro F1 against mean total token usage, showing the trade-off between modelling quality and token consumption.*

Across the reported experiments, Agora achieves the highest overall modelling F1 and the highest text and semantic similarity scores for SRS generation among the compared methods. It also improves Latent Precision, Latent F1 and Scope Precision over Single-LLM, while IRE is slightly lower and LLM judge scores show no consistent advantage. These gains require more tokens and cumulative API time than Single-LLM and the simpler ablations, while consuming substantially fewer resources than Free-Chat OASIS. The results demonstrate Agora's modelling and requirement precision gains alongside their computational cost.
