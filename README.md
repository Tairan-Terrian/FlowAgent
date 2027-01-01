# Tools as Continuous Flow for Evolving Agentic Reasoning

<p align="center">
  <a href="https://github.com/Tairan-Terrian/FlowAgent"><img src="https://img.shields.io/badge/Code-GitHub-181717?logo=github" alt="GitHub"></a>
  <img src="https://img.shields.io/badge/NeurIPS-2026%20Accepted-b31b1b" alt="NeurIPS 2026 Accepted">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-what-is-FlowAgent">Overview</a> ·
  <a href="#-citation">Citation</a>
</p>

> **🎉🎉🎉🎉 Our FlowAgent has been Accepted at NeurIPS 2026. 🎉🎉🎉🎉**

📄 **Paper:** [Tools as Continuous Flow for Evolving Agentic Reasoning](https://arxiv.org/abs/2605.07339)

👥 **Authors:** Tairan Huang, Siyu Shang, Qiang Chen, Xiu Su, Yi Chen.

FlowAgent helps an LLM choose the next executable tool call in a long-horizon task. A flow-matching planner proposes a state-conditioned prior, the LLM turns that signal into a strict JSON action, and a grounding layer fills arguments from the current tool state and feedback.

## 🖼️ Method at a glance

<p align="center">
  <img src="figures/framework.png" alt="FlowAgent framework" width="100%">
</p>

<p align="center"><em>How planning, execution, grounding, and stopping fit together.</em></p>


## ✨ What is FlowAgent?

- 🧭 **Plan globally:** a continuous flow-matching prior represents useful tool paths.
- 🤖 **Execute locally:** an LLM emits the next tool call or a stop decision as JSON.
- 🔗 **Stay executable:** state and tool-result grounding fills valid arguments.
- 🛡️ **Handle hard decisions:** a conservative selector covers DB-backed retail operations.

## 🚀 Quick start

### 1. Install

The commands below use Bash, Git, and Python 3.12.

```bash
git clone https://github.com/Tairan-Terrian/FlowAgent.git
cd FlowAgent
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Prepare the data

On first use, FlowAgent downloads the tools and data from a pinned revision of τ²-bench. It checks task IDs, tool definitions, and retail selector inputs across all three splits. This step requires no GPU or model weights.

```bash
python scripts/run_flowagent.py --prepare-only
```

### 3. Run the main experiment

Choose one backbone on a Linux system with CUDA, NCCL, and BF16-capable GPUs. FlowAgent trains the LoRA executor using the included flow-matching hints, trains the retail selector, then evaluates the development and test splits.

**Qwen2.5-7B-Instruct · 3 GPUs**

```bash
python scripts/run_flowagent.py --backbone qwen
```

**Llama-3.2-3B-Instruct · 2 GPUs**

```bash
python scripts/run_flowagent.py --backbone llama
```

The runner loads the selected model from Hugging Face by default. Pass `--model-path /path/to/model` to use local weights. To skip executor training, pass `--adapter-dir /path/to/adapter` with a matching LoRA adapter.

Results are saved under `outputs/flowagent/<backbone>/`. See `test/summary.json` for aggregate metrics and `test/details.jsonl` for individual decisions.

## 📜 Citation

Please cite the paper using its verified arXiv metadata:

```bibtex
@misc{huang2026toolscontinuousflowevolving,
  title = {Tools as Continuous Flow for Evolving Agentic Reasoning},
  author = {Tairan Huang and Siyu Shang and Qiang Chen and Xiu Su and Yi Chen},
  year = {2026},
  eprint = {2605.07339},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2605.07339}
}
```
