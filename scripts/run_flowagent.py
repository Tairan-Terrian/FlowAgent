import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from run_telecom_tool_traces import load_domain_tools, raw_tau2_item, read_jsonl


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SFT = DATA / "replan_sft" / "compact_v4_ci_state_hint"
SELECTOR = DATA / "retail_decision"
TOOLS = DATA / "benchmark" / "tools.jsonl"
TASKS = DATA / "benchmark" / "tasks.jsonl"
TAU2 = DATA / "raw" / "tau2-bench" / "repo"
REVISION = "ada8e512e0f194685bb54c23bf5ef2819b27fb1e"


def prepare_tau2():
    if not TAU2.exists():
        TAU2.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TAU2.parent) as tmp:
            checkout = Path(tmp) / "repo"
            subprocess.run(["git", "init", "-q", checkout], check=True)

            def git(*args):
                subprocess.run(["git", *args], cwd=checkout, check=True)

            git("remote", "add", "origin", "https://github.com/sierra-research/tau2-bench.git")
            git("sparse-checkout", "set", "--no-cone", "/LICENSE", "/src/tau2/",
                "/data/tau2/domains/retail/db.json", "/data/tau2/domains/retail/tasks.json",
                "/data/tau2/domains/telecom/db.toml", "/data/tau2/domains/telecom/tasks.json",
                "/data/tau2/domains/telecom/tasks_full.json", "/data/tau2/domains/telecom/tasks_small.json")
            git("fetch", "-q", "--depth=1", "--filter=blob:none", "origin", REVISION)
            git("checkout", "-q", "--detach", REVISION)
            checkout.rename(TAU2)
    if (TAU2 / ".git").exists():
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=TAU2, text=True).strip()
        if revision != REVISION:
            raise RuntimeError(f"Expected tau2 {REVISION} at {TAU2}, found {revision}")
    os.environ["TAU2_DATA_DIR"] = str(TAU2 / "data")


def check_inputs():
    tasks = {row["task_id"]: row for row in read_jsonl(TASKS)}
    domains = {name: load_domain_tools(name)[1] for name in ("retail", "telecom")}
    for tool in read_jsonl(TOOLS):
        if not hasattr(domains[tool["domain"]], tool["name"]):
            raise ValueError(tool["tool_id"])
    for split in ("train", "dev", "test"):
        rows = read_jsonl(SFT / f"{split}.jsonl")
        ids = {row["id"] for row in rows}
        if not rows or len(ids) != len(rows):
            raise ValueError(f"Empty split or duplicate IDs in {split}")
        retail = set()
        for row in rows:
            meta = row["metadata"]
            task = tasks[meta["task_id"]]
            raw = raw_tau2_item(task)
            if task["domain"] != meta["domain"] or str(raw.get("id")) != task["task_id"].rsplit("::", 1)[-1]:
                raise ValueError(task["task_id"])
            if task["domain"] == "retail":
                retail.add(row["id"])
        records = read_jsonl(SELECTOR / f"{split}.jsonl")
        if len(records) != len(retail) or {row["id"] for row in records} != retail:
            raise ValueError(f"Selector IDs do not match {split}")
        print(f"{split}: {len(ids)}", flush=True)


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=["qwen", "llama"], default="qwen")
    parser.add_argument("--model-path")
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    prepare_tau2()
    check_inputs()
    if args.prepare_only:
        return

    qwen = args.backbone == "qwen"
    model = args.model_path or ("Qwen/Qwen2.5-7B-Instruct" if qwen else "meta-llama/Llama-3.2-3B-Instruct")
    if Path(model).is_dir():
        model = str(Path(model).resolve())
    out = ROOT / "outputs" / "flowagent" / args.backbone
    if args.adapter_dir:
        adapter = args.adapter_dir.resolve()
    else:
        workers, batch, accum = (3, 2, 4) if qwen else (2, 1, 8)
        run("-m", "torch.distributed.run", "--standalone", "--nproc-per-node", workers,
            "scripts/train_fm_prefix_sft.py", "--no-prefix", "--model-path", model,
            "--data-dir", SFT, "--out-dir", out / "executor", "--epochs", 1,
            "--batch-size", batch, "--grad-accum", accum, "--lr", "1e-4",
            "--max-length", 2048, "--lora-r", 4, "--lora-alpha", 8, "--dtype", "bf16")
        adapter = out / "executor" / "final"

    run("scripts/train_retail_decision_selector.py", "--data-dir", SELECTOR, "--out-dir", out / "selector")
    for split in ("dev", "test"):
        data = SFT / f"{split}.jsonl"
        dest = out / split
        dest.mkdir(parents=True, exist_ok=True)
        run("scripts/run_fm_prefix_sft_generation.py", "--model-path", model, "--adapter-dir", adapter,
            "--no-prefix", "--data", data, "--tools", TOOLS, "--max-new-tokens", 256 if qwen else 192,
            "--out-raw", dest / "raw.jsonl", "--out-pred", dest / "pred.jsonl",
            "--summary-out", dest / "generation.json", "--model-name", f"flowagent_{args.backbone}")
        run("scripts/apply_retail_selector.py", "--data", data, "--pred", dest / "pred.jsonl",
            "--selector-pred", out / "selector" / f"{split}.pred.jsonl",
            "--selector-threshold", 0.9, "--out", dest / "selected.jsonl")
        run("scripts/ground_replan_predictions.py", "--data", data,
            "--pred", dest / "selected.jsonl", "--out", dest / "grounded.jsonl")
        run("scripts/evaluate_replan_execution.py", "--data", data, "--tasks", TASKS,
            "--pred", dest / "grounded.jsonl", "--result-grounding",
            "--out-details", dest / "details.jsonl", "--summary-out", dest / "summary.json")


if __name__ == "__main__":
    main()
