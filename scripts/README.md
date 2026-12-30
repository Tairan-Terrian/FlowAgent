# Scripts

The scripts are grouped by role rather than by package module.

## FM Planner And Decoder

- `train_fm_model.py`
- `train_fm_next_tool_prior.py`
- `decode_fm_nearest_path.py`
- `train_fm_path_decoder.py`
- `train_fm_ar_decoder.py`
- `train_fm_pointer_decoder.py`
- `train_fm_tool_reranker.py`

## LLM Executor

- `train_fm_prefix_sft.py`
- `run_fm_prefix_sft_generation.py`
- `convert_sft_predictions.py`

## Grounding And Closed-Loop Evaluation

- `ground_replan_predictions.py`
- `evaluate_replan_execution.py`
- `evaluate_plans.py`
- `summarize_closed_loop_by_decision.py`
