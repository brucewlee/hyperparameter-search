#!/bin/bash
# Full HP sweep for all 5 OpenAI models
# Grid: 3 LR multipliers x 3 batch sizes = 9 runs per model, 45 runs total
# Results saved to ./sweep_results/
python run_oai_sweep.py
