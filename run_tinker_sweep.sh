#!/bin/bash
# Full HP sweep for all 7 Tinker models
# Grid: 3 LRs x 2 LoRA ranks = 6 runs per model, 42 runs total
# Results saved to ./sweep_results/
python run_sweep.py
