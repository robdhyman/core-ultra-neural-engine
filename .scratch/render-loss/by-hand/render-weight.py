"""By hand: the render weight the rule of records/milestones/S5.md gives.

Reads the loss log of the run of `configs/train/tiny-render-probe-v1.json`
and prints the median, over steps 201 to 300, of the structure loss's
gradient norm divided by the render loss's, and the power of ten nearest it.

    uv run python .scratch/render-loss/by-hand/render-weight.py records/training/<run>.loss.jsonl
"""

import json
import math
import statistics
import sys

lines = [json.loads(line) for line in open(sys.argv[1])]
late = [line for line in lines if 201 <= line["step"] <= 300]
ratios = [line["structure_gradient_norm"] / line["render_gradient_norm"] for line in late if line["render_gradient_norm"] > 0]
median = statistics.median(ratios)
print(f"steps 201 to 300: {len(late)} lines, {len(late) - len(ratios)} with a render gradient of zero")
print(f"structure gradient norm, median {statistics.median(line['structure_gradient_norm'] for line in late):.4f}")
print(f"render gradient norm, median {statistics.median(line['render_gradient_norm'] for line in late):.4f}, least {min(line['render_gradient_norm'] for line in late):.4f}, largest {max(line['render_gradient_norm'] for line in late):.4f}")
print(f"ratio, median {median:.4f}; nearest power of ten {10.0 ** round(math.log10(median)):g}")
