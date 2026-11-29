"""The longest list each design holds (issue #11, by hand, before the full configuration was written).

    uv run python .scratch/full-dataset/by-hand/longest_list.py

For each content length, layout family and visual preset of the pilot
configuration, and each of its five viewport sizes: the largest n for which a
session of n creates, an open and an edit passes the validators in every
state, under two seeds. 0 means not even one document fits with that content.
It takes some minutes.
"""
import json, random, collections, sys
from core_ultra import generator, scripted_session
cfg = generator.load_config('configs/data/pilot-v2.json')
order = list(cfg.viewports)
out = {}
for length in cfg.content_lengths:
    content = cfg.content_lengths[length]
    for fam in cfg.layout_families:
        for pre in cfg.visual_presets:
            family = cfg.layout.family(fam); preset = cfg.design.preset(pre)
            best = {}
            for vp in order:
                fits = 0
                for n in range(1, 22):
                    ok = True
                    for seed in ('a', 'b'):
                        moments = list(scripted_session.run(['create']*n + ['open', 'edit'], content, random.Random(f'{seed}/{fam}/{pre}/{n}')))
                        got, refused = generator._fit(moments, family, preset, [vp], collections.Counter(), cfg.layout.least_text_inset)
                        if got is None: ok = False; break
                    if not ok: break
                    fits = n
                best[f'{vp[0]:g}x{vp[1]:g}'] = fits
            out[(length, fam, pre)] = best
            print(length, fam, pre, best, flush=True)
