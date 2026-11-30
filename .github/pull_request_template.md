<!-- PR title convention: <type>: <module> <summary> -->
<!-- feat: stereo add census cost for textureless walls -->
<!-- fix: mapping goal cell blocked by inflated noise -->
<!-- perf: stereo coarse-to-fine search range 3 -> 2 -->
<!-- exp: experiments batch_eval add plain-wall runs -->
<!-- types: feat / fix / perf / refactor / exp / docs -->

## Branch
- Branch: ` `

## Summary
<!-- What changed and why. Mention the module(s) touched (stereo / mapping / planner / vo / world / evaluation / experiments). -->
-

## Changed Settings
<!-- New or changed values in stereonav/config.py or CLI options. Write "None" if nothing changed. -->

| Name | Before | After | Reason |
| --- | --- | --- | --- |
|  |  |  |  |

## Test Results
<!-- Run with experiments/batch_eval.py or run_navigation.py. Fill in before/after if the change affects behavior. -->
<!-- Command used: python -m experiments.batch_eval --seeds 1 2 3 7 --stereo-mode pyramid -->

| Seed | Wall | Stereo mode | Reached | Sim time (s) | Collisions | No-path | Depth err (%) | Wall valid (%) | Map IoU (raw / refined) | Stereo (s/frame) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | noise | pyramid |  |  |  |  |  |  |  |  |
| 2 | noise | pyramid |  |  |  |  |  |  |  |  |
| 3 | noise | pyramid |  |  |  |  |  |  |  |  |
| 7 | noise | pyramid |  |  |  |  |  |  |  |  |

## Screenshots / Video (optional)
> Attach a frame or short clip from outputs/stereo_nav_*.mp4 showing the world view, the robot's map, and the depth images.
-

## Checklist
- [ ] I told the team in advance if I modified shared files (`config.py`, `world.py`, `evaluation.py`, `run_navigation.py`).
- [ ] I watched the output video and the robot behaves as intended (no unexpected stops, spinning, or wall contact).
- [ ] I updated docstrings, `config.py` comments, and README if behavior or CLI options changed.
- [ ] The merge target is `dev`, not `main`.