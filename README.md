# Four Logged Interactions for Control of New Shapes: A Frozen Vision-Language Model Meets Latent World Models
[[Paper]](https://arxiv.org/abs/2611.41017) [[PDF]](https://arxiv.org/pdf/2611.41017) [[Code]](https://github.com/HCPLab-SYSU/PREP) [[Practice Transcript]](practice_records/prep_4interactions_readable.md)

Shicheng Yin<sup>1&#42;</sup>, Yueyang Ou<sup>2&#42;</sup>, Chen Ming Chun<sup>1&#42;</sup>, Kaixuan Yin<sup>1</sup> and Yang Liu<sup>1,3&dagger;</sup><br>
<sup>1</sup>Sun Yat-sen University &emsp; <sup>2</sup>Tianjin University &emsp; <sup>3</sup>X-Era AI Lab<br>
<sup>&#42;</sup>Equal contribution &emsp; <sup>&dagger;</sup>Corresponding author

![PREP Framework Overview](assets/teaser.png)

This repository is the official implementation of **PREP**, an in-context physical practice framework that turns a frozen vision-language model into a direct goal-image controller from four logged interactions. While a pretrained vision-language model brings broad visual and spatial knowledge to a manipulation scene, it cannot output accurate numerical actions without knowing how action values map to actuator displacement, how image and control axes align, or how an object responds under contact on that specific setup.

Unlike latent world models such as DINO-WM, LeWM, and JEPA-WM that learn dynamics from thousands of trajectories and plan via test-time search, PREP acquires local physical calibration in context before deployment. The frozen model answers four short state-forecasting problems cut from logged trajectories, receives the true outcome frames and numerical prediction errors after each answer, and freezes the resulting conversation as a static prefix. At test time, control queries append the latest observations and a goal image to this fixed prefix, allowing the model to write continuous control actions directly in a single call and generalize to new object shapes unseen in any task-specific data.

## Acknowledgement

The multi-shape PushObj simulation environment builds upon the [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) platform. We thank the authors for open-sourcing their benchmark and environment code.

## Getting Started

1. [Installation](#installation)
2. [Practice Records and Evaluation Episodes](#practice-records-and-evaluation-episodes)
3. [Run PREP Practice and Closed-Loop Control](#run-prep-practice-and-closed-loop-control)
4. [Evaluate Stored Trajectories](#evaluate-stored-trajectories)

## Installation

This repository is self-contained and runs on Python 3.10 or newer. Clone the repository and install the dependencies, including the Anthropic SDK, the 2D rigid-body simulator packages, and `stable-worldmodel`:

```bash
git clone https://github.com/HCPLab-SYSU/PREP.git
cd PREP
pip install -r requirements.txt
```

## Practice Records and Evaluation Episodes

All four practice problems, the frozen 20-message practice prefix, and the 350 PushObj evaluation episodes are bundled directly in the repository, so no external dataset download is needed to run control or replay:

```
PREP/
├── practice_records/
│   ├── prep_4interactions_transcript.json   # Frozen 4-interaction prefix used for control
│   ├── prep_4interactions_readable.md       # Annotated English walkthrough of the 4 exchanges
│   └── problems/                            # I_02, square_02, Z_02, small_tee_02 frames and states
└── pushobj_protocol/
    ├── formal_pushobj_5a_episodes.json      # Start and goal states for all 350 test episodes
    └── formal_pushobj_5a_images.npz         # Rendered 224x224 start and goal images
```

To inspect what the frozen model learns across the four forecasting exchanges before running API calls, see [practice_records/prep_4interactions_readable.md](practice_records/prep_4interactions_readable.md).

## Run PREP Practice and Closed-Loop Control

Set your Anthropic API key before running live model queries:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

### Control with the Frozen Practice Record

Reuse the bundled four-interaction prefix with Anthropic prompt caching to control unseen shapes directly from goal images:

```bash
python scripts/run_prep_eval.py --mode prep --model claude-opus-5-5 --shapes L T + --episodes 0-9
```

The command above evaluates the first 10 episodes of each unseen shape: `L`, `T`, and `+`. To run the full 350-episode benchmark across all four training shapes and three unseen shapes, omit `--shapes` and `--episodes`:

```bash
python scripts/run_prep_eval.py --mode prep --model claude-opus-5-5 --output-dir outputs/prep_350
```

### Run Live Practice from Scratch

To execute the four forecasting-and-feedback exchanges live on your own API key and save the resulting prefix checkpoint before closed-loop control:

```bash
python scripts/run_prep_eval.py --mode live-practice --model claude-opus-5-5 \
  --checkpoint-file outputs/live_practice_ckpt.json --shapes L T + --episodes 0-9
```

To run the ablation baselines under the same observation schedule and 5-round action budget, replace `--mode prep` with `--mode no-practice` for control without a practice record, or `--mode text-calibration` for the written physics calibration prefix.

## Evaluate Stored Trajectories

`results/formal_pushobj_350_actions.json` stores the 25-action sequences committed at every round for all 350 PushObj episodes with PREP and all 350 episodes without PREP. Run them through the `PushT-v1` physics simulator and print the per-shape summary without an API key:

```bash
python scripts/run_prep_eval.py --mode replay-stored
python results/evaluate_summary.py
```

Across the 350 PushObj episodes, PREP raises Claude Opus 5.5 from 12.9% to 65.4% overall, reaching 67.5% on the four training shapes and 62.7% on the three unseen shapes, compared with 20.0%, 25.7%, and 48.3% overall for LeWM, DINO-WM, and JEPA-WM trained on 20,000 trajectories.

## Citation

If you find our work useful, please consider citing our paper:
```bibtex
@misc{yin2026four,
      title={Four Logged Interactions for Control of New Shapes: A Frozen Vision-Language Model Meets Latent World Models},
      author={Shicheng Yin and Yueyang Ou and Chen Ming Chun and Kaixuan Yin and Yang Liu},
      year={2026},
      eprint={2611.41017},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.41017},
}
```
