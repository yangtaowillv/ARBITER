<div align="center">

<h1>ARBITER: Keep What Persists, Catch What Changes<br>in Longitudinal Radiology Report Generation</h1>

<a href="https://arxiv.org/abs/2612.34226"><img src="https://img.shields.io/badge/arXiv-2612.34226-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv"></a>
<img src="https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?logo=pytorch&logoColor=white" alt="PyTorch">
<img src="https://img.shields.io/badge/Lightning-2.3-792EE5.svg?logo=lightning&logoColor=white" alt="Lightning">

<br><br>

<img src="assets/teaser.png" width="100%" alt="History is neither noise nor the answer">

<p align="justify"><sub><b>History is neither noise nor the answer.</b> History-inheriting models carry outdated conclusions forward, and history-ignoring models forget findings that persist. ARBITER decides, finding by finding, what to <b>keep</b> from the prior report and what to <b>update</b> from the current image.</sub></p>

</div>

---

## Highlights

- **Per-finding arbitration.** Shared clinical queries read the prior report and the current image into one four-state vocabulary (*positive · negative · uncertain · not mentioned*), so every prior statement can be checked against current evidence before decoding.
- **A factorized update gain.** The gain $K_d = c_d\,\rho_d$ separates *whether* a prior statement should be revisited (the conflict gate $c_d$) from *how far* to move toward the current observation (its relative reliability $\rho_d$). Ignoring and copying the history are the two fixed ends of this gain; ARBITER sets it per finding.
- **Gated anatomical comparison.** A soft anatomical router aligns the two exams region by region with regional means and kernel mean embeddings, without patch-level matching. The comparison evidence reaches the decoder through the same conflict gate.
- **Strong results.** ARBITER gives the best clinical efficacy and GREEN on MIMIC-CXR and Longitudinal-MIMIC, and is best on BLEU-2–4, METEOR, ROUGE-L and CIDEr on both.

## Method

<div align="center">
<a href="assets/overview.pdf"><img src="assets/overview.png" width="100%" alt="ARBITER overview"></a>
<br><sub>Click the figure for the PDF version.</sub>
</div>

<sub>**(1) Encode evidence.** A frozen RAD-DINO and a CXR-BERT encoder turn both exams, the prior report and the clinical context into Perceiver memories. **(2) Query.** 18 shared finding queries read the prior state $s_d^-$, the current observation $s_d^o$, the disagreement features $u_d$ and the comparison evidence $e_d^\Delta$. **(3) Compute the update.** The conflict gate $c_d$ and the reliability $\rho_d$ give the gain $K_d$, and $s_d^+ = (1-K_d)\,s_d^- + K_d\,s_d^o$. **(4) Generate.** DistilGPT-2 decodes the report from the joint memory.</sub>

## Repository structure

```
ARBITER/
├── main.py                       # entry point: stage-1 alignment, stage-2 generation, test
├── models/
│   ├── arbiter.py                # encoders, memories, decoder, training loop
│   ├── arbitration.py            # finding arbitration (conflict, reliability, gain) and region comparison
│   ├── anatomical_router.py      # soft anatomical router
│   └── perceiver.py              # Perceiver resampler
├── tools/
│   ├── dataset.py                # longitudinal dataset and transition labels
│   ├── build_longitudinal_annotation.py
│   ├── build_cxas_anatomy_targets.py
│   ├── evaluate_reports.py       # BLEU / METEOR / ROUGE-L / CIDEr / CheXbert / RadGraph
│   ├── evaluate_green.py         # GREEN
│   ├── merge_green.py
│   └── metrics/
├── scripts/                      # train_stage1.sh, train_stage2.sh, test.sh, eval_green.sh, ...
├── weights/ARBITER.pt            # released ARBITER weights
├── predictions/                  # ARBITER reports on both test sets
└── assets/
```

## Installation

```bash
conda create -n arbiter python=3.11 -y && conda activate arbiter
pip install torch torchvision          # choose the build that matches your CUDA
pip install -r requirements.txt
```

Put the backbones and evaluation models in `checkpoints/` (or point `CKPT_ZOO_DIR` elsewhere):

| Purpose | Models |
|---|---|
| ARBITER backbones | `microsoft/rad-dino`, `microsoft/BiomedVLP-CXR-BERT-specialized`, `distilbert/distilgpt2` |
| Evaluation | `chexbert.pth`, `google-bert/bert-base-uncased`, `radgraph` |

## Data preparation

MIMIC-CXR requires credentialed access on [PhysioNet](https://physionet.org/content/mimic-cxr-jpg/).

1. **Annotation.** Prepare the MIMIC-CXR images and an annotation JSON with `train` / `val` / `test` splits, following the PriorRG preprocessing. Each report needs its findings, indication, history and 18 four-state labels (0 not mentioned, 1 positive, 2 negative, 3 uncertain).
2. **Prior exams.** Attach the most recent prior exam of each patient:
   ```bash
   python tools/build_longitudinal_annotation.py --base-ann ANN.json \
       --metadata mimic-cxr-2.0.0-metadata.csv --output ANN_longitudinal.json
   ```
3. **Anatomy targets** (training only). Build the CXAS coverage maps that supervise the anatomical router:
   ```bash
   CXAS_PATH=/path/to/ChestXRayAnatomySegmentation bash scripts/build_cxas_targets.sh \
       --ann_path ANN_longitudinal.json --images_dir MIMIC_IMAGES --output_dir CXAS_CACHE
   ```

All scripts read these locations from the environment:

```bash
export ANN_PATH=ANN_longitudinal.json IMAGES_DIR=MIMIC_IMAGES \
       VIEW_POSITION_DICT=view-positions-dict-mimic.json ANATOMY_CACHE_DIR=CXAS_CACHE
```

## Inference with the released weights

<!-- TODO: add the download link for ARBITER.pt (744 MB) -->
Download `ARBITER.pt` and place it at `weights/ARBITER.pt`. This is the checkpoint behind all results reported in the paper.

```bash
TEST_CKPT=weights/ARBITER.pt bash scripts/test.sh                       # MIMIC-CXR
ANN_PATH=LONGITUDINAL_ANN.json DATA_NAME=longitudinal_mimic \
  TEST_CKPT=weights/ARBITER.pt bash scripts/test.sh                     # Longitudinal-MIMIC
python tools/evaluate_reports.py --input-csv results/.../generated_reports/test_reports_*.csv
```

Decoding uses beam search with width 3.

## Reproducing the paper's numbers

`predictions/` contains ARBITER's generated reports on both test sets, so the scores can be checked without images or a GPU for generation:

| File | Test set | Exams |
|---|---|---|
| `predictions/mimic_cxr.csv` | MIMIC-CXR | 3,852 |
| `predictions/longitudinal_mimic.csv` | Longitudinal-MIMIC | 2,058 |

Each file has the columns `dicom_id`, `reference_report` and `generated_report`.

**CE, NLG and RadGraph** (Tab. 1, Tab. S7):

```bash
python tools/evaluate_reports.py --input-csv predictions/mimic_cxr.csv
python tools/evaluate_reports.py --input-csv predictions/longitudinal_mimic.csv
```

Scores are written to `predictions/metrics/`. The output keys map to the paper as follows:

| Paper | Output key |
|---|---|
| CE P / R / F1 | `chexbert_all_micro_p` / `_r` / `_f1` |
| B-1 … B-4, MTR, R-L, CIDEr | `BLEU_1` … `BLEU_4`, `METEOR`, `ROUGE_L`, `CIDEr` |
| RadGraph F1 (simple / partial / complete) | `F1-Radgraph-simple` / `-partial` / `-complete` |
| CE5 F1 (macro / micro) | `chexbert_5_macro_f1` / `chexbert_5_micro_f1` |

**GREEN** (Fig. 3) uses the official [`green_score`](https://github.com/Stanford-AIMI/GREEN) package with `StanfordAIMI/GREEN-RadLlama2-7b` (fp16, greedy decoding). The package pins its own `torch` / `transformers` versions, so install it in a separate environment:

```bash
conda create -n green python=3.12 -y && conda activate green
pip install git+https://github.com/Stanford-AIMI/GREEN.git@d72c1951e69683b93405968901fd4f14cc6c27b0
bash scripts/eval_green.sh predictions/mimic_cxr.csv
bash scripts/eval_green.sh predictions/longitudinal_mimic.csv
```

`scripts/eval_green.sh` splits the rows over `NUM_GPUS` GPUs (default 2, batch size 6) and writes `predictions/green/<name>_green_scores.json` (`green_mean`) and `<name>_green_results.csv`, which holds each report's score, error counts and GREEN analysis. An interrupted run resumes from its last saved rows. The paper used model snapshot `832389d56bbd45a36bbd61dfa4f0be76e99f1dad`; set `GREEN_MODEL` to a local copy of it to pin the weights.

## Training

ARBITER is trained in two stages on 2 GPUs:

```bash
bash scripts/train_stage1.sh                                   # stage 1: cross-modal alignment
STAGE1_CKPT=results/.../checkpoint/best_model.ckpt \
  bash scripts/train_stage2.sh                                 # stage 2: report generation
```

Stage 1 keeps the checkpoint with the lowest validation loss. Stage 2 evaluates on the validation split after every epoch and keeps the checkpoint with the highest RadGraph-partial + BLEU-4 + CE micro-F1.

<details>
<summary><b>Hyperparameters</b></summary>

| | |
|---|---|
| Hidden size $h$ / findings $D$ / layers $L$ | 768 / 18 / 12 |
| Visual tokens $N_x$ / Perceiver latents $N_z$ | 1369 / 128 |
| Regions $R$ / random Fourier features $F$ / bandwidths | 4 / 256 / $\{0.5, 1, 2, 4\}$ |
| Loss weights $\lambda_s, \lambda_v, \lambda_p$ / $\lambda_g, \lambda_a$ | 0.2 / 0.1 |
| Label smoothing / beam width | 0.05 / 3 |
| Learning rate, stage 1 / stage 2 (decoder: 5e-5) | 5e-5 / 5e-6 |
| Epochs / batch size, stage 1 / stage 2 | 25 / 64, 25 / 24 |

</details>

## Citation

If you find ARBITER useful, please cite:

```bibtex
@misc{yang2026arbiter,
  title         = {{ARBITER}: Keep What Persists, Catch What Changes in Longitudinal Radiology Report Generation},
  author        = {Tao Yang and Zhenghao Li and Jingjing Wei and Linchao He and Nan Zhou and Yi Zhang and Hu Chen},
  year          = {2026},
  eprint        = {2612.34226},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.34226}
}
```

## Acknowledgements

We thank the authors of [MIMIC-CXR](https://physionet.org/content/mimic-cxr-jpg/), [RAD-DINO](https://huggingface.co/microsoft/rad-dino), [CXR-BERT](https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-specialized), [PriorRG](https://huggingface.co/MK-runner/PriorRG), [CXAS](https://github.com/ConstantinSeibold/ChestXRayAnatomySegmentation), [perceiver-pytorch](https://github.com/lucidrains/perceiver-pytorch), [ViLMedic](https://github.com/jbdel/vilmedic) and [GREEN](https://github.com/Stanford-AIMI/GREEN) for releasing their data, code and models.
