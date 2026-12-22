# Electrical Conductor Instance Segmentation using Mask R-CNN in Detectron2

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1PMe2yrdxsUUDQu2ihj_Ql5uCB5Vl4Sty?usp=sharing)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Stage 1** of a two-stage computer vision pipeline for **automated electrical distribution fault detection**, conducted at the **University of Benin** under Principal Investigator **Dr. Isi Edeoghon**.

This repository contains the Google Colab training and evaluation notebook (`conductor_mask_rcnn_detectron2.ipynb`) for pixel-level instance segmentation of electrical conductors (`faulty` vs. `not_faulty`) using **Mask R-CNN** (`mask_rcnn_R_50_FPN_3x`) in **Detectron2**.

---

## Dataset

* **Full Project Dataset:** ~2,000 COCO-formatted images manually annotated in **VGG Image Annotator (VIA)** and augmented in **Roboflow**.
* **Public Sample Subset:** Due to storage and privacy constraints, a representative **train / valid / test** sample subset (324 train / 31 valid / 15 test images in the logged run) along with COCO JSON annotations (`_annotations.coco.json`) is provided for reproducibility:
  * **Google Drive Sample Dataset & Annotations:** [Download Sample Dataset (Train / Valid / Test)](https://drive.google.com/drive/folders/1ossZU3CkRDQ-worW5PkcyhV-Xg8kYbNf?usp=sharing)

---

## Model Architecture & Training Configuration

| Component / Hyperparameter | Value |
| :--- | :--- |
| **Framework** | Detectron2 (`0.6`) |
| **Backbone / Config** | `COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml` (ResNet-50 + FPN) |
| **Backbone Freezing** | `MODEL.BACKBONE.FREEZE_AT = 2` (stem + `res2` frozen) |
| **Mask Format** | `INPUT.MASK_FORMAT = 'bitmask'` |
| **Number of Classes** | `MODEL.ROI_HEADS.NUM_CLASSES = 2` (`faulty`, `not_faulty`) |
| **ROI Batch Size / Image** | `MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 64` |
| **Images per Batch** | `SOLVER.IMS_PER_BATCH = 2` |
| **Base Learning Rate** | `SOLVER.BASE_LR = 0.00025` |
| **Max Iterations** | `SOLVER.MAX_ITER = 5000` |
| **Evaluation Period** | `TEST.EVAL_PERIOD = 200` |
| **Inference Score Threshold** | `MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7` |
| **Training Duration & Peak VRAM** | `0:26:50` (`0.3212 s/iter`), `2504 MiB` |
| **Loss Progression (Iter 19 → 4999)** | `total_loss`: `2.419 → 0.3078` (`loss_cls`: `1.143 → 0.0360`, `loss_box_reg`: `0.417 → 0.1455`, `loss_mask`: `0.6857 → 0.1335`) |

---

## Quantitative Evaluation (COCO Metrics)

Evaluated on the **31-image validation split** (`Mask_RCNN_Project_new-valid`) using `COCOEvaluator` (`0.0814 s/iter` pure compute):

| Task | AP (0.50:0.95) | AP50 | AP75 | APs | APm | APl | AR@100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bounding Box (`bbox`)** | **18.695** | **28.847** | **19.418** | `nan` | 0.000 | 22.768 | 21.8 |
| **Instance Segmentation (`segm`)** | **8.318** | **17.129** | **6.830** | `nan` | 0.000 | 12.704 | 12.1 |

### Per-Category AP Breakdown

| Category | `bbox` AP | `segm` AP |
| :--- | :---: | :---: |
| `faulty` | **37.389** | **16.636** |
| `not_faulty` | 0.000 | 0.000 |
| `faulty-or-not_faulty` *(Roboflow supercategory)* | `nan` | `nan` |

> **Technical Note on Evaluation:** Thin, elongated overhead conductors occupy small pixel areas with complex backgrounds, making strict IoU thresholds (`AP75`) challenging under a `5000`-iteration baseline. Additionally, the Roboflow COCO export includes a parent supercategory (`faulty-or-not_faulty`) alongside class imbalance in the 31-image validation sample, resulting in `0.000` AP on `not_faulty` and `nan` for the unused supercategory. Addressing class balance, tuning anchor aspect ratios for elongated conductors, and adopting higher-resolution mask heads are the key next steps for future model iterations.
---

## Quick Start (Google Colab)

1. Click the **Open in Colab** badge at the top of this README.
2. Download the sample dataset from [Google Drive](https://drive.google.com/drive/folders/1ossZU3CkRDQ-worW5PkcyhV-Xg8kYbNf?usp=sharing) into your Google Drive project folder (or set your own `ROBOFLOW_API_KEY` environment variable if pulling from Roboflow).
3. Run the cells sequentially to register the COCO splits, train Mask R-CNN, evaluate COCO metrics, and visualize predicted conductor masks.

---

## Citation / Acknowledgment

If you reference this work, please acknowledge:
* **Project:** Two-Stage Automated Electrical Distribution Fault Detection Pipeline (Stage 1: Conductor Instance Segmentation)
* **Institution:** University of Benin
* **Principal Investigator:** Dr. Isi Edeoghon
