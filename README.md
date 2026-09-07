# Chess Piece Classification with ResNet18

I built this project to classify six chess-piece categories from images using a pretrained ResNet18 backbone and a custom six-output classification head. The dataset is downloaded from a Roboflow project and is split into 385 training images, 110 validation images, and 54 test images, for 549 images in total. The six labels recorded in the notebook are Bishop, King, Knight, Pawn, Queen, and Rook. I do not report final test performance because the recorded execution does not contain a completed training-and-test run.

## Data and task definition

The current implementation represents each image label as a six-element binary vector and trains the model with `BCEWithLogitsLoss`. That formulation assumes the output classes can be treated as independent binary targets. The notebook, however, downloads the dataset using Roboflow's `multiclass` export and does not calculate the number of active labels per image across the complete dataset. The displayed CSV examples contain one active class per row, but a few displayed rows are not enough to establish that all 549 observations are single-label.

Before treating the problem as multi-label, I need to verify label cardinality for every image. For observation $i$ with $C$ classes, I define the number of active labels as

```math
k_i = \sum_{c=1}^{C} y_{ic}
```

where $y_{ic}$ is 1 when class $c$ is assigned to image $i$ and 0 otherwise. If $k_i = 1$ for every image, the task is single-label multiclass classification; if some observations have $k_i > 1$, a multi-label formulation is justified. Until this check is performed, describing the task as definitively multi-label would be stronger than the evidence.

| Split | Images | Share of observed data |
| --- | ---: | ---: |
| Train | 385 | 70.13% |
| Validation | 110 | 20.04% |
| Test | 54 | 9.84% |
| Total | 549 | 100.00% |

The notebook verifies that the expected train, validation, and test files can be loaded in one recorded execution. It does not provide a complete class-frequency table, label-cardinality distribution, duplicate-image audit, or leakage check across splits. I therefore do not claim that the split is balanced or independent. The dataset is not included in this repository because its redistribution rights were not established from the supplied project files.

## Model and training design

I use ResNet18 initialized with `ResNet18_Weights.IMAGENET1K_V1`. ResNet is based on residual mappings in which a block learns a residual function that is added to its input [1]. In simplified form,

```math
y = F(x) + x
```

where $x$ is the block input, $F(x)$ is the learned residual mapping, and $y$ is the block output. Torchvision documents the ResNet18 ImageNet-1K V1 weights and their reference preprocessing, including normalization with ImageNet channel statistics [2].

The six-class output layer replaces the original ImageNet classifier. The optimizer is Adam with an initial learning rate of $10^{-4}$, and all model parameters are passed to the optimizer, so the recorded implementation fine-tunes the full network rather than freezing the backbone and training only the final layer. Adam adapts parameter updates using estimates of first and second moments of the gradients [3]. A `ReduceLROnPlateau` scheduler monitors validation loss with a factor of 0.5 and patience of three epochs; PyTorch defines this scheduler as reducing the learning rate when the monitored metric stops improving [4].

Training images are resized to $224 \times 224$ pixels, augmented with horizontal flipping, rotation, and color jitter, converted to tensors, and normalized using ImageNet mean and standard deviation. Validation and test images are resized directly to $224 \times 224$ before the same normalization. This is not identical to the reference transform documented for `IMAGENET1K_V1`, which resizes and then center-crops to 224 pixels [2]. I treat the direct square resize as a project choice, not as evidence that it is better; forcing both dimensions to 224 can alter aspect ratio, and the project contains no ablation comparing preprocessing alternatives.

## Loss and decision rule

The current model uses `BCEWithLogitsLoss`, which combines a sigmoid transformation with binary cross-entropy in a numerically stable implementation [5]. For logit $z_{ic}$, the corresponding probability is

```math
p_{ic} = \frac{1}{1 + e^{-z_{ic}}}
```

and the binary cross-entropy contribution for class $c$ can be written as

```math
L_{ic} =
-\left(
y_{ic}\log(p_{ic})
+
(1-y_{ic})\log(1-p_{ic})
\right)
```

The notebook converts probabilities to binary predictions using a fixed threshold of 0.5. That rule is coherent for independent label decisions, but the threshold is not tuned on validation data. If the dataset audit establishes that every image has exactly one mutually exclusive class, `CrossEntropyLoss` with one class target per image becomes the more direct formulation because PyTorch defines it for classification over $C$ classes [6]. I would not change the loss solely because one method is more familiar; the decision should follow the verified label structure.

## Evaluation

The evaluation code calculates per-class precision, recall, and F1-score, Hamming loss, Hamming accuracy, and exact-match accuracy. Scikit-learn defines Hamming loss as the fraction of individual labels predicted incorrectly [7]. For $N$ observations and $C$ labels, a corresponding formulation is

```math
H =
\frac{1}{NC}
\sum_{i=1}^{N}
\sum_{c=1}^{C}
I(y_{ic} \ne q_{ic})
```

where $q_{ic}$ is the binary prediction and $I$ equals 1 when its condition is true and 0 otherwise. The notebook reports Hamming accuracy as $1-H$. Exact-match accuracy is stricter because every predicted label for an observation must match its target label set; this is the subset accuracy behavior documented by scikit-learn for multilabel targets [8].

I do not treat these metrics as evidence of model quality without a completed test evaluation and a verified task definition. The stored execution state contains interrupted training rather than a completed 25-epoch experiment followed by test-set evaluation. One training attempt stops because DataLoader workers exit unexpectedly, and a second loader configuration is defined later without a recorded rerun of the training cell. As a result, no final test loss, test Hamming accuracy, exact-match accuracy, or test per-class F1-score can be reported from the available notebook.

## Reproducibility and publication status

The notebook metadata records Python 3.12.4, but exact versions of every runtime dependency are not captured consistently. `requirements.txt` therefore lists the packages required by the imports without pretending that the original environment can be reconstructed exactly. A clean reproduction still requires the Roboflow dataset, compatible PyTorch and Torchvision versions, and a completed end-to-end execution from a fresh kernel. Model checkpoints are not committed because the available execution does not establish a final model artifact.

The current notebook must also be sanitized before publication. A Roboflow credential is embedded in the supplied notebook source, so that credential should be revoked or rotated and removed from notebook cells and saved outputs before any Git commit. Local absolute paths and notebook outputs that expose private filesystem information should also be cleared. A `.gitignore` is included to block common secrets, local environments, downloaded dataset directories, notebook checkpoints, and `.pth` model files, but `.gitignore` does not protect a secret that is already written inside a tracked notebook.

## Next experiment

My first priority is not a larger model. I need to establish the target structure by measuring $k_i$ for every observation and checking class frequencies, duplicated images, and possible overlap across train, validation, and test splits. Once the task is confirmed, I can choose a loss and decision rule that match it, run the notebook from a clean kernel, and record a complete validation and test evaluation.

The next comparison should isolate decisions rather than change several components at once. If the task is single-label, I would compare the current independent-sigmoid formulation against a multiclass cross-entropy formulation on the same split and preprocessing. If the task is genuinely multi-label, I would keep the binary formulation and evaluate threshold selection, class imbalance, per-class errors, and whether the current augmentations improve validation performance. A deeper architecture would only become relevant after these unresolved data and evaluation issues are addressed.

## Repository structure

```text
chess-piece-classification-resnet18/
├── .gitignore
├── README.md
├── requirements.txt
└── notebooks/
    └── chess_piece_resnet18.ipynb
```

I keep one canonical notebook because the project does not need duplicate development notebooks in the public repository. The dataset is downloaded at runtime and is not stored in Git. Model checkpoints are also excluded until a completed experiment produces an artifact that has a clear use for inference or reproducibility.

## References

[1] K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 770–778. [Online]. Available: https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html

[2] PyTorch, “resnet18 — Torchvision documentation.” [Online]. Available: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html

[3] D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” *arXiv:1412.6980*, 2014. [Online]. Available: https://arxiv.org/abs/1412.6980

[4] PyTorch, “ReduceLROnPlateau — PyTorch documentation.” [Online]. Available: https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html

[5] PyTorch, “binary_cross_entropy_with_logits — PyTorch documentation.” [Online]. Available: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.binary_cross_entropy_with_logits

[6] PyTorch, “CrossEntropyLoss — PyTorch documentation.” [Online]. Available: https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html

[7] scikit-learn, “hamming_loss — scikit-learn documentation.” [Online]. Available: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.hamming_loss.html

[8] scikit-learn, “accuracy_score — scikit-learn documentation.” [Online]. Available: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html
