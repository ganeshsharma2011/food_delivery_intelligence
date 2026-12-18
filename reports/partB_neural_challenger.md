# Zomato Order Intelligence Platform · Part B – Neural Network Challenger

The network uses the Part A split and the frozen Stage 2 transformations and threshold. The internal validation rows contributed to the Stage 2 preprocessing fit, so validation measures early stopping with those transformations fixed. The test data did not take part in training or threshold selection.

## Training and validation

| Epoch | Training Loss | Validation PR-AUC | Learning Rate |
| --- | --- | --- | --- |
| 1 | 1.389284 | 0.159913 | 0.00100000 |
| 2 | 1.153568 | 0.217538 | 0.00100000 |
| 3 | 1.100738 | 0.229925 | 0.00100000 |
| 4 | 1.063724 | 0.241739 | 0.00100000 |
| 5 | 1.039012 | 0.244174 | 0.00100000 |
| 6 | 1.014266 | 0.253702 | 0.00100000 |
| 7 | 0.994722 | 0.256408 | 0.00100000 |
| 8 | 0.971255 | 0.262281 | 0.00100000 |
| 9 | 0.961726 | 0.260345 | 0.00100000 |
| 10 | 0.950611 | 0.260389 | 0.00100000 |
| 11 | 0.930934 | 0.260878 | 0.00100000 |
| 12 | 0.922655 | 0.262053 | 0.00050000 |
| 13 | 0.901963 | 0.260312 | 0.00050000 |
| 14 | 0.897509 | 0.258061 | 0.00050000 |
| 15 | 0.894724 | 0.259226 | 0.00050000 |
| 16 | 0.884698 | 0.254577 | 0.00025000 |

Best epoch: 8; best validation PR-AUC: 0.262281.
Early stopping occurred: Yes; training stopped at epoch 16.
Scheduler reduced the learning rate: Yes. The table records the rate after each epoch's scheduler step.
Parameter count: formula=4,289; PyTorch=4,289.
Checkpoint reload assertion passed: Yes; maximum validation-logit difference: 0.0000000000.

## Final test comparison

Threshold reused from Stage 2: 0.1000. No threshold was tuned on the test set.

| Metric | Stage 2 Best Model | Neural Network |
| --- | --- | --- |
| Accuracy | 0.8328 | 0.1267 |
| PR-AUC | 0.3374 | 0.2953 |
| Recall | 0.6051 | 0.9936 |
| Precision | 0.2194 | 0.0695 |
| Cost per 1,000 orders (INR) | 5229.9331 | 13143.8127 |

## Recommendation

The neural network does not improve PR-AUC, improves recall, and does not reduce business cost on the test set. The Stage 2 model is Logistic Regression and is easier to explain through its coefficients; the neural network is less interpretable. Serve the Stage 2 Logistic Regression because the neural network does not lower measured test cost. These results come from one untouched test split and should be confirmed before production rollout.