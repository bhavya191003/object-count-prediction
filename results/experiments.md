Each run: 40 epochs, batch size 64, best-validation checkpoint evaluated on the test set.

| Experiment | Best val acc | Test acc | Best epoch |
|---|---|---|---|
| ReLU, 3 hidden layers, plateau LR (baseline) | 89.85% | 89.05% | 37 |
| Sigmoid, 3 hidden layers, plateau LR | 88.90% | 87.20% | 37 |
| ReLU, 1 hidden layer [512] | 87.80% | 86.50% | 38 |
| ReLU, 2 hidden layers [512, 256] | 89.50% | 90.05% | 40 |
| ReLU, 4 hidden layers [512, 256, 128, 64] | 88.70% | 88.65% | 40 |
| ReLU, constant LR 0.01 | 87.30% | 87.05% | 37 |
| ReLU, step decay LR (x0.5 every 8 epochs) | 88.85% | 88.65% | 33 |
| ReLU, no momentum (plain mini-batch SGD, lr 0.05) | 87.75% | 87.00% | 40 |
