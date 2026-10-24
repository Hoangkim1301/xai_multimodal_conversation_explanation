# Evaluation image inputs

Place user-approved image files used by image scenarios in this folder. Scenario YAML references
these files as thread-owned test attachments. The evaluator does not generate model files or
datasets, and it never changes user-uploaded models.

The smoke image cases use `mnist_model_scripted` with `mnist-digit-1.png` and `mnist-digit-9.png`.
Use stable aliases in the scenario attachment list and keep the file content deterministic when
asserting exact predictions.

The registered `cifar10_eager_cnn` scenarios reuse supplied CIFAR samples copied from
`uploads_temp/cifar10/`: `cifar10-cat.png` (360×360 palette PNG) and `cifar10-dog.png`
(32×32 palette PNG). The image loader converts them to RGB and applies the model's 32×32
letterbox preprocessing. SHA-256 values:

- `cifar10-cat.png`: `8a8ce954a96a3c4fa3cee8f822725380b56fc38a4c251d447cb3b8d96f1b3446`
- `cifar10-dog.png`: `dbac113589320bf7ea8054e69e0731425422e5b057ad21ca93ba94909517e4bd`
