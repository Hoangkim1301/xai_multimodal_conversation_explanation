# Evaluation image inputs

Place user-approved image files used by image scenarios in this folder. Scenario YAML references
these files as thread-owned test attachments. The evaluator does not generate model files or
datasets, and it never changes user-uploaded models.

The smoke image cases use `mnist_model_scripted` with `mnist-digit-1.png` and `mnist-digit-9.png`.
Use stable aliases in the scenario attachment list and keep the file content deterministic when
asserting exact predictions.
