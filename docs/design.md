# Experiment design

The experiment adapts T5-small to answer questions about supplied passages. Each input combines the question and the related story passage. The answer is the supervised target.

Use the official FairytaleQA story splits to keep examples from the same story out of different splits. Sample 256 training, 64 validation, and 64 test rows with fixed seeds for a practical CPU run. Checkpoint selection uses the lowest validation loss after either of two epochs. Evaluate the selected checkpoint and the pretrained model on the same test rows with the same decoding settings and scoring rules.

The project records normalized exact match, token F1, example IDs with generated answers, and a plot of training and validation loss. Dataset files and model weights are kept in the local cache and checkpoint directories.
