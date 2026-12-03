# Run plan

1. Download the pinned FairytaleQA splits. Check file hashes, row counts, and story separation.
2. Install the pinned CPU dependencies and run the unit tests.
3. Fine-tune T5-small for two epochs and save the checkpoint with the lowest validation loss.
4. Evaluate both models on the fixed test sample and inspect the metrics, predictions, and loss plot.
5. Verify the contents of the public repository and submit its link once in the designated μLearn Discord channel.
