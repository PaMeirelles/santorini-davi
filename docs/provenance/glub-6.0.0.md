# Davi 6.0.0 Glub

Glub branches from the Davi 5.1.0 Route main-line merge `7090560` and keeps its 36 input planes, 677 policy actions, and cap-32 search. Route 5.1.0 used the Sage 4.0.0 model. Glub trains a fresh model with Route's original 150,282 accepted matches, frozen splits, policy labels, and value labels.

The training loader presents each of Route's 7,662,868 training rows in all eight D4 orientations, for 61,302,944 examples per epoch. It transforms both endpoints of movement actions, build squares, and spatial turn context alongside the board. It retains the original action for skip and special-build decisions. Route's 1,460,783 validation rows stay in their original orientations. The input audit verifies the original corpus and context hashes and the absence of D4 overlap across the frozen split. Preparation writes the transformed training views followed by the original validation rows to a memory-mapped NumPy file. Its manifest records the row counts, source fingerprint, preparation commit, and output SHA-256.

The shared Sage/Route training loop retains its 15 epochs, batch size of 256, Adam learning rate of 0.001, and lowest combined validation loss for model selection. All eight views per row increase the optimizer steps per epoch eightfold.

Run the read-only input check with `python training/train_glub.py check`. Use `python training/train_glub.py prepare` to write and hash the dataset without starting training. When training is authorized, use `python training/train_glub.py train`. The default source is the sibling Sage checkout's `data/sage-run`, and the default output is this checkout's `data/glub-run`. Override paths with `--source-run` and `--run-dir`.

After training, `engine\build.cmd` builds `Davi_6.0.0_Glub.exe` and copies the exported model from the default run directory. Set `DAVI_GLUB_MODEL` when building against an export from a different directory. Record the source commit, executable SHA-256, and TorchScript SHA-256 before registering the candidate for matches.
