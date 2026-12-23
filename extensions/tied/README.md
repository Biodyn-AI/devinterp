# Tied decoder

This two-block decoder shares its input embeddings with the output matrix. The repeated-prompt experiment uses plain SGD and m pre-update readings at indices 0 through m−1. Its observer has the initial backbone, vocabulary input rows in use, and full next-token probabilities. The bias-free decoder has RMS normalization with a positive offset. The additional optimizer experiment supplies the derivatives with respect to the input embeddings.

Run from this directory using Python 3.11, NumPy 2.0.1 and CPU PyTorch 2.5.0. The Python scripts set one PyTorch thread. Run the tests and read the archived numbers as follows.

    shasum -a 256 -c design.sha256 follow.sha256
    python3 test_tied.py
    python3 test_more.py
    python3 report.py
    python3 -c 'from more import report; report()'

Fresh generation creates files exclusively. Copy demo.py, report.py and more.py to an empty directory, change into it, and run

    python3 demo.py
    python3 report.py
    python3 more.py

The initial design and follow-up are internal local notes. The follow-up was chosen after seeing the initial grid. No independent time stamp is claimed. trials.csv has one row per start, prompt and rate. smallest is the least singular value of the vertically stacked final hidden states in row convention. common is the largest earlier discrepancy in input or probability matrices, before index k. record is the discrepancy in the final measured probabilities. next, twice and four are log-odds gaps on the training prompt at steps m, 2m and 4m. shifted is the log-odds gap on token two presented alone at step m. rel_state and rel_next are reconstructed vocabulary relative error and forecast error divided by the last update norm in log-odds space. They were evaluated at 2^-6 only. small.csv repeats the weak-direction exercise at smaller steps on fresh starts. The optimizer.csv experiment supplies C explicitly and records relative errors on the initial vocabulary, final backbone and a separate query. The readout reconstruction receives only measurements, known optimizer state and backbone. The simulation probes use privileged gradients and hidden vectors to construct matched pairs for the sharpness test, never as input to the SGD decoder.
