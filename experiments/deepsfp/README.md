# DeepSfP downstream experiment

This folder has the code to cache inputs, train one surface-normal estimator,
and evaluate it with different sources of polarization. Get the DeepSfP
dataset from its authors under their terms and pass its root with
`--data-root`. Its official split has 236 training captures with measured
polarization and 21 test captures of seven unseen objects.

We train a single normal estimator on measured polarization. At test time we
freeze it and change only the polarization input. DeepSfP has no color RGB,
so the RGB-to-polarization models receive the mean of the four polarizer
images repeated across three channels. Read the results as grayscale,
out-of-domain transfer. The scanner normals are the ground truth. The
measured DoFP polarization is a separate, sparser reference.

The paper's retrained-model results are in
`results/paper/downstream_retrained.csv`. Run each script with `--help` for
its path arguments. The DeepSfP network is MIT-licensed; see
`THIRD_PARTY_NOTICES.md` at the repository root.
