# Train a policy on Hugging Face

A [Hugging Face Job](https://huggingface.co/docs/hub/jobs) rents a GPU by the
minute on your own Hugging Face account. `learning/train_artichar_hf_job.sh`
trains one DeepMimic policy on a converted clip of `checkpoints/`, checks it
with the CPU replay, and pushes it to a model repo of your account
(`web_viewer/package_run.py`). The web viewer then plays it with
`?model=<user>/<repo>`.

The guide for visitors is the viewer's **Train your own** page,
`web_viewer/train.html`, published on the Space with the script. It writes
the `hf jobs run` command for the clip, step count and GPU you pick, and links
the result to the viewer.

Jobs are billed to the account that starts them, per minute, while the Job
runs; PRO credits count (<https://huggingface.co/pricing>). A Job stops at its
`--timeout`.

`notebooks/train_artichar_colab.ipynb` does the same on Google Colab.
