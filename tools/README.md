# Tools (for maintainers)

The notebooks are built from plain Python files in each folder's `src/`:

```
python tools/build_notebook.py 07-deep-sequence-models/src/01_rnn_lstm_one_series.py
bash tools/run_notebook.sh 07-deep-sequence-models/01_rnn_lstm_one_series.ipynb <python> <kernel>
```

Edit the `src` file, build, run, and commit both, so that the saved outputs always belong to the code.

Every notebook opens with the same header cell (banner, Colab button, the video, links):
`python tools/notebook_header.py <notebook.ipynb> <video link>` adds or replaces it in the notebook and its `src` file
without touching the saved outputs. The banner is `assets/header/banner.html`, rendered to `banner.png` with
`node tools/render_banner.js`.
