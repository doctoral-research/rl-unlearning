# Specifying What to Forget

The paper is typeset with the ICLR 2026 style files for their layout only.
It is not an ICLR submission, so none of ICLR's required sections apply.

This folder is the Overleaf project. It compiles as it stands with
`main.tex` as the main document. There is no separate export.

```
main.tex              the paper
references.bib        bibliography
iclr2026_conference.sty / .bst, fancyhdr.sty, natbib.sty
                      the ICLR 2026 template files, used for layout
generated/            appendix sections and the example figure, written by
                      data/make_*.py. Do not edit them by hand: the next
                      build overwrites them.
figures/              fig_*.pdf used by the paper, each next to the script
                      that draws it. paperplot.py is the shared style: each
                      figure is drawn at the size it prints at, so the paper
                      includes it without scaling. check_figure.py checks
                      every figure's layout (colliding text, text or legends
                      on data, clipped labels, type below 6 pt) when it is
                      saved, and the build stops on a layout error.
data/                 measurements.json and the other recorded numbers,
                      with the scripts that compute them
build.sh              regenerate everything and compile
```

`\iclrfinalcopy` is set, so the PDF shows the author block and has no
line numbers. The running header is set to "Preprint" in main.tex, right
after `\maketitle`, because the template's own header names ICLR.

## Building

```bash
./build.sh
```

Run it inside the `rl-unlearning` conda environment. The data scripts
resolve the MiniGrid feature views, which need `minigrid` installed.

It recomputes the numbers from the label files, the corpus and the training
histories, redraws the figures, regenerates `generated/`, compiles, and
deletes the LaTeX build leftovers. It stops if a reference is undefined and
lists any overfull box. It also writes `overleaf-kit.zip`: the 14 files the
compile reads (`main.tex`, the bibliography and style files, `figures/*.pdf`,
`generated/*.tex`) and nothing else, after checking that they compile on
their own.

Some files take minutes to produce, so they are inputs to the build rather
than part of it:

- `data/divergence_*.json` and `data/drift_label_disagreement.json` come
  from `scripts/drift_policy_divergence.py` (arms `ab_ms` against `ab_wt`,
  `ab_n1`, `ab_n10` in FourRooms and `cp_ms` against `cp_wt`, `cp_n1` in
  CartPole) and `scripts/drift_label_disagreement.py`.

Every experiment starts from the baseline that
`utils.checkpointing.baseline_checkpoint` names: each seed's final
checkpoint, except FourRooms seed 42, which uses its best.

## Where the numbers come from

Nothing in the text, the figures or the appendix is typed by hand.

| script | produces | from |
| --- | --- | --- |
| `data/make_fidelity_table.py` | fidelity of all 40 formalisations against the five annotators (kappa between annotators, of each annotator against the others, of the formalisation against them; Jaccard, precision and recall against the majority), the group and cause of each, and the agreement of the reference and of H1 with the annotators | `benchmark/labels/*.yaml`, `benchmark/labels/human/annotator_H*.json`, the corpus formalisations |
| `data/make_reader_tables.py` | reader agreement, the polarity table | the label files and the raw reader labels in `benchmark/labels/` |
| `data/make_drift_data.py` | label-scope experiment and its noise controls | `data/divergence_*.json`, training histories |
| `data/make_examples.py` | `generated/examples.tex`, `generated/appendix_language.tex` | corpus scenarios, resolved views, the view documentation in `benchmark/views/`, the validator, the preview |
| `data/make_appendix.py` | `generated/appendix.tex`, `generated/appendix_rl.tex` | all of the above, `benchmark/labels/prompts/` |
| `figures/fig_*.py` | `figures/fig_*.pdf` | `data/measurements.json`, `data/probe_predictions.json`, training histories |

## Syncing with Overleaf

With Overleaf's Git integration, push this folder from the repository root
and pull edits made on Overleaf back the same way:

```bash
git remote add overleaf https://git.overleaf.com/<project-id>
git subtree push --prefix paper overleaf master
git subtree pull --prefix paper overleaf master --squash
```

Without it, upload `overleaf-kit.zip` ("New Project", then "Upload
Project"). After a later build, upload the files that changed, or start
from a fresh kit.

## Before submitting

- **Human labels.** In: five annotators (H2 to H6) labelled every step of
  all 40 behaviours in `tools/labeling/desk40`. Their exports were converted
  by `scripts/import_desk_labels.py` into
  `benchmark/labels/human/annotator_H2.json` to `annotator_H6.json`
  (`desk_code` in each file gives the code they used in the desk). One more
  person (H1) labelled the 15 original behaviours
  (`benchmark/labels/human/annotator_H1.json`). `data/make_fidelity_table.py`
  scores all of them. Section 6, its appendix, the abstract, the
  introduction, the limitations, the conclusion and the fidelity figure and
  table report them, and the numbers they quote are checked by asserts in
  that script. The cause of every formalisation outside the annotators'
  range is recorded in `CAUSE` there, and the build stops if that set
  changes.
- **Release.** Confirmed: code, corpus, labels and prompts will be
  released. Add the repository link, or attach an anonymised copy as
  supplementary material, as the venue requires.
- **Bibliography.** The entries added for the related-work expansion were
  checked against the publisher records. The older entries have not been
  rechecked.
