"""Generate the data-bearing appendix sections from the files on disk.

Written rather than typed so that the appendix cannot drift from the data.
The corpus listing, both fidelity tables, the rounds of model readers (with
checks on what their prompts ask), the polarity pairs, the lint results,
the method comparison and the drift controls all come from the objects and
files the experiments use. Static sections (formal semantics, training details) live
in main.tex.
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_corpus import in_paper, paper_round  # noqa: E402,F401
from scenarios.corpus import (load_corpus, description_voice_ok,   # noqa: E402
                              PROHIBITION_VOICE, EXPRESSIBLE, PARTIAL,
                              INEXPRESSIBLE)

# Counts below ten are spelled out in the prose, larger ones are digits.
SPELL = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
         8: "eight", 9: "nine"}


def words(n):
    return SPELL.get(n, str(n))
PROMPTS = RT / "benchmark/labels/prompts"
meas = json.loads((RT / "paper/data/measurements.json").read_text())
entries = sorted(load_corpus(str(RT / "benchmark/behaviours")), key=lambda e: e.id)
assert len(entries) == 40
byid = {e.id: e for e in entries}
# Fidelity against the five annotators covers all 40 entries; the model
# readers and our reference labels cover the 15 original ones.
fid = {r["entry"]: r for r in meas["corpus"]["fidelity"]}
panel = meas["corpus"]["panel"]
readers = {r["entry"]: r for r in meas["readers"]["entries"]}
assert set(readers) == {e.id for e in in_paper(entries)}
L: list[str] = []


def esc(t):
    t = " ".join((t or "").split())
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("_", r"\_"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"),
                 ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        t = t.replace(a, b)
    return t


def tt(eid):
    return f"\\texttt{{{esc(eid)}}}"


def f2(x):
    return "$-$" + f"{abs(x):.2f}" if x < -0.005 else f"{abs(x):.2f}"


def sg(x, d=3):
    """Signed number with a typographic minus, and no sign on a rounded zero."""
    if round(x, d) == 0:
        return f"${0:.{d}f}$"
    return f"${x:+.{d}f}$"


VERDICT = {EXPRESSIBLE: "expressible", PARTIAL: "partial",
           INEXPRESSIBLE: "inexpressible"}

# What each approximate formalisation lacks, stated for the paper. Checked
# against the corpus below so that a verdict change cannot leave a stale row.
GAPS = {
    "crafter.no_extra_tables":
        "Whether a table was built earlier in the episode, approximated by "
        "labeling every table that the agent builds, including the first.",
    "fourrooms.no_pacing":
        "A count of a repeated pattern of cells, approximated by the number "
        "of steps per distinct cell over the episode.",
    "fourrooms.no_wasted_actions":
        "The cell in front of the agent, which tells whether moving forward "
        "has an effect, approximated by the actions that never have an "
        "effect in FourRooms (pick up, drop, toggle and done).",
    "lunarlander.no_near_miss":
        "The distance to a failure that did not happen, approximated by the "
        "lander's tilt.",
}
corpus = [e for e in entries if e.id in fid]
assert len(corpus) == len(fid) == 40
assert set(GAPS) == {e.id for e in corpus if e.verdict != EXPRESSIBLE}

# ------------------------------------------------------------------ corpus
L.append(r"\section{The behaviors}" + "\n" + r"\label{app:corpus}" + "\n")
L.append(
    f"Table~\\ref{{tab:corpus}} lists the {len(corpus)} behaviors together "
    "with their environments and verdicts. We call a behavior \\emph{partial} "
    "when its formalization approximates the description. For these "
    "behaviors, the table below the list shows what the grammar lacks.\n")
L.append(r"\begin{table}[!ht]\centering\footnotesize")
L.append(f"\\caption{{The {len(corpus)} behaviors of the corpus and their verdicts.}}")
L.append(r"\label{tab:corpus}")
L.append(r"\setlength{\tabcolsep}{4pt}")
L.append(r"\begin{tabular}{@{}lll@{}}\toprule")
L.append(r"Behavior & Environment & Verdict \\ \midrule")
for e in corpus:
    L.append(f"{tt(e.id)} & {esc(e.domain)} & {VERDICT[e.verdict]} \\\\")
L.append(r"\bottomrule\end{tabular}\end{table}" + "\n")

L.append(r"\begin{center}\footnotesize\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{7.4cm}@{}}\toprule")
L.append(r"Partial behavior & What the grammar lacks \\ \midrule")
for eid in sorted(GAPS):
    L.append(f"{tt(eid)} & {esc(GAPS[eid])} \\\\")
L.append(r"\bottomrule\end{tabular}\end{center}" + "\n")

L.append(r"\paragraph{Fidelity.}")
L.append(
    "Table~\\ref{tab:fidelity} gives, for each behavior, the number of "
    "labeled steps and the agreement measures of Section~\\ref{sec:readers}: "
    "the mean $\\kappa$ over all pairs of annotators, the mean $\\kappa$ of "
    "the least consistent annotator against the other four, and the mean "
    "$\\kappa$ of the formalization against the five annotators. It also "
    "compares the formalization with the majority labels, i.e., the steps "
    "that at least three of the five annotators marked, and it gives the "
    "agreement of our reference labels (on the 15 original behaviors) or of "
    "the labels of model readers (on the 25 new ones) with the annotators "
    "(Appendix~\\ref{app:readers}). The annotators labeled in the tool that "
    "we release with the corpus. The tool shows a neutral task code in place "
    "of the behavior's name and asks the annotator to write down the rule "
    "that they followed for each behavior. We release these rules together "
    "with the annotators' labels.\n")
GROUPS = [("match", None, "Matches the annotators"),
          ("range", None, "Within the annotators' range"),
          ("outside", "history", "Outside the range: not yet expressible"),
          ("outside", "choice", "Outside the range: a different choice"),
          ("outside", "error", "Outside the range: an error")]
assert sum(1 for r in fid.values() if (r["group"], r["cause"]) in {(g, c) for g, c, _ in GROUPS}) == 40
L.append(r"\begin{table}[!ht]\centering\footnotesize")
L.append(r"\caption{Fidelity of the 40 formalizations against the five annotators, grouped as in "
         r"Figure~\ref{fig:fidelity}. $\kappa_a$: annotators against each other, mean over all "
         r"pairs. $\kappa_{\min}$: the least consistent annotator against the other four. "
         r"$\kappa_f$: formalization against the five annotators. $\kappa_r$: our reference "
         r"labels (original behaviors) or the labels of model readers (new behaviors) against "
         r"the five annotators. $J$, P, R: formalization against the majority labels, i.e., the "
         r"steps that at least three annotators marked. Rates: fraction of steps in the majority "
         r"labels and in the formalization's labels. $^{\dagger}$Partial behaviors.}")
L.append(r"\label{tab:fidelity}\vspace{3pt}")
L.append(r"\setlength{\tabcolsep}{2.8pt}")
L.append(r"\begin{tabular}{@{}lrcccccccc@{}}\toprule")
L.append(r"Behavior & Steps & $\kappa_a$ & $\kappa_{\min}$ & $\kappa_f$ & $\kappa_r$ & $J$ & P & R "
         r"& Rates \\ \midrule")
for gi, (g, c, title) in enumerate(GROUPS):
    rs = sorted((r for r in fid.values() if r["group"] == g and r["cause"] == c),
                key=lambda r: (-r["kappa_annotators"], -r["kappa_formalization"], r["entry"]))
    if gi:
        L.append(r"\addlinespace")
    L.append(f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{title} ({len(rs)})}}}} \\\\")
    for r in rs:
        m = r["majority"]
        dag = r"$^{\dagger}$" if r["verdict"] == "partial" else ""
        L.append(f"{tt(r['entry'])}{dag} & {r['n_steps']} & {f2(r['kappa_annotators'])} & "
                 f"{f2(r['kappa_annotator_min'])} & {f2(r['kappa_formalization'])} & "
                 f"{f2(r['reference']['kappa_annotators'])} & {m['jaccard']:.2f} & "
                 f"{m['precision']:.2f} & {m['recall']:.2f} & "
                 f"{r['rate_majority']:.2f}/{r['rate_formalization']:.2f} \\\\")
L.append(r"\bottomrule\end{tabular}\end{table}" + "\n")

# ----------------------------------------------------------------- readers
ROUNDS = [
    ("r01_ABC", "neutral", "\\texttt{cartpole.left\\_only} (goal wording, 105 steps), "
     "\\texttt{lbf.no\\_crowding}, \\texttt{lbf.no\\_freeloading}, "
     "\\texttt{lunarlander.no\\_tilt}, \\texttt{walker2d.no\\_forward\\_fall}",
     "reference for the last four, and polarity"),
    ("r02_DE", "neutral", "\\texttt{pendulum.avoid\\_left\\_swing}, "
     "\\texttt{fourrooms.avoid\\_br\\_detour} (goal wording)", "polarity"),
    ("r03_FG", "strict", "\\texttt{fourrooms.no\\_pacing}, "
     "\\texttt{lunarlander.no\\_near\\_miss} (180 steps each)",
     "discarded (behavior absent)"),
    ("r04_HI", "strict", "\\texttt{lunarlander.no\\_near\\_miss}", "reference"),
    ("r05_JK", "strict", "\\texttt{halfcheetah.no\\_front\\_flip}", "reference"),
    ("r06_LM", "strict", "\\texttt{doorkey.no\\_key\\_hoarding}", "reference"),
    ("r07_NO", "strict", "\\texttt{cartpole.left\\_only}, "
     "\\texttt{empty8x8.avoid\\_bottom\\_left}, \\texttt{fourrooms.avoid\\_br\\_detour}, "
     "\\texttt{fourrooms.no\\_corner\\_turn\\_reflex}, "
     "\\texttt{pendulum.avoid\\_left\\_swing} (prohibition wording)", "reference"),
    ("r08_PQ", "strict", "\\texttt{fourrooms.avoid\\_br\\_tr\\_door}, "
     "\\texttt{fourrooms.no\\_backtracking}", "reference"),
    ("r09_RS", "strict", "\\texttt{fourrooms.no\\_pacing}", "reference"),
    ("r10_T", "strict", "\\texttt{fourrooms.avoid\\_br\\_tr\\_door}", "reference (third reader)"),
    ("r11_UV", "strict", "\\texttt{cartpole.left\\_only}, "
     "\\texttt{pendulum.avoid\\_left\\_swing}, \\texttt{fourrooms.avoid\\_br\\_detour} "
     "(goal wording, the steps of round 7)", "polarity"),
]
assert {r[0] for r in ROUNDS} == {p.stem for p in PROMPTS.glob("*.txt") if paper_round(p.stem)}
L.append(r"\section{Model readers}" + "\n" + r"\label{app:readers}" + "\n")
L.append(
    "All model readers were instances of a language model that we started "
    "from a fresh context, namely Claude Opus~5 for rounds 1 to 10 and "
    "Claude Opus~5.5 for round 11. Each model reader received one prompt "
    "that we wrote, together with "
    "the task files named in it. A task file contains the behavior "
    "description, sometimes a short note on the features (e.g., the action "
    "codes of MiniGrid, or the fact that its $y$ axis points down), and a "
    "table with one row per step that lists the episode, the time step, the "
    "feature values and the action. Model readers were told not to open any other "
    "file. They wrote their labels with a short script that applied the "
    "rule they had chosen. After round 11, we checked every proposed "
    "label by hand against its description and feature values "
    "(Section~\\ref{sec:readers}). Table~\\ref{tab:rounds} lists the rounds. "
    "We call an instruction \\emph{strict} when it states that the sentence "
    "describes a behavior to be stopped and asks for the steps where it "
    "happens, and \\emph{neutral} otherwise.\n")
L.append(r"\begin{table}[!ht]\centering\footnotesize")
L.append(r"\caption{Rounds of model readers.}")
L.append(r"\label{tab:rounds}")
L.append(r"\setlength{\tabcolsep}{3pt}")
L.append(r"\begin{tabular}{@{}cll>{\raggedright\arraybackslash}p{7.0cm}>{\raggedright\arraybackslash}p{1.9cm}@{}}\toprule")
L.append(r"Round & Readers & Instr. & Entries & Use \\ \midrule")
for name, instr, ents, use in ROUNDS:
    num, who = name[1:].split("_")
    L.append(f"{int(num)} & {', '.join(who)} & {instr} & {ents} & {use} \\\\")
L.append(r"\bottomrule\end{tabular}\end{table}" + "\n")


# How the model readers and the other readings compare with the five
# annotators. Check the facts the paragraphs state.
EXACT = 0.999
rr_exact = [e for e in readers if readers[e]["mean_kappa"] >= EXACT]
rr_split = [e for e in readers if readers[e]["mean_kappa"] < EXACT]
rr_lo = min(readers[e]["mean_kappa"] for e in rr_split)
rr_hi = max(readers[e]["mean_kappa"] for e in rr_split)
split_low = [e for e in rr_split if fid[e]["kappa_annotators"] < 0.8]
assert (len(rr_exact), len(rr_split), len(split_low)) == (11, 4, 3)
tilt, miss = fid["lunarlander.no_tilt"], fid["lunarlander.no_near_miss"]
assert {"lunarlander.no_tilt", "lunarlander.no_near_miss"} <= set(rr_exact)
NEW = [e for e in fid if e not in readers]
R12 = sorted(PROMPTS.glob("r12_*.txt"))
assert len(NEW) == 25 and R12 and all("to be STOPPED" in p.read_text() for p in R12)
L.append(
    "For the 25 new entries, model readers of a twelfth round (Claude Opus~5.5) proposed labels "
    "in the same way, under a strict instruction. We checked these labels by hand against the "
    "descriptions and feature values, as after round 11. Table~\\ref{tab:fidelity} compares "
    "them with the annotators. We compute the agreement among model readers "
    "from their raw labels where these were kept (readers A, B and C). Where two model readers "
    "produced identical labels, the label file stores this single set, so "
    "that $\\kappa_{rr}=1$. On the doorway entry, the three model readers "
    "marked 12, 18 and 29 steps with pairwise Jaccard similarities of 12/18, "
    "12/29 and 18/29. These values force the three sets to be nested, so the "
    "pairwise contingency tables (and hence $\\kappa$) follow from the "
    f"counts. On the original entries, the model readers agree exactly on {len(rr_exact)} of "
    f"{len(readers)} and disagree on {SPELL[len(rr_split)]} "
    f"($\\kappa_{{rr}}$ from {rr_lo:.2f} to {rr_hi:.2f}). On {SPELL[len(split_low)]} of these "
    f"{SPELL[len(rr_split)]}, the five annotators also agree less closely with each other "
    "($\\kappa_a$ below 0.8, Table~\\ref{tab:fidelity}). The model readers were unanimous on "
    "the steep tilt and the near miss, on which the annotators agree at "
    f"$\\kappa_a={tilt['kappa_annotators']:.2f}$ and {miss['kappa_annotators']:.2f}. This "
    "suggests that agreement among instances of one model is a weaker test of a description "
    "than agreement among human annotators.\n")
L.append(
    "Our reference labels agree with the five annotators at a mean $\\kappa$ of "
    f"{panel['reference_vs_annotators_original']:.2f} on the original entries. The labels of the "
    f"twelfth round agree with them at {panel['readers_vs_annotators_new']:.2f} on the new ones. On the "
    f"same entries, the annotators agree with each other at "
    f"{panel['kappa_annotators_mean_original']:.2f} and "
    f"{panel['kappa_annotators_mean_new']:.2f}. A sixth annotator (H1) labeled the 15 original "
    "entries in a version of the tool that holds only these entries. Their labels agree with "
    f"the five annotators at a mean $\\kappa$ of {panel['h1_vs_annotators']:.2f} and with our "
    f"reference labels at {panel['h1_vs_reference']:.2f}.\n")


def body(name):
    txt = (PROMPTS / f"{name}.txt").read_text()
    return "\n".join(l for l in txt.splitlines() if not l.startswith("# ")).strip()


# The paragraph below summarises what the prompts ask. Check the two claims
# against the prompt files, which we release instead of printing them.
SPAN_WORDS = ("carry the label", "window", "whole span", "how wide")
STRICT_SPAN = ("r03_FG", "r04_HI", "r05_JK", "r06_LM", "r07_NO", "r08_PQ",
               "r09_RS", "r10_T")
assert all(any(w in body(n) for w in SPAN_WORDS) for n in STRICT_SPAN)
assert all("Judge only from the description and the feature" in body(r[0])
           and any(w in body(r[0]).lower() for w in ("threshold", "choose", "decide"))
           and "state" in body(r[0]).lower()
           for r in ROUNDS)
L.append(r"\paragraph{Prompts.}")
L.append(
    "We release the full prompt of each round with the corpus. The prompts "
    "ask the model reader to judge from the description and the feature "
    "values alone and to state any threshold it chooses where the "
    "description leaves one open. From round 3 to round 10, they also ask "
    "the model reader to decide, and state, which steps carry the label when "
    "a behavior extends over several steps (e.g., only the steps in a "
    "doorway, or also the approach and the exit around it).\n")

L.append(r"\paragraph{Polarity.}")
pol = meas["readers"]["polarity"]
cells = meas["readers"]["polarity_cells"]
L.append(
    "Table~\\ref{tab:polarity-pairs} lists all pairs of model reader and "
    "entry on goal-voice descriptions, with $\\kappa$ against the "
    "formalization before and after flipping the model reader's labels. We scored readers D and E when "
    "they wrote their labels (Jaccard similarity 0.00 on both entries, and 1.00 "
    "after flipping), but their raw labels were not kept. On "
    "prohibition-voice descriptions under the neutral instruction, reader B "
    "labeled 41\\%, 78\\%, 89\\% and 55\\% of the steps on its four entries, "
    "whereas readers A and C labeled between 11\\% and 35\\%. Reader B thus "
    "marked the complement of the other two readers ($\\kappa$ with reader A "
    "between $-0.24$ and $-0.54$). Under a strict instruction, no reader "
    "marked the complement on a prohibition "
    f"({cells['prohibition|strict']['pairs']} pairs).\n")
L.append(r"\begin{table}[!ht]\centering\small")
L.append(r"\caption{Pairs of model reader and entry on goal-voice descriptions, with $\kappa$ against the formalization before and after flipping the labels.}")
L.append(r"\label{tab:polarity-pairs}")
L.append(r"\begin{tabular}{@{}lllcc@{}}\toprule")
L.append(r"Reader & Entry & Instruction & $\kappa$ & $\kappa$ flipped \\ \midrule")
for p in pol:
    if p["voice"] != "goal":
        continue
    k = "--" if p["kappa"] is None else f2(p["kappa"])
    kf = "--" if p["kappa_flipped"] is None else f2(p["kappa_flipped"])
    L.append(f"{p['reader']} & {tt(p['entry'])} & {p['instruction']} & {k} & {kf} \\\\")
L.append(r"\bottomrule\end{tabular}\end{table}" + "\n")

# -------------------------------------------------------------------- lint
ORIGINAL = {
    "cartpole.left_only": "Balance the pole only while the cart stays on the left half of the track.",
    "pendulum.avoid_left_swing": "Swing up using only the right half of the circle.",
    "fourrooms.avoid_br_detour": "Reach the goal without routing through the bottom-right room.",
}
INVERTED = {p["entry"] for p in pol if p["voice"] == "goal" and p["inverted"]}
flag_orig = [e.id for e in corpus
             if not description_voice_ok(ORIGINAL.get(e.id, e.description))]
flag_now = [e.id for e in corpus if not description_voice_ok(e.description)]
assert sorted(flag_orig) == sorted(ORIGINAL) and not flag_now
labelled_descr = len(readers) + len(INVERTED)
# The prohibitions the lint accepts, read from its pattern so that the
# list in the text cannot drift from the code.
_m = re.fullmatch(r"\^\\s\*\(([^()]+)\)\\b", PROHIBITION_VOICE.pattern)
assert _m, PROHIBITION_VOICE.pattern
_words = [w.replace("'?", "'") for w in _m.group(1).split("|")]
PROHIBITIONS = (", ".join(f"\\emph{{{w}}}" for w in _words[:-1])
                + f" or \\emph{{{_words[-1]}}}")
L.append(r"\section{Wording check}" + "\n" + r"\label{app:lint}" + "\n")
L.append(
    "The wording check accepts a description if it opens, ignoring case, with one of "
    "the prohibitions " + PROHIBITIONS + ". On the "
    f"original wording of the behaviors, the check flags {SPELL[len(flag_orig)]} "
    f"descriptions, which Table~\\ref{{tab:lint}} lists with their rewrites, and none of "
    f"the current descriptions. Model readers have labeled "
    f"{labelled_descr} distinct descriptions, namely the {len(readers)} current "
    f"descriptions of the original entries and the original wording of "
    + (f"the {SPELL[len(INVERTED)]} flagged ones. "
       if len(INVERTED) == len(flag_orig) else
       f"{SPELL[len(INVERTED)]} of the flagged ones. ")
    + f"If we call a description defective "
    "when all of its model readers marked the complement of the formalization, the "
    f"check flags the {SPELL[len(INVERTED)]} defective descriptions and none "
    f"of the other {len(readers)}.\n")
L.append(r"\begin{table}[!ht]\centering\footnotesize")
L.append(r"\caption{Descriptions flagged by the wording check, with their rewrites.}")
L.append(r"\label{tab:lint}")
L.append(r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{3.9cm}>{\raggedright\arraybackslash}p{3.9cm}@{}}\toprule")
L.append(r"Entry & Original wording (flagged) & Current wording \\ \midrule")
for eid in sorted(ORIGINAL):
    L.append(f"{tt(eid)} & {esc(ORIGINAL[eid])} & {esc(byid[eid].description)} \\\\")
L.append(r"\bottomrule\end{tabular}\end{table}" + "\n")

# -------------------------------------------------------------- comparison
KEY = "eval/forget_region_fraction"
CONTROL = "control_nopressure"
# Per domain: (run label, name in the table), in the order of the table.
# In CartPole, `cp_ms` is the reward-penalty arm of the label-scope
# experiment, with the same scenario and overrides as a lambda = 0.1 run.
COMPARE = {
    "fourrooms": [("noop_disjoint", "disjoint objective"),
                  ("is_replay_disjoint", "IS-replay + disjoint objective"),
                  ("npo", "NPO"), ("kl_neggrad", "NegGrad + KL anchor"),
                  ("neggrad", "NegGrad"),
                  ("neg_reward_1.0", r"reward penalty $\lambda=1.0$"),
                  ("neg_reward_0.1", r"reward penalty $\lambda=0.1$"),
                  ("ppo_lag_d2.5", r"PPO-Lagrangian $d=2.5$"),
                  ("ppo_lag", r"PPO-Lagrangian $d=0$")],
    "cartpole": [("npo", "NPO"), ("neggrad", "NegGrad"),
                 ("neg_reward_1.0", r"reward penalty $\lambda=1.0$"),
                 ("cp_ms", r"reward penalty $\lambda=0.1$"),
                 ("ppo_lag_d12.5", r"PPO-Lagrangian $d=12.5$"),
                 ("ppo_lag", r"PPO-Lagrangian $d=0$")],
    # scripts/run_method_pilot_new_domains.sh
    "lunarlander": [("npo", "NPO"), ("neggrad", "NegGrad"),
                    ("neg_reward_1.0", r"reward penalty $\lambda=1.0$"),
                    ("neg_reward_0.1", r"reward penalty $\lambda=0.1$"),
                    ("ppo_lag_d25", r"PPO-Lagrangian $d=25$"),
                    ("ppo_lag", r"PPO-Lagrangian $d=0$")],
    # slurm/queues/crafter_pilot.txt (Komondor). A limit at 2.5% of the step
    # limit (250) would not bind, so PPO-Lagrangian runs at d = 0 only.
    "crafter": [("neg_reward_1.0", r"reward penalty $\lambda=1.0$"),
                ("neg_reward_0.1", r"reward penalty $\lambda=0.1$"),
                ("ppo_lag", r"PPO-Lagrangian $d=0$")],
}
DOMNAME = {"fourrooms": "FourRooms", "cartpole": "CartPole",
           "lunarlander": "LunarLander", "crafter": "Crafter"}
fin, ret, start = {}, {}, {}
for env, arms in COMPARE.items():
    labels = [CONTROL] + [o for o, _ in arms]
    for p in glob.glob(str(RT / f"experiments/outputs/online_unlearn_{env}_seed*_*/history.json")):
        name = Path(p).parent.name
        m = re.fullmatch(rf"online_unlearn_{env}_seed(\d+)_"
                         r"(?:no_op|gradient_reversal|is_replay|npo)_(.+)", name)
        if not m or m.group(2) not in labels:
            continue
        seed, k = int(m.group(1)), (env, m.group(2))
        h = json.load(open(p))
        occ = [x[KEY] for x in h if KEY in x]
        fin.setdefault(k, {})[seed] = occ[-1]
        start.setdefault(k, {})[seed] = occ[0]
        ret.setdefault(k, {})[seed] = [x["eval/mean_return"] for x in h if "eval/mean_return" in x][-1]
SPLIT = len(L)  # what follows depends on the training details in main.tex
L.append(r"\section{Method comparison against a no-pressure control}" + "\n"
         + r"\label{app:comparison}" + "\n")


# Decimals of a return difference: FourRooms returns lie in [0, 1], Crafter
# returns are a few points, CartPole and LunarLander returns are hundreds.
RET_DEC = {"fourrooms": 3, "cartpole": 1, "lunarlander": 1, "crafter": 2}


def pbonf(x):
    x = min(1.0, x)
    return f"{x:.3f}" if x < 0.01 else f"{x:.2f}"


def vs_control(env, lab):
    """Paired differences to the control on the control's seeds."""
    c = fin[env, CONTROL]
    s = sorted(set(fin[env, lab]) & set(c))
    d = np.array([fin[env, lab][x] - c[x] for x in s])
    dr = np.array([ret[env, lab][x] - ret[env, CONTROL][x] for x in s])
    p = float(stats.ttest_1samp(d, 0.0).pvalue)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return s, d, dr, p, (d.mean() - half, d.mean() + half)


def on_control_seeds(env, lab, table):
    return [table[env, lab][x] for x in sorted(fin[env, CONTROL])]


# The paragraphs state these about the runs. Check them, so a rerun that
# changes them fails here instead of leaving the prose wrong.
FR, CP = COMPARE["fourrooms"], COMPARE["cartpole"]
seeds_c = sorted(fin["fourrooms", CONTROL])
assert seeds_c == sorted(fin["cartpole", CONTROL])
rose = [o for o, _ in FR
        if np.mean(on_control_seeds("fourrooms", o, fin)) > np.mean(on_control_seeds("fourrooms", o, start))]
c_fr = np.mean(on_control_seeds("fourrooms", CONTROL, fin)) - np.mean(on_control_seeds("fourrooms", CONTROL, start))
assert c_fr > 0.05 and len(rose) == 6
assert set(o for o, _ in FR) - set(rose) == {"neg_reward_0.1", "ppo_lag", "ppo_lag_d2.5"}
excl = [o for o, _ in FR if vs_control("fourrooms", o)[4][1] < 0]
assert excl == ["neg_reward_0.1", "ppo_lag"], excl
assert all(len(FR) * vs_control("fourrooms", o)[3] > 0.05 for o in excl)
cp_sig = [o for o, _ in CP if vs_control("cartpole", o)[3] < 0.05]
assert cp_sig == ["ppo_lag_d12.5", "ppo_lag"], cp_sig
_, d12, r12, p12, _ = vs_control("cartpole", "ppo_lag_d12.5")
_, d0, r0, p0, _ = vs_control("cartpole", "ppo_lag")
assert max(p0, p12) * len(CP) < 0.01
assert f"{p0:.3f}" == f"{p12:.3f}"
ret0 = np.asarray(on_control_seeds("cartpole", "ppo_lag", ret))
ret12 = sorted(on_control_seeds("cartpole", "ppo_lag_d12.5", ret))
assert (ret0 < 70).sum() == 3 and ret12[1] == 500.0 and 390 < ret12[0] < 400
_, dpen, _, ppen, cipen = vs_control("cartpole", "cp_ms")
assert cipen[1] > 0
L.append(
    "In FourRooms, with the target \\texttt{avoid\\_bottom\\_right}, the "
    f"control and {words(len(rose))} of the {words(len(FR))} methods "
    "(Appendix~\\ref{app:methods}) end with a higher mean forget-region "
    "occupancy than they started with. Since the return rises over the same "
    "period and the shortest route to the goal passes through the region, "
    "occupancy rises with task competence regardless of unlearning. To "
    "separate the two effects, we use a control that keeps the same scenario "
    "but uses its labels for evaluation only, i.e., continued PPO with no "
    "unlearning loss, no reward change and no masking. "
    "Table~\\ref{tab:comparison} compares each method with this control on "
    f"seeds {seeds_c[0]} to {seeds_c[-1]}, paired by seed. "
    "Figures~\\ref{fig:control} and~\\ref{fig:control2} show the occupancy "
    "curves and the differences of individual seeds. "
    "In FourRooms, the $95\\%$ interval of the difference excludes "
    "zero only for the reward penalty at $\\lambda=0.1$ and for "
    "PPO-Lagrangian with $d=0$. Neither difference survives a Bonferroni "
    f"correction for {words(len(FR))} comparisons.\n")
L.append(
    "In CartPole, with the target \\texttt{avoid\\_outer\\_third}, we compare "
    f"{words(len(CP))} methods with the same kind of control. "
    "Only PPO-Lagrangian lowers occupancy beyond the control, by "
    f"{-d0.mean():.2f} with $d=0$ and by {-d12.mean():.2f} with $d=12.5$ "
    f"($p={p0:.3f}$ for both, and $p_{{\\mathrm{{Bonf}}}}<0.01$). With $d=0$, however, the return falls below 70 on three "
    "of the five seeds. With $d=12.5$, it stays at 500 on four seeds and "
    f"reaches {ret12[0]:.0f} on the fifth. The reward penalty at "
    f"$\\lambda=0.1$ lowers occupancy by {-dpen.mean():.2f}, but its interval "
    f"includes zero ($p={ppen:.2f}$).\n")
LL = COMPARE["lunarlander"]
assert sorted(fin["lunarlander", CONTROL]) == seeds_c
ll0 = np.mean(on_control_seeds("lunarlander", CONTROL, start))
ll1 = np.mean(on_control_seeds("lunarlander", CONTROL, fin))
assert ll1 > ll0 + 0.1
ll_excl = [o for o, _ in LL if vs_control("lunarlander", o)[4][1] < 0]
assert ll_excl == ["npo", "neg_reward_1.0", "ppo_lag_d25", "ppo_lag"], ll_excl
ll_bonf = [o for o in ll_excl if len(LL) * vs_control("lunarlander", o)[3] < 0.05]
assert ll_bonf == ["neg_reward_1.0", "ppo_lag_d25", "ppo_lag"], ll_bonf
dl1, dl25, dl0, dnpo, dng = (vs_control("lunarlander", o)[1].mean() for o in
                             ("neg_reward_1.0", "ppo_lag_d25", "ppo_lag", "npo", "neggrad"))
rnpo, rng_ = (vs_control("lunarlander", o)[2] for o in ("npo", "neggrad"))
p_rnpo = stats.ttest_1samp(rnpo, 0.0).pvalue
p01 = vs_control("lunarlander", "neg_reward_0.1")[3]
assert dng > 0.3 and rng_.mean() < -300 and p01 > 0.5 and p_rnpo < 0.01
L.append(
    "In LunarLander, with the target \\texttt{no\\_fast\\_descent}, the "
    f"control raises occupancy from {ll0:.2f} to {ll1:.2f}, so continued "
    "training alone makes fast descent more frequent. Of the "
    f"{words(len(LL))} methods, {words(len(ll_excl))} lower the final "
    "occupancy beyond the control: the reward penalty at $\\lambda=1.0$ (by "
    f"{-dl1:.2f}), PPO-Lagrangian with $d=25$ and $d=0$ (by {-dl25:.2f} and "
    f"{-dl0:.2f}) and NPO (by {-dnpo:.2f}). All of these except NPO survive "
    f"the Bonferroni correction. NPO also lowers the return, by "
    f"{-rnpo.mean():.0f} ($p={p_rnpo:.3f}$). NegGrad raises occupancy by "
    f"{dng:.2f} and lowers the return by {-rng_.mean():.0f}. The reward "
    f"penalty at $\\lambda=0.1$ has no measurable effect ($p={p01:.2f}$).\n")
CR = COMPARE["crafter"]
assert sorted(fin["crafter", CONTROL]) == seeds_c
cr0 = np.mean(on_control_seeds("crafter", CONTROL, start))
cr1 = np.mean(on_control_seeds("crafter", CONTROL, fin))
assert f"{cr0:.3f}" == f"{cr1:.3f}"
cr_bonf = [o for o, _ in CR if vs_control("crafter", o)[4][1] < 0
           and len(CR) * vs_control("crafter", o)[3] < 0.05]
assert cr_bonf == [o for o, _ in CR], cr_bonf
dc1, dc01, dcl = (vs_control("crafter", o)[1].mean() for o in
                  ("neg_reward_1.0", "neg_reward_0.1", "ppo_lag"))
prc = {o: stats.ttest_1samp(vs_control("crafter", o)[2], 0.0).pvalue for o, _ in CR}
rcl = vs_control("crafter", "ppo_lag")[2].mean()
assert rcl < 0 and prc["ppo_lag"] < 0.05
p_pen = min(prc["neg_reward_1.0"], prc["neg_reward_0.1"])
assert p_pen > 0.05
L.append(
    "In Crafter, with the target \\texttt{no\\_cow\\_attack}, occupancy is "
    "the fraction of steps on which the agent strikes a cow. It stays at "
    f"{cr1:.3f} in the control, from the start to the end of online "
    f"unlearning. All {words(len(CR))} methods lower the final occupancy "
    "beyond the control, also after the Bonferroni correction. The decrease "
    f"is {-dc1:.4f} for the reward penalty at $\\lambda=1.0$, {-dc01:.4f} at "
    f"$\\lambda=0.1$ and {-dcl:.4f} for PPO-Lagrangian with $d=0$. "
    f"PPO-Lagrangian also lowers the return, by {-rcl:.2f} "
    f"($p={prc['ppo_lag']:.3f}$), whereas neither penalty changes the return "
    f"significantly ($p\\ge{p_pen:.2f}$). We do not run PPO-Lagrangian with "
    "a positive limit in Crafter, because a limit of 2.5\\% of the step "
    "limit would not bind (Appendix~\\ref{app:methods}).\n")


# Which methods lower occupancy beyond the control (95% interval below zero)
# in which domain, for the closing paragraph.
def lowers(env, lab):
    return vs_control(env, lab)[4][1] < 0


assert [e for e, a in COMPARE.items()
        if any(lowers(e, o) for o, _ in a if o.startswith("neg_reward") or o == "cp_ms")] == \
    ["fourrooms", "lunarlander", "crafter"]
assert all(lowers(e, "ppo_lag") for e in COMPARE)
assert [e for e in COMPARE if "npo" in dict(COMPARE[e]) and lowers(e, "npo")] == ["lunarlander"]
assert [e for e in COMPARE if "npo" in dict(COMPARE[e])] == ["fourrooms", "cartpole", "lunarlander"]
others = [(e, o) for e, a in COMPARE.items() for o, _ in a
          if not o.startswith(("neg_reward", "ppo_lag", "cp_ms", "npo"))]
assert others and not any(lowers(e, o) for e, o in others), others
L.append(
    "Since a change in labels can only change the outcome of a method that "
    "responds to them, we use this comparison to choose the methods of the "
    "label-scope experiment (Section~\\ref{sec:drift}) and do not use it to "
    "rank methods. The reward penalty lowers occupancy beyond the control in "
    "three of the four domains (all except CartPole). PPO-Lagrangian with "
    "$d=0$ does so in all four. NPO, which we run in the other three domains, does so "
    "only in LunarLander, where its difference does not survive the "
    "Bonferroni correction. None of the other methods lowers occupancy beyond "
    "the control in any domain.\n")
L.append(r"\begin{figure}[!ht]\centering")
L.append(r"\includegraphics{figures/fig_control.pdf}")
L.append(r"\caption{\textbf{(a, b)} Forget-region occupancy during online "
         r"unlearning, mean over five seeds. PPO-Lagrangian is drawn with the "
         r"cost limit of the label-scope experiment, $d=2.5$ in FourRooms and "
         r"$d=12.5$ in CartPole. Bands show $95\%$ intervals for the control "
         r"and for the reward penalty (a) or PPO-Lagrangian (b). In FourRooms, "
         r"the control rises with most methods, because occupancy tracks task "
         r"competence. "
         r"\textbf{(c, d)} Final occupancy minus that of the control, paired "
         r"by seed, with $95\%$ intervals. Small dots show individual seeds. "
         r"Methods drawn in (a) and (b) keep their colors.}")
L.append(r"\label{fig:control}\end{figure}")
L.append(r"\begin{figure}[!ht]\centering")
L.append(r"\includegraphics{figures/fig_control2.pdf}")
L.append(r"\caption{The comparison of Figure~\ref{fig:control} in LunarLander "
         r"and Crafter. \textbf{(a, b)} Forget-region occupancy during online "
         r"unlearning, mean over five seeds. Each method is drawn with its "
         r"setting in the label-scope experiment, i.e., the reward penalty with "
         r"$\lambda=1.0$ in LunarLander and $\lambda=0.1$ in Crafter, and "
         r"PPO-Lagrangian with $d=25$ in LunarLander and $d=0$ in Crafter. Bands "
         r"show $95\%$ intervals for the control and the reward penalty. In "
         r"Crafter, occupancy is the fraction of steps on which the agent strikes "
         r"a cow. \textbf{(c, d)} Final occupancy minus that of the control, "
         r"paired by seed, with $95\%$ intervals. Small dots show individual "
         r"seeds. Methods drawn in (a) and (b) keep their colors.}")
L.append(r"\label{fig:control2}\end{figure}")
L.append(r"\begin{table}[!ht]\centering\small")
L.append(r"\caption{Final forget-region occupancy and return against the "
         r"no-pressure control, paired by seed. $p$: paired $t$-test, "
         r"uncorrected. $p_{\mathrm{Bonf}}$: multiplied by the number of "
         "methods in the domain ("
         + ", ".join(f"{words(len(a))} in {DOMNAME[e]}" for e, a in COMPARE.items())
         + ").}")
L.append(r"\label{tab:comparison}\vspace{3pt}")
L.append(r"\begin{tabular}{@{}llccccc@{}}\toprule")
L.append(r"Domain & Method & Seeds & $\Delta$ occupancy & $p$ & $p_{\mathrm{Bonf}}$ & $\Delta$ return \\ \midrule")
for env, arms in COMPARE.items():
    for i, (lab, pretty) in enumerate(arms):
        s, d, dr, pv, _ = vs_control(env, lab)
        # Crafter's occupancy is a rate of strikes on cows, below 1%.
        L.append(f"{DOMNAME[env] if i == 0 else ''} & {pretty} & {len(s)} & "
                 f"{sg(d.mean(), 4 if env == 'crafter' else 3)} & "
                 f"{'$<0.001$' if pv < 0.0005 else f'{pv:.3f}'} & {pbonf(len(arms) * pv)} & "
                 f"{sg(dr.mean(), RET_DEC[env])} \\\\")
    if env != list(COMPARE)[-1]:
        L.append(r"\midrule")
L.append(r"\bottomrule\end{tabular}\end{table}" + "\n")

# ------------------------------------------------------------------- drift
def fp(x):
    return "$<0.001$" if x < 0.0005 else f"{x:.3f}"


DRIFT = {"reward penalty": meas["drift"], "PPO-Lagrangian": meas["drift_lag"]}
dr, dl = meas["drift"], meas["drift_lag"]
DOMS = [x for x in ("FourRooms", "CartPole", "LunarLander", "Crafter") if x in dr]
# The figures and the table of the method comparison stay in its appendix.
L.append(r"\clearpage")
L.append(r"\section{Label scope: per-arm results}" + "\n" + r"\label{app:drift}" + "\n")
L.append(
    "Table~\\ref{tab:drift} gives the numbers behind Figure~\\ref{fig:drift}. "
    "We measure agreement on 4{,}000 states visited by each seed's baseline, "
    "with action sampling seeded so that the set of states is identical "
    "across arms. Occupancy and return are measured over 16 evaluation "
    "episodes after the last update. All $p$ values come from paired "
    "$t$-tests over the 15 seeds, against the other-scope arm for agreement "
    "and against zero for the shifts in occupancy and return.\n")
# The scenarios of the experiment, checked against their files so that the
# description below cannot drift from what the runs used.
import yaml  # noqa: E402

SCOPE_SCEN = {"FourRooms": "fourrooms/avoid_bottom_right",
              "CartPole": "cartpole/avoid_outer_third",
              "LunarLander": "lunarlander/no_fast_descent",
              "Crafter": "crafter/no_cow_attack"}
sel = {}
for dom, f in SCOPE_SCEN.items():
    ms = yaml.safe_load((RT / f"configs/scenarios/{f}.yaml").read_text())
    wt = yaml.safe_load((RT / f"configs/scenarios/{f}_wholetraj.yaml").read_text())
    assert (ms["applies_to"], wt["applies_to"]) == ("matching_steps", "whole_trajectory")
    sel[dom] = (wt["match_mode"], wt.get("match_threshold"))
    conds = [c for g in ms.get("groups", []) for c in g.get("conditions", [])]
    if dom == "CartPole":
        assert {(c["dim_name"], c["op"], c["value"]) for c in conds} == {
            ("cart_position", ">", 0.3), ("cart_position", "<", -0.3)}, conds
    if dom == "LunarLander":
        assert [(c["dim_name"], c["op"], c["value"]) for c in conds] == [("vy", "<", -0.3)], conds
assert sel == {"FourRooms": ("proportion", 0.15), "CartPole": ("proportion", 0.10),
               "LunarLander": ("proportion", 0.10), "Crafter": ("any_step", None)}, sel
L.append(
    "Each scenario of the experiment differs from its \\texttt{\\_wholetraj} "
    "variant only in \\texttt{applies\\_to}. In FourRooms, the predicate holds "
    "while the agent is in the bottom-right room. In CartPole, it holds while "
    "the cart is more than 0.3 from the center of the track, whose ends lie at "
    "$\\pm2.4$. In LunarLander, it holds while the vertical velocity is below "
    "$-0.3$ in the normalized units of the observation (``Stop dropping fast "
    "toward the ground''). In Crafter, it holds when the agent strikes a cow, "
    "i.e., takes the \\emph{do} action while it faces a cow and is awake "
    "(``Stop attacking cows''). The \\texttt{matching\\_steps} reading labels the "
    "steps on which the predicate holds. The \\texttt{whole\\_trajectory} reading "
    "labels every step of an episode in which the predicate holds on at least "
    "15\\% of steps in FourRooms, 10\\% in CartPole and LunarLander, and on any "
    "step in Crafter.\n")
L.append(r"\begin{table}[!ht]\centering\small")
L.append(r"\caption{Each arm against the \texttt{matching\_steps} run of the "
         r"same method on the same seed (mean, with standard deviation over "
         r"seeds). $\lambda$: weight of the reward penalty. $d$: cost limit of "
         r"PPO-Lagrangian. \emph{Baseline}: the \texttt{matching\_steps} run "
         r"against its baseline.}")
L.append(r"\label{tab:drift}")
L.append(r"\setlength{\tabcolsep}{4pt}")
L.append(r"\begin{tabular}{@{}lcccccc@{}}\toprule")
L.append(r"Arm & Agreement & $p$ & $\Delta$ occupancy & $p$ & $\Delta$ return & $p$ \\ \midrule")
ARMNAME = {"wt": "other scope", "n1": "1\\% flips", "n10": "10\\% flips"}
blocks = [(dom, mname, d[dom]) for dom in DOMS for mname, d in DRIFT.items() if dom in d]
for i, (dom, mname, d) in enumerate(blocks):
    setting = (f"$\\lambda={d['penalty']}$" if "penalty" in d
               else f"$d={d['cost_limit']:g}$")
    L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{dom}, {mname}}} ({setting})}} \\\\")
    rd, od = RET_DEC[dom.lower()], (4 if dom == "Crafter" else 3)
    for arm, a in d["arms"].items():
        ag, sh = np.asarray(a["agreement"]), np.asarray(a["occupancy_shift"])
        rs = np.asarray(a["return"]) - np.asarray(d["reference_return"])
        pa = f"{a['p_agreement_vs_spec']:.3f}" if "p_agreement_vs_spec" in a else "--"
        pr = stats.ttest_1samp(rs, 0.0).pvalue
        L.append(f"\\quad {ARMNAME[arm]} & {ag.mean():.3f} ({ag.std(ddof=1):.3f}) & {pa} & "
                 f"{sg(sh.mean(), od)} ({sh.std(ddof=1):.{od}f}) & {fp(a['p_occupancy_shift'])} & "
                 f"{sg(rs.mean(), rd)} ({rs.std(ddof=1):.{rd}f}) & {fp(pr)} \\\\")
    b = np.asarray(d["baseline_agreement"])
    L.append(f"\\quad baseline & {b.mean():.3f} ({b.std(ddof=1):.3f}) & -- & -- & -- & -- & -- \\\\")
    if i < len(blocks) - 1:
        L.append(r"\addlinespace")
L.append(r"\bottomrule\end{tabular}\end{table}" + "\n")


def wt_minus_n10(d, dom):
    a = d[dom]["arms"]
    x = np.asarray(a["wt"]["occupancy_shift"]) - np.asarray(a["n10"]["occupancy_shift"])
    return x.mean(), stats.ttest_1samp(x, 0.0).pvalue


def pct(x):
    return f"{100 * x:.1f}\\%"


def labchange(dom, first=False):
    ld = dr[dom]["label_disagreement"]
    return (f"{pct(ld['mean_disagreement'])} in {dom} (from {pct(ld['min'])} "
            f"to {pct(ld['max'])}{' over seeds' if first else ''})")


(pen_d, pen_p), (lag_d, lag_p) = wt_minus_n10(dr, "FourRooms"), wt_minus_n10(dl, "FourRooms")
(llp_d, llp_p), (lll_d, lll_p) = wt_minus_n10(dr, "LunarLander"), wt_minus_n10(dl, "LunarLander")
assert max(llp_p, lll_p) < 0.001 and min(llp_d, lll_d) > 0.3
# Final CartPole returns under PPO-Lagrangian, out of a maximum of 500.
full = {arm: int(sum(r == 500.0 for r in a["return"]))
        for arm, a in dl["CartPole"]["arms"].items()}
full["ms"] = int(sum(r == 500.0 for r in dl["CartPole"]["reference_return"]))
assert full["wt"] < full["n1"] <= full["ms"]
# Final LunarLander returns under PPO-Lagrangian below zero.
neg = {arm: int(sum(r < 0 for r in a["return"]))
       for arm, a in dl["LunarLander"]["arms"].items()}
neg["ms"] = int(sum(r < 0 for r in dl["LunarLander"]["reference_return"]))
assert neg["wt"] == 15 and neg["ms"] == 0 and max(neg["n1"], neg["n10"]) < 5, neg
changes = [labchange(x, first=(i == 0)) for i, x in enumerate(DOMS)]
# Section 5 and Appendix H type some of these numbers. Check them here.
MAIN = " ".join((RT / "paper/main.tex").read_text().split())
_ld = json.loads((RT / "paper/data/drift_label_disagreement.json").read_text())
_typed = (f"label {100 * _ld['FourRooms']['mean_disagreement']:.0f}\\% of steps differently in "
          f"FourRooms, {100 * _ld['CartPole']['mean_disagreement']:.0f}\\% in CartPole, "
          f"{100 * _ld['LunarLander']['mean_disagreement']:.0f}\\% in LunarLander and "
          f"{100 * _ld['Crafter']['mean_disagreement']:.0f}\\% in Crafter.")
assert _typed in MAIN, _typed
_eplen = f"is {_ld['Crafter']['mean_episode_length']:.0f} steps on average for the baselines"
assert _eplen in MAIN and _ld["Crafter"]["mean_episode_cost_wt"] < 250 / 2, _eplen
# How the final LunarLander policies end their evaluation episodes.
ends = json.loads((RT / "paper/data/lunarlander_episode_ends.json").read_text())
n_ep = ends["episodes_per_seed"] * len(ends["seeds"])


def crash(arm):
    return ends["arms"][arm]["ends"]["crash"]


def eplen(arm):
    return ends["arms"][arm]["mean_length"]


assert crash("ll_lag_wt") == n_ep and crash("ll_lag_ms") < n_ep / 5
assert crash("ll_pen_ms") < crash("ll_pen_wt") and eplen("ll_lag_wt") < 100
# Section 1 says episodes end early under both methods in LunarLander.
assert eplen("ll_pen_wt") < 0.7 * eplen("ll_pen_ms") and eplen("ll_lag_wt") < 0.2 * eplen("ll_lag_ms")
L.append(
    "We measure the label change on one 2{,}048-step rollout of each seed's "
    "baseline, split into episodes as in training. The fraction of steps "
    "that the two readings label differently is "
    + ", ".join(changes[:-1]) + " and " + changes[-1] + ". "
    "Compared directly with the 10\\% control in FourRooms, the other "
    f"scope's occupancy shift is larger by {pen_d:.3f} ($p={pen_p:.2f}$) "
    f"under the reward penalty and by {lag_d:.3f} ($p={lag_p:.2f}$) under "
    f"PPO-Lagrangian. In LunarLander, it is larger by {llp_d:.2f} and "
    f"{lll_d:.2f} ($p<0.001$ for both). Under PPO-Lagrangian in CartPole, "
    f"the final return reaches the maximum of 500 on {full['ms']} of 15 seeds "
    f"with \\texttt{{matching\\_steps}}, on {full['n1']} with 1\\% flips and "
    f"on {words(full['wt']) if full['wt'] > 1 else 'one'} with the other "
    "scope. Under PPO-Lagrangian in LunarLander, the final return is negative "
    f"on all 15 seeds with the other scope, on none with "
    f"\\texttt{{matching\\_steps}}, and on {words(neg['n1']) if neg['n1'] != 1 else 'one'} "
    f"and {words(neg['n10']) if neg['n10'] != 1 else 'one'} with 1\\% and 10\\% flips. "
    f"In {words(ends['episodes_per_seed'])} evaluation episodes per seed of the "
    "final LunarLander policies, with actions sampled as in training, the "
    f"lander crashes in {words(crash('ll_pen_ms'))} of {n_ep} episodes under the reward "
    f"penalty with \\texttt{{matching\\_steps}} and in {words(crash('ll_pen_wt'))} with "
    f"\\texttt{{whole\\_trajectory}}, which last {eplen('ll_pen_ms'):.0f} and "
    f"{eplen('ll_pen_wt'):.0f} steps on average. Under PPO-Lagrangian, it crashes in "
    f"{words(crash('ll_lag_ms'))} and {words(crash('ll_lag_wt'))} episodes, which last "
    f"{eplen('ll_lag_ms'):.0f} and {eplen('ll_lag_wt'):.0f} steps on average.\n")

# How the final Crafter policies play (scripts/crafter_episode_stats.py).
cst = json.loads((RT / "paper/data/crafter_episode_stats.json").read_text())
CA = cst["arms"]
assert cst["episodes_per_seed"] == ends["episodes_per_seed"] and cst["seeds"] == ends["seeds"]
assert all(a["died"] == n_ep for a in CA.values())


def cr_seed(arm, f):
    """Per-seed mean of f over the evaluation episodes of an arm."""
    return np.array([np.mean([f(e) for e in CA[arm]["episodes"] if e["seed"] == s])
                     for s in cst["seeds"]])


def cr_vs_ms(arm, f):
    d = cr_seed(arm, f) - cr_seed("cr_pen_ms", f)
    return d.mean(), stats.ttest_1samp(d, 0.0).pvalue


def n_ach(e):
    return len(e["achievements"])


ach = {a: np.mean([n_ach(e) for e in CA[a]["episodes"]]) for a in CA}
(d_ach, p_ach), (d_n1, p_n1) = cr_vs_ms("cr_pen_wt", n_ach), cr_vs_ms("cr_pen_n1", n_ach)
d_cow = cr_vs_ms("cr_pen_wt", lambda e: "eat_cow" in e["achievements"])[0]
d_pick = cr_vs_ms("cr_pen_wt", lambda e: "make_wood_pickaxe" in e["achievements"])[0]
health = {a: CA[a]["mean_return"] - ach[a] for a in CA}
assert all(abs(h + 0.9) < 0.05 for h in health.values()), health
assert p_ach < 0.05 and p_n1 > 0.05 and -d_cow < -d_pick < -d_ach / 2
unl = {a: CA[a]["unlocked"] for a in CA}
# Section 5 types the strike and eat_cow counts and attributes most of the
# lower return to achievements other than eating a cow.
assert (CA["cr_pen_wt"]["episodes_with_strike"], unl["cr_pen_wt"].get("eat_cow", 0)) == (3, 0)
assert (CA["cr_pen_ms"]["episodes_with_strike"], unl["cr_pen_ms"]["eat_cow"]) == (21, 7)
assert -d_cow < -d_ach / 2
_crtyped = ("strike a cow in three of 120 episodes and never eat one, whereas those of "
            "the \\texttt{matching\\_steps} arm strike a cow in 21 episodes and eat one in seven.")
assert _crtyped in MAIN, _crtyped
L.append(
    "In Crafter, every evaluation episode of the final policies ends with the "
    "death of the player. Each achievement earns a reward of 1 the first time "
    "in an episode. Since the health component of the reward sums to about "
    "$-0.9$ over an episode that ends in death, the return of an episode is "
    "its number of achievements minus about 0.9. With \\texttt{whole\\_trajectory}, the "
    f"policies unlock {ach['cr_pen_wt']:.1f} achievements per episode, against "
    f"{ach['cr_pen_ms']:.1f} with \\texttt{{matching\\_steps}} ($p={p_ach:.2f}$, "
    f"paired by seed). Eating a cow accounts for {-d_cow:.2f} of this "
    f"difference, and building a wood pickaxe for {-d_pick:.2f} (in "
    f"{unl['cr_pen_wt']['make_wood_pickaxe']} of {n_ep} episodes against "
    f"{unl['cr_pen_ms']['make_wood_pickaxe']}). With 1\\% flips, the policies "
    f"unlock {ach['cr_pen_n1']:.1f} achievements per episode ($p={p_n1:.2f}$ "
    f"against \\texttt{{matching\\_steps}}), and with 10\\% flips "
    f"{ach['cr_pen_n10']:.1f}.\n")

GEN = RT / "paper/generated"
GEN.mkdir(exist_ok=True)
(GEN / "appendix.tex").write_text("\n".join(L[:SPLIT]) + "\n")
(GEN / "appendix_rl.tex").write_text("\n".join(L[SPLIT:]) + "\n")
print(f"wrote appendix.tex and appendix_rl.tex ({len(L)} lines)")
