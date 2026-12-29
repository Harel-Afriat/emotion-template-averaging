"""Render the analysis as LaTeX without exposing tweet text or raw identifiers."""
from study import FOLDS, METHODS

NAMES = ("BERT-base", "DistilBERT", "CT-BERT v2")


def signed(x):
    return "$" + f"{x:+.2f}" + "$"


def group(name, n):
    return [r"\multicolumn{" + str(n) + r"}{@{}l}{\textbf{" + name + "}}"]


def report(s, spec):
    lines = []
    emit = lines.append

    def table(header, rows, cols, caption, key):
        emit(r"\begin{table}[ht]\centering\small")
        emit(r"\begin{tabular}{@{}" + cols + r"@{}}")
        emit(r"\hline")
        emit(" & ".join(header) + r" \\")
        emit(r"\hline")
        for row in rows:
            emit(" & ".join(row) + r" \\")
        emit(r"\hline\end{tabular}")
        emit(r"\caption{" + caption + r"}\label{tab:" + key + "}")
        emit(r"\end{table}")

    n = len(spec["labels"])
    counts = spec["cleaning"]
    emit(f"Of {counts['raw']:,} source tweets, {counts['eligible']:,} remained after cleaning. "
         f"The balanced sample contained {n:,} tweets ({n//4} per emotion). "
         r"Table~\ref{tab:performance} reports the five-fold results. CT-BERT v2 denotes COVID-Twitter-BERT v2.")
    rows = []
    for b, name in enumerate(NAMES):
        rows.append(group(name, 4))
        for j, method in enumerate(METHODS):
            cells = ["$" + f"{100*m:.2f}" + r"\,\pm\," + f"{100*d:.2f}$"
                     for m, d in zip(s["mean"][b][j], s["sample_sd"][b][j])]
            rows.append([method, *cells])
    table(["Rule", "Accuracy", "Macro-F1", "Wtd. F1"], rows, "lrrr",
          r"Tweet metrics in percent, mean $\pm$ sample standard deviation over five folds.", "performance")

    emit(r"\subsection{Gains over individual phrasings}")
    emit(r"Table~\ref{tab:tests} gives all nine paired comparisons. "
         r"Decisions use full precision. The displayed values are rounded.")
    rows = []
    for b, name in enumerate(NAMES):
        gs, lo = s["gains_pp"][b], s["adjusted_lower_pp"][b]
        for k in range(3):
            rows.append([name if k == 0 else "", f"Single-{k+1}", signed(gs[k]), signed(lo[k])])
    table(["Encoder", "Reference", "Gain", "Lower"], rows, "llrr",
          r"Mean-3 minus each single template in weighted F1 points. Lower denotes the one-sided paired bootstrap bound with adjustment for nine comparisons.", "tests")

    def which(key):
        found = [name for name, flag in zip(NAMES, s["decisions"][key]) if flag]
        return "all three encoders" if len(found) == 3 else (" and ".join(found) or "no encoder")

    emit(r"The observed gain over Single-1 reached one point for " + which("H1_observed") +
         r". The adjusted lower bound exceeded one point for " + which("H1_supported") +
         r". Mean-3 scored above the strongest individual template for " + which("H2_observed") +
         r". All three lower bounds exceeded zero for " + which("H2_supported") + ".")
    rows = []
    for b, name in enumerate(NAMES):
        rows.append(group(name, 6))
        for k in range(3):
            rows.append(["$D_" + str(k+1) + "$", *[signed(v[b][k]) for v in s["fold_gains_pp"]]])
    table(["Gain", *[str(f) for f in FOLDS]], rows, "lrrrrr",
          "Paired gains in weighted F1 points for each test fold. Columns 1 through 5 identify folds.", "folds")
    emit(r"Table~\ref{tab:folds} separates fold contributions to the means. "
         r"Table~\ref{tab:changes} counts changes on the same held-out tweets.")
    rows = [[name, *[str(v) for v in s["changes"][b]]] for b, name in enumerate(NAMES)]
    table(["Encoder", "Diff.", "Switch", "Fix", "Loss", "Other"], rows, "lrrrrr",
          "Diff. counts disagreements among individual templates. Switch counts changes from Single-1 to Mean-3, split into corrections, lost correct predictions and changes between two wrong labels.", "changes")
    emit(r"\subsection{Measured computational cost}")
    emit(r"Table~\ref{tab:cost} reports independent timing passes. "
         r"All four pair rules share the same training runs.")
    rows = []
    for b, name in enumerate(NAMES):
        rec = s["resources"][b]
        rows.append(group(name, 4))
        for j, (method, (ms, peak)) in enumerate(zip(METHODS, rec["latency_ms_and_peak_mib"])):
            training = f"{rec['training_seconds'][j]/60:.1f}" if j < 2 else "shared"
            rows.append([method, f"{ms:.3f}", "--" if peak is None else f"{peak:.0f}", training])
    table(["Rule", "ms/tweet", "MiB", "Train (min)"], rows, "lrrr",
          "Median latency across folds, peak allocated GPU memory at inference and total training time per objective. A dash indicates CPU execution.", "cost")
    return "\n".join(lines) + "\n"
