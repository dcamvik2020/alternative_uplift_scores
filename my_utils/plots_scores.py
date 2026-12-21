"""Publication figures. All numeric limits and transformations affect graphics only."""
import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import SymLogNorm
from matplotlib.text import Text
from matplotlib.ticker import FixedFormatter, FixedLocator, MaxNLocator

from .evaluation import rank_order, segment_size
from .score_functions import PAPER_SCORES, PAPER_LABELS, PAPER_EPSILON

STYLE = {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
         "axes.titlesize": 10, "savefig.bbox": "tight"}
LABELS = {
    **PAPER_LABELS,
    "absolute": "Absolute", "relative": "Relative", "log_odds_ratio": "Log odds ratio",
    "normalized_gain": "Normalized gain", "cohens_h": "Cohen’s h",
}

METRIC_LABELS = {
    "uplift": "Absolute uplift", "relative_uplift": "Relative uplift",
    "control_rate": "Control conversion", "treatment_rate": "Treatment conversion",
}


FIGURE_LABELS = {
    "Absolute": "\u0410\u0431\u0441\u043e\u043b\u044e\u0442\u043d\u044b\u0439 \u044d\u0444\u0444\u0435\u043a\u0442",
    "Relative": "\u041e\u0442\u043d\u043e\u0441\u0438\u0442\u0435\u043b\u044c\u043d\u044b\u0439 \u044d\u0444\u0444\u0435\u043a\u0442",
    "Log odds ratio": "\u041b\u043e\u0433\u0430\u0440\u0438\u0444\u043c \u043e\u0442\u043d\u043e\u0448\u0435\u043d\u0438\u044f \u0448\u0430\u043d\u0441\u043e\u0432",
    "Normalized gain": "\u041d\u043e\u0440\u043c\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439 \u043f\u0440\u0438\u0440\u043e\u0441\u0442",
    "Cohen’s h": "h \u041a\u043e\u044d\u043d\u0430",
    "Score": "\u041e\u0446\u0435\u043d\u043a\u0430 \u044d\u0444\u0444\u0435\u043a\u0442\u0430",
    "Local weight": "\u041b\u043e\u043a\u0430\u043b\u044c\u043d\u044b\u0439 \u0432\u0435\u0441",
    "Derivative (log scale)": "\u041f\u0440\u043e\u0438\u0437\u0432\u043e\u0434\u043d\u0430\u044f (\u043b\u043e\u0433. \u0448\u043a\u0430\u043b\u0430)",
    "Qini gain": "\u041f\u0440\u0438\u0440\u043e\u0441\u0442 \u043f\u043e \u043a\u0440\u0438\u0432\u043e\u0439 \u041a\u0438\u043d\u0438",
    "Absolute uplift": "\u0410\u0431\u0441\u043e\u043b\u044e\u0442\u043d\u044b\u0439 \u044d\u0444\u0444\u0435\u043a\u0442",
    "Relative uplift": "\u041e\u0442\u043d\u043e\u0441\u0438\u0442\u0435\u043b\u044c\u043d\u044b\u0439 \u044d\u0444\u0444\u0435\u043a\u0442",
    "Targeted fraction": "\u0414\u043e\u043b\u044f \u0432\u044b\u0431\u0440\u0430\u043d\u043d\u044b\u0445 \u043e\u0431\u044a\u0435\u043a\u0442\u043e\u0432",
    "Spearman correlation": "\u041a\u043e\u0440\u0440\u0435\u043b\u044f\u0446\u0438\u044f \u0421\u043f\u0438\u0440\u043c\u0435\u043d\u0430",
    "Kendall correlation": "\u041a\u043e\u0440\u0440\u0435\u043b\u044f\u0446\u0438\u044f \u041a\u0435\u043d\u0434\u0430\u043b\u043b\u0430",
    "Score–probability correlations": "\u041a\u043e\u0440\u0440\u0435\u043b\u044f\u0446\u0438\u0438 \u043e\u0446\u0435\u043d\u043e\u043a \u0441 \u0432\u0435\u0440\u043e\u044f\u0442\u043d\u043e\u0441\u0442\u044f\u043c\u0438",
    "Correlation": "\u041a\u043e\u0440\u0440\u0435\u043b\u044f\u0446\u0438\u044f",
    "Overlap fraction": "\u0414\u043e\u043b\u044f \u043e\u0431\u0449\u0438\u0445 \u043e\u0431\u044a\u0435\u043a\u0442\u043e\u0432",
    "Top": "\u0412\u0435\u0440\u0445\u043d\u0438\u0439 \u0441\u0435\u0433\u043c\u0435\u043d\u0442",
    "Bottom": "\u041d\u0438\u0436\u043d\u0438\u0439 \u0441\u0435\u0433\u043c\u0435\u043d\u0442",
    "Top {k}": "\u0412\u0435\u0440\u0445\u043d\u0438\u0435 {k}",
    "Bottom {k}": "\u041d\u0438\u0436\u043d\u0438\u0435 {k}",
    "Top {k} shared membership": "\u041f\u0435\u0440\u0435\u0441\u0435\u0447\u0435\u043d\u0438\u0435 \u0432\u0435\u0440\u0445\u043d\u0438\u0445 {k}",
    "Bottom {k} shared membership": "\u041f\u0435\u0440\u0435\u0441\u0435\u0447\u0435\u043d\u0438\u0435 \u043d\u0438\u0436\u043d\u0438\u0445 {k}",
    "Segment fraction": "\u0414\u043e\u043b\u044f \u043e\u0431\u044a\u0435\u043a\u0442\u043e\u0432 \u0432 \u0441\u0435\u0433\u043c\u0435\u043d\u0442\u0435",
    "Overlap with Absolute": "\u041f\u0435\u0440\u0435\u0441\u0435\u0447\u0435\u043d\u0438\u0435 \u0441 \u043e\u0442\u0431\u043e\u0440\u043e\u043c \u043f\u043e \u0430\u0431\u0441\u043e\u043b\u044e\u0442\u043d\u043e\u043c\u0443 \u044d\u0444\u0444\u0435\u043a\u0442\u0443",
    "Observed conversion": "\u041d\u0430\u0431\u043b\u044e\u0434\u0430\u0435\u043c\u0430\u044f \u043a\u043e\u043d\u0432\u0435\u0440\u0441\u0438\u044f",
    "Treatment conversion": "\u041a\u043e\u043d\u0432\u0435\u0440\u0441\u0438\u044f \u043f\u0440\u0438 \u0432\u043e\u0437\u0434\u0435\u0439\u0441\u0442\u0432\u0438\u0438",
    "Control conversion": "\u041a\u043e\u043d\u0432\u0435\u0440\u0441\u0438\u044f \u0432 \u043a\u043e\u043d\u0442\u0440\u043e\u043b\u0435",
    "Decile (1 = highest score)": "\u0414\u0435\u0446\u0438\u043b\u044c (1 — \u043d\u0430\u0438\u0432\u044b\u0441\u0448\u0438\u0435 \u043e\u0446\u0435\u043d\u043a\u0438)",
    "Score percentile": "\u041f\u0440\u043e\u0446\u0435\u043d\u0442\u0438\u043b\u044c \u043e\u0446\u0435\u043d\u043a\u0438",
    "Density": "\u041f\u043b\u043e\u0442\u043d\u043e\u0441\u0442\u044c",
    "treatment\nresponse rate": "\u041a\u043e\u043d\u0432\u0435\u0440\u0441\u0438\u044f \u043f\u0440\u0438\n\u0432\u043e\u0437\u0434\u0435\u0439\u0441\u0442\u0432\u0438\u0438",
    "control\nresponse rate": "\u041a\u043e\u043d\u0432\u0435\u0440\u0441\u0438\u044f \u0432\n\u043a\u043e\u043d\u0442\u0440\u043e\u043b\u0435",
}


def _use_russian_labels(fig):
    def translate(label):
        if label in FIGURE_LABELS:
            return FIGURE_LABELS[label]
        segment = re.fullmatch(r"(Top|Bottom) ([0-9.]+%)( shared membership)?", label)
        if segment:
            side, fraction, suffix = segment.groups()
            return FIGURE_LABELS[side + " {k}" + (suffix or "")].format(k=fraction)
        return label  # Numbers, model symbols and mathematical notation.

    # Matplotlib regenerates tick text on each draw; localize the formatter too.
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_locator(), FixedLocator):
                original = [tick.get_text() for tick in axis.get_majorticklabels()]
                translated = [translate(label) for label in original]
                if translated != original:
                    axis.set_major_formatter(FixedFormatter(translated))
    for artist in fig.findobj(match=Text):
        original = artist.get_text()
        translated = translate(original)
        if translated != original:
            artist.set_text(translated)


def save_figure(fig, directory, name, dpi=300, preview=False, split=None):
    """Write one file per figure and language, grouping splits in the artifact folder."""
    if dpi < 300:
        raise ValueError("PNG figures require at least 300 dpi")
    folder = Path(directory) / name
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for language in ("en", "ru"):
            if language == "ru":
                _use_russian_labels(fig)
            stem = f"{split}_{language}" if split else name + ("_ru" if language == "ru" else "")
            fig.savefig(folder / f"{stem}.png", dpi=dpi)
            if preview and language == "en":
                from IPython.display import display
                display(fig)
    finally:
        plt.close(fig)


def property_grid():
    p = np.linspace(.001,.999,101)
    p0,p1 = np.meshgrid(p,p)
    rows = []
    for name, func in PAPER_SCORES.items():
        z = func(p1,p0)
        rows.append(dict(score=name, diagonal_error=np.abs(z.diagonal()).max(),
                         sign_preserved=np.all(np.sign(z) == np.sign(p1-p0)),
                         antisymmetry_error=np.abs(z+z.T).max(),
                         complement_error=np.abs(z + func(1-p1, 1-p0)).max(),
                         increasing_p1=np.all(np.diff(z,axis=0)>=-1e-14),
                         decreasing_p0=np.all(np.diff(z,axis=1)<=1e-14),
                         grid_min=z.min(), grid_max=z.max(),
                         zero_to_one=float(func(1-PAPER_EPSILON, PAPER_EPSILON)),
                         one_to_zero=float(func(PAPER_EPSILON, 1-PAPER_EPSILON))))
    return pd.DataFrame(rows)


def theory_maps(contours=False, return_data=False):
    p = np.linspace(.005,.995,151)
    p0,p1 = np.meshgrid(p,p)
    grid = {"p0": p0.ravel(), "p1": p1.ravel()}
    paths = []
    fig, axes = plt.subplots(2,4,figsize=(13,5.7),layout="constrained")
    axes.flat[-1].remove()
    for ax,(name,func) in zip(axes.flat,PAPER_SCORES.items()):
        z = func(p1,p0)
        if contours:
            levels = np.unique(np.quantile(z,[.04,.15,.32,.5,.68,.85,.96]))
            lines = ax.contour(p0,p1,z,levels=levels,colors="0.22",linewidths=.8)
            if return_data:
                # Read paths before inline labels split the lines into smaller pieces.
                for level, segments in zip(lines.levels, lines.allsegs):
                    for segment, vertices in enumerate(segments):
                        paths.extend((PAPER_LABELS[name], level, segment, i, x, y)
                                     for i, (x, y) in enumerate(vertices))
            ax.clabel(lines,fmt="%.2g",fontsize=7)
        else:
            grid[PAPER_LABELS[name]] = z.ravel()
            lim = np.abs(z).max()
            norm = SymLogNorm(linthresh=lim/100, vmin=-lim, vmax=lim)
            im = ax.pcolormesh(p0,p1,z,cmap="RdBu_r",norm=norm,rasterized=True)
            fig.colorbar(im,ax=ax,shrink=.76,label="Score")
        ax.plot(p,p,color=".45",ls=":",lw=.8)
        ax.set(title=LABELS[name],xlabel="$p_0$",ylabel="$p_1$",aspect="equal")
    if return_data:
        columns = ["score", "level", "segment", "point", "p0", "p1"]
        data = pd.DataFrame(paths, columns=columns) if contours else pd.DataFrame(grid)
        return fig, data
    return fig


def theory_slices(fixed_effect, return_data=False):
    fig, axes = plt.subplots(2,4,figsize=(13,6),layout="constrained")
    axes.flat[-1].remove()
    levels = [-.10,-.02,.02,.10] if fixed_effect else [.05,.25,.5,.8]
    slices = []
    for value,style in zip(levels,["-","--","-.",":"]):
        if fixed_effect:
            p0 = np.linspace(max(.005,-value+.005), min(.995,1-value-.005),201)
            rd = np.full_like(p0, value)
        else:
            rd = np.linspace(-value+.005,1-value-.005,201)
            p0 = np.full_like(rd, value)
        p1 = p0 + rd
        data = {"p0": p0, "p1": p1, "p1_minus_p0": rd}
        for ax,(name,func) in zip(axes.flat,PAPER_SCORES.items()):
            y = func(p1, p0)
            data[PAPER_LABELS[name]] = y
            ax.plot(p0 if fixed_effect else rd, y, ls=style, label=f"{value:g}")
        if return_data:
            slices.append(pd.DataFrame(data))
    for ax, name in zip(axes.flat, PAPER_SCORES):
        ax.axhline(0,color=".6",lw=.6)
        ax.set(title=LABELS[name],xlabel="$p_0$" if fixed_effect else "$p_1-p_0$",ylabel="Score")
    axes.flat[0].legend(title="$p_1-p_0$" if fixed_effect else "$p_0$",fontsize=8)
    if return_data:
        return fig, pd.concat(slices, ignore_index=True)
    return fig


def theory_weights(return_data=False):
    p = np.linspace(.005,.995,301)
    fig,axes = plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    weights = {"absolute": np.ones_like(p), "relative": 1/p, "log_odds_ratio": 1/(p*(1-p)),
               "normalized_gain": 1/(1-p), "cohens_h": 1/np.sqrt(p*(1-p)),
               "BWU (+)": 1-p, "BWU (-)": p,
               "GMU (+)": 1/np.sqrt(p), "GMU (-)": 1/np.sqrt(1-p)}
    panels = [("absolute", "log_odds_ratio", "cohens_h", "relative", "normalized_gain"),
              ("absolute", "BWU (+)", "BWU (-)", "GMU (+)", "GMU (-)")]
    for ax, names in zip(axes, panels):
        for i, name in enumerate(names):
            ax.plot(p,weights[name],label=LABELS.get(name, name),ls=["-","--","-.",":","-"][i],
                    marker="x" if i == 4 else None,markevery=48)
        ax.set(title="Local weight",xlabel="$p_0$",ylabel="Derivative (log scale)",yscale="log")
        ax.legend(fontsize=8)
    if return_data:
        return fig, pd.DataFrame({"p0": p, **weights}).rename(columns=PAPER_LABELS)
    return fig


def matrix_plot(matrix, title, limits=(0,1)):
    fig,ax = plt.subplots(figsize=(7,5.8),layout="constrained")
    im = ax.imshow(matrix,vmin=limits[0],vmax=limits[1],cmap="cividis",aspect="auto")
    ax.set_xticks(range(len(matrix.columns)),[LABELS.get(n,n) for n in matrix.columns],rotation=55,ha="right")
    ax.set_yticks(range(len(matrix.index)),[LABELS.get(n,n) for n in matrix.index])
    ax.set_title(title)
    fig.colorbar(im,ax=ax,label="Overlap fraction" if limits==(0,1) else "Correlation")
    return fig


def _lines(ax, x, y, i, name):
    styles = ["-","--","-.",":"]
    markers = ["o","s","^","D","x","+","v","<",">","*"]
    ax.plot(x,y,ls=styles[i%4],marker=markers[i%10],markevery=max(1,len(x)//6),
            ms=3,lw=1.2,label=LABELS.get(name,name))


def empirical_figures(frame, scores, tables, directory, split, dpi, seed):
    from sklift.metrics import qini_curve

    def save(fig, name):
        preview = split == "test" and name in {
            "qini_curve", "conversion_top_bottom", "segment_effects"
        }
        save_figure(fig, directory, name, dpi=dpi, preview=preview, split=split)

    seg, dec = tables["segments"], tables["deciles"]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for i, (name, score) in enumerate(scores.items()):
        x, q = qini_curve(frame.target, score, frame.treatment)
        # Thin only rendered vertices; areas use all distinct thresholds.
        keep = np.unique(np.linspace(0, len(x)-1, min(len(x), 800), dtype=int))
        _lines(ax, x[keep]/len(frame), q[keep], i, name)
    ax.plot([0, 1], [0, q[-1]], ls=":", color=".45", lw=.9)
    ax.set(xlabel="Targeted fraction", ylabel="Qini gain")
    ax.legend(fontsize=7, bbox_to_anchor=(1, 1))
    save(fig, "qini_curve")

    top = seg[seg.side == "top"]
    for metric in ("uplift", "relative_uplift"):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for i, name in enumerate(scores):
            group = top[top.score == name]
            _lines(ax, group.k, group[metric], i, name)
        ax.set(xlabel="Targeted fraction", ylabel=METRIC_LABELS[metric])
        ax.legend(fontsize=7, bbox_to_anchor=(1, 1))
        save(fig, f"{metric}_curve")
    for key,title in [("spearman","Spearman correlation"), ("kendall","Kendall correlation"),
                      ("probability_correlations","Score–probability correlations")]:
        if key in tables:
            save(matrix_plot(tables[key].set_index("score"),title,(-1,1)),key)
    overlap = tables["overlaps"]
    for k in sorted(set(tables["gaps"].k)):
        for side in ["top","bottom"]:
            m = overlap[(overlap.k == k) & (overlap.side == side)]
            save(matrix_plot(m.pivot(index="score",columns="other",values="overlap"),
                             f"{side.capitalize()} {k:.0%} shared membership"),f"overlap_{side}_{k:.0%}")
    fig,axes = plt.subplots(1,2,figsize=(10,3.8),layout="constrained",sharey=True)
    for ax,side in zip(axes,["top","bottom"]):
        sub = overlap[(overlap.side == side) & (overlap.other == "absolute")]
        for i,(name,g) in enumerate(sub.groupby("score")):
            _lines(ax,g.k,g.overlap,i,name)
        ax.set(xlabel="Segment fraction",ylabel="Overlap with Absolute",title=side.capitalize(),ylim=(-.02,1.02))
    axes[-1].legend(bbox_to_anchor=(1,1),fontsize=7)
    save(fig,"overlap_curves")
    corr = tables["spearman"].set_index("score")
    pairs = [(a,b) for i,a in enumerate(scores) for b in list(scores)[i+1:]]
    pairs.sort(key=lambda pair: corr.loc[pair[0],pair[1]])
    fig,axes = plt.subplots(1,2,figsize=(8,3.7),layout="constrained",squeeze=False)
    sample = scores.sample(n=min(2500,len(scores)),random_state=seed)
    for ax,(a,b) in zip(axes.flat,pairs[:2]):
        ax.scatter(sample[a],sample[b],s=4,alpha=.3,rasterized=True)
        ax.set(xlabel=LABELS[a],ylabel=LABELS[b])
    save(fig,"scatter")
    topbottom_figures(frame,scores,seg,dec,save)


def topbottom_figures(frame,scores,segments,deciles,save):
    # Shared 10% segment, even when a learner has large tied-score blocks.
    fig,axes = plt.subplots(1,2,figsize=(11,4),sharey=True,layout="constrained")
    for ax,side in zip(axes,["top","bottom"]):
        g = segments[(segments.side == side) & (segments.k == .1)].set_index("score").loc[list(scores)]
        x = np.arange(len(g))
        for shift,metric,color in [(-.19,"control_rate",".70"),(.19,"treatment_rate",".25")]:
            ax.bar(x+shift,g[metric],width=.37,color=color,label=METRIC_LABELS[metric])
        ax.set_xticks(x,[LABELS[n] for n in g.index],rotation=65,ha="right",fontsize=8)
        ax.set(title=f"{side.capitalize()} 10%",ylabel="Observed conversion")
    axes[0].legend()
    save(fig,"conversion_top_bottom")
    for metric in ("uplift", "relative_uplift", "control_rate", "treatment_rate"):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for i,(name,g) in enumerate(deciles.groupby("score")):
            _lines(ax,g.decile,g[metric],i,name)
        ax.set(xlabel="Decile (1 = highest score)",ylabel=METRIC_LABELS[metric])
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(bbox_to_anchor=(1, 1), fontsize=7)
        save(fig, f"decile_{metric}")
    if len(frame)>10 and len(frame) % 10 == 0:
        # The original plotting module sets the global style on import.
        with plt.rc_context():
            from .plots_sklift import plot_uplift_by_percentile
        fig,axes = plt.subplots(1,2,figsize=(10,3.8),layout="constrained",sharey=True)
        for ax,name in zip(axes,("absolute","relative")):
            order = rank_order(scores[name],frame.sample_id)
            # Supply a unique order key so the legacy plot uses the article-two deciles.
            order_key = np.empty(len(order),dtype=int)
            order_key[order] = np.arange(len(order),0,-1)
            plot_uplift_by_percentile(frame.target,order_key,frame.treatment,kind="bar",
                                      bins=10,draw_bars="rates",axes=ax)
            ax.set(title=LABELS[name],ylabel="Observed conversion",xlabel="Score percentile")
        save(fig,"baseline_decile_rates")
    n_scores = scores.shape[1]
    cols = (n_scores + 1) // 2
    fig,axes = plt.subplots(2,cols,figsize=(13,5.4),layout="constrained",sharex=True)
    if n_scores % 2:
        axes.flat[-1].remove()
    size = segment_size(len(frame),.1)
    for ax,(name,values) in zip(axes.flat,scores.items()):
        order = rank_order(values,frame.sample_id)
        for side,idx,style in [("Top",order[:size],"-"),("Bottom",order[-size:],"--")]:
            ax.hist(frame.p0.iloc[idx],bins=np.linspace(0,1,31),density=True,histtype="step",
                    ls=style,label=side)
        ax.set(title=LABELS[name],xlabel="$p_0$",ylabel="Density")
    axes.flat[0].legend()
    save(fig,"baseline_distributions")
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,metric in zip(axes,["uplift","relative_uplift"]):
        for side,marker in [("top","o"),("bottom","x")]:
            g = segments[(segments.side == side) & (segments.k == .1)].set_index("score").loc[list(scores)]
            x = np.arange(len(g))
            ax.scatter(x,g[metric],marker=marker,label=side.capitalize())
        ax.set_xticks(x,[LABELS[n] for n in g.index],rotation=60,ha="right",fontsize=8)
        ax.set_ylabel(METRIC_LABELS[metric])
    axes[0].legend()
    save(fig,"segment_effects")
