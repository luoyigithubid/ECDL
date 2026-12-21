"""Small plotting functions; all numeric results remain in CSV/NPZ."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_reconstruction(reference, reconstruction, path, vector=False):
    """Plot reference, reconstruction and residual; vectors include arrows."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), layout="constrained")
    values = [reference, reconstruction, reference - reconstruction]
    titles = ["Reference", "Reconstruction", "Residual"]
    common_magnitude = max(float(np.linalg.norm(v, axis=0).max()) for v in values[:2])
    common_min = min(float(v.min()) for v in values[:2])
    common_max = max(float(v.max()) for v in values[:2])
    for ax, value, title in zip(axes, values, titles):
        if vector:
            magnitude = np.linalg.norm(value, axis=0)
            limit = common_magnitude if title != "Residual" else float(magnitude.max())
            artist = ax.imshow(
                magnitude,
                cmap="magma",
                origin="upper",
                vmin=0.0,
                vmax=max(limit, 1e-12),
            )
            step = max(1, min(magnitude.shape) // 12)
            y, x = np.mgrid[: magnitude.shape[0] : step, : magnitude.shape[1] : step]
            # Public vector y points up, while imshow row indices point down.
            ax.quiver(
                x,
                y,
                value[0, ::step, ::step],
                -value[1, ::step, ::step],
                color="cyan",
                angles="xy",
                scale_units="xy",
                scale=max(common_magnitude, 1e-12) / (0.75 * step),
            )
        else:
            if len(value) != 1:
                value = np.linalg.norm(value, axis=0, keepdims=True)
            if title == "Residual":
                limit = max(float(np.abs(value).max()), 1e-12)
                artist = ax.imshow(value[0], cmap="coolwarm", vmin=-limit, vmax=limit)
            else:
                artist = ax.imshow(
                    value[0], cmap="gray", vmin=common_min, vmax=common_max
                )
        ax.set_title(title)
        ax.set_axis_off()
        fig.colorbar(artist, ax=ax, fraction=0.045)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_dictionary(model, path, maximum=32):
    """Show sampled scalar atoms, or magnitude and arrows for vector atoms."""
    config = model["info"]["config"]
    h, w, c = config["dictionary_size"]
    if model["info"]["method"] == "DL":
        atoms = model["D"].T.reshape(-1, c, h, w)
    else:
        atoms = model["D"].transpose(3, 2, 0, 1)
    atoms = atoms[:maximum]
    columns = min(8, len(atoms))
    fig, axes = plt.subplots(
        int(np.ceil(len(atoms) / columns)),
        columns,
        figsize=(1.5 * columns, 1.5 * int(np.ceil(len(atoms) / columns))),
        squeeze=False,
    )
    vector = config.get("preprocessing", {}).get("vector", False)
    for i, ax in enumerate(axes.ravel()):
        ax.set_axis_off()
        if i >= len(atoms):
            continue
        atom = atoms[i]
        ax.imshow(atom[0] if c == 1 else np.linalg.norm(atom, axis=0), cmap="gray")
        if vector:
            y, x = np.mgrid[:h, :w]
            ax.quiver(x, y, atom[0], -atom[1], color="tab:blue", angles="xy")
        ax.set_title(str(i), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_basis_counts(rows, group, signal, path):
    """Draw one publication-style basis-count chart as a vector PDF."""
    rows = [
        r
        for r in rows
        if r["group"] == group
        and r["signal"] == signal
        and r["status"] in ("ok", "empty sampled basis")
    ]
    if not rows:
        raise ValueError(f"No basis-count rows for group={group}, signal={signal}.")
    style = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "font.size": 13,
        "axes.labelsize": 13,
        "axes.titlesize": 15,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    with plt.rc_context(style):
        types = list(dict.fromkeys(r["code"] for r in rows))
        symbols = {
            r["code"]: r.get("code_symbol", r["code"])
            for r in rows
        }
        sizes = sorted(set(r["kernel_size"] for r in rows))

        # Keep narrow bars visually close by controlling position and width
        # independently. This is more legible after LaTeX scales the PDF.
        x_step, y_step = 0.80, 0.76
        dx, dy = 0.42, 0.42
        x_positions = {name: i * x_step for i, name in enumerate(types)}
        y_positions = {size: i * y_step for i, size in enumerate(sizes)}

        fig = plt.figure(figsize=(5.1, 3.75))
        ax = fig.add_subplot(111, projection="3d")
        for row in rows:
            x = x_positions[row["code"]]
            y = y_positions[row["kernel_size"]]
            color_index = types.index(row["code"])
            ax.bar3d(
                x,
                y,
                0,
                dx,
                dy,
                row["basis_count"],
                color=plt.cm.tab10(color_index % 9),
                alpha=0.7,
                edgecolor="0.25",
                linewidth=0.1,
                # shade=True,
            )

        ax.set_xticks(
            [x_positions[name] + dx / 2 for name in types],
            [symbols[name] for name in types],
            rotation=25,
            ha="right",
        )

        ax.set_yticks(
            [y_positions[size] + dy / 2 for size in sizes],
            [str(size) for size in sizes],
        )

        # Distances between tick labels and axes.
        ax.tick_params(axis="x", pad=-10)
        ax.tick_params(axis="y", pad=-5)
        ax.tick_params(axis="z", pad=-3)

        ax.set_xlabel("Group representation", labelpad=1)
        ax.set_ylabel("Kernel size", labelpad=-3)
        ax.set_zlabel("Basis dimension", labelpad=-7)

        ax.view_init(elev=24, azim=-53)
        ax.grid(True, linewidth=0.35, alpha=0.55)
        ax.set_box_aspect((1.65, 1.0, 1.15))

        Path(path).parent.mkdir(parents=True, exist_ok=True)

        fig.canvas.draw()

        fig.savefig(
            path,
            format="pdf",
            bbox_inches="tight",
            bbox_extra_artists=(
                ax.xaxis.label,
                ax.yaxis.label,
                ax.zaxis.label,
            ),
            pad_inches=0.02,
        )

        plt.close(fig)


def plot_summary(rows, metric, path):
    """Plot seed means with sample SD; never infer SD from image counts."""
    rows = [r for r in rows if metric + "_mean" in r]
    if not rows:
        raise ValueError(f"No {metric} results to plot.")
    labels = [
        " / ".join(
            str(x)
            for x in (
                r["label"] or r["method"],
                "Aug-" + r["augmentation"],
                r["group"],
                "lambda=" + str(r["evaluation_lambda"]),
            )
            if x
        )
        for r in rows
    ]
    means = [r[metric + "_mean"] for r in rows]
    std = [r.get(metric + "_std", 0) or 0 for r in rows]
    fig, ax = plt.subplots(figsize=(max(5, len(rows) * 1.1), 4), layout="constrained")
    ax.bar(np.arange(len(rows)), means, yerr=std, capsize=3)
    ax.set_xticks(np.arange(len(rows)), labels, rotation=25, ha="right")
    ax.set_ylabel(metric.upper())
    if metric in ("scee", "dee", "ree"):
        ax.set_yscale("symlog", linthresh=1e-10)
    fig.savefig(path, dpi=200)
    plt.close(fig)
