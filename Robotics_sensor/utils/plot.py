import numpy as np
import matplotlib.pyplot as plt


def plot_covariance_ellipse(
    x,
    y,
    cov,
    n_sigma=3.0,
    edgecolor="r",
    linestyle="--",
    linewidth=1.0,
    alpha=0.5,
):
    cov = np.asarray(cov)
    if cov.shape[0] > 2 or cov.shape[1] > 2:
        cov = cov[:2, :2]

    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 0.0)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]

    angle = np.arctan2(vecs[1, 0], vecs[0, 0])
    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)
    rot = np.array([[cos_angle, -sin_angle], [sin_angle, cos_angle]])

    axes = n_sigma * np.sqrt(vals)
    theta = np.linspace(0.0, 2.0 * np.pi, 60)
    circle = np.vstack((np.cos(theta), np.sin(theta)))
    ellipse = rot @ (axes[:, None] * circle)
    ellipse[0, :] += x
    ellipse[1, :] += y

    plt.plot(
        ellipse[0, :],
        ellipse[1, :],
        color=edgecolor,
        linestyle=linestyle,
        linewidth=linewidth,
        alpha=alpha,
    )
