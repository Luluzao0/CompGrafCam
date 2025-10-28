import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.cm as cm
from pathlib import Path


P_WORLD = np.array([
    [0, 0, 0, 1],
    [1, 0, 0, 1],
    [1, 1, 0, 1],
    [0, 1, 0, 1],
    [0, 0, 1, 1],
    [1, 0, 1, 1],
    [1, 1, 1, 1],
    [0, 1, 1, 1]
], dtype=float)


def translate(tx: float, ty: float, tz: float) -> np.ndarray:
    return np.array([
        [1, 0, 0, tx],
        [0, 1, 0, ty],
        [0, 0, 1, tz],
        [0, 0, 0, 1]
    ], dtype=float)


def rotate_x(theta: float) -> np.ndarray:
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    return np.array([
        [1, 0, 0, 0],
        [0, cos_t, -sin_t, 0],
        [0, sin_t, cos_t, 0],
        [0, 0, 0, 1]
    ], dtype=float)


def rotate_z(theta: float) -> np.ndarray:
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    return np.array([
        [cos_t, -sin_t, 0, 0],
        [sin_t, cos_t, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], dtype=float)


def project_points(points_camera: np.ndarray, focal_length: float = 1.0) -> np.ndarray:
    projection = np.array([
        [focal_length, 0, 0, 0],
        [0, focal_length, 0, 0],
        [0, 0, 1, 0]
    ], dtype=float)

    hom = (projection @ points_camera.T).T
    hom[:, 0] /= hom[:, 2]
    hom[:, 1] /= hom[:, 2]
    return hom


def build_camera(tx: float) -> np.ndarray:
    rot_x = rotate_x(np.radians(20))
    rot_z = rotate_z(np.radians(10))
    translation = translate(tx, -0.5, -2.0)
    return rot_z @ rot_x @ translation


def main() -> None:
    fig, (ax_proj, ax_depth) = plt.subplots(1, 2, figsize=(11, 5))

    scatter_left = ax_proj.scatter([], [], c="crimson", label="Câmera esquerda")
    scatter_right = ax_proj.scatter([], [], c="royalblue", label="Câmera direita")

    ax_proj.set_xlim(-2, 2)
    ax_proj.set_ylim(-2, 2)
    ax_proj.set_xlabel("x projetado")
    ax_proj.set_ylabel("y projetado")
    ax_proj.grid(True, linestyle="--", linewidth=0.5)
    ax_proj.legend(loc="upper right")

    point_ids = np.arange(P_WORLD.shape[0])
    initial_depth = np.ones_like(point_ids, dtype=float)
    depth_scatter = ax_depth.scatter(point_ids, initial_depth, c=initial_depth, cmap="viridis", vmin=0.5, vmax=4.0)
    ax_depth.set_xlim(-0.5, len(point_ids) - 0.5)
    ax_depth.set_ylim(0.0, 4.0)
    ax_depth.set_xlabel("Índice do ponto")
    ax_depth.set_ylabel("Profundidade estimada")
    ax_depth.grid(True, linestyle="--", linewidth=0.5)
    cbar = fig.colorbar(cm.ScalarMappable(norm=plt.Normalize(vmin=0.5, vmax=4.0), cmap="viridis"), ax=ax_depth)
    cbar.set_label("Profundidade aproximada")

    def update(tx: float):
        left_camera = (build_camera(-0.5) @ P_WORLD.T).T
        right_camera = (build_camera(tx) @ P_WORLD.T).T

        left_proj = project_points(left_camera)
        right_proj = project_points(right_camera)

        scatter_left.set_offsets(np.c_[left_proj[:, 0], left_proj[:, 1]])
        scatter_right.set_offsets(np.c_[right_proj[:, 0], right_proj[:, 1]])

        baseline = abs(tx - (-0.5))
        disparity = left_proj[:, 0] - right_proj[:, 0]
        eps = 1e-6
        approx_depth = np.clip(np.abs(1.0 * baseline / np.maximum(np.abs(disparity), eps)), 0.0, 4.0)
        true_depth = np.abs(left_camera[:, 2])
        error = np.nanmean(np.abs(approx_depth - true_depth))

        depth_scatter.set_offsets(np.c_[point_ids, approx_depth])
        depth_scatter.set_array(approx_depth)
        ax_proj.set_title(f"Visão estéreo (baseline {baseline:.2f} u)")
        ax_depth.set_title(f"Profundidade estimada (erro médio {error:.2f})")
        return scatter_left, scatter_right, depth_scatter

    baseline_values = np.linspace(-0.45, -0.25, num=40)
    update(baseline_values[0])
    anim = FuncAnimation(fig, update, frames=baseline_values, interval=120, blit=False, repeat=True)

    gif_path = Path(__file__).with_name("visao_estereo.gif")
    anim.save(gif_path, writer=PillowWriter(fps=10))
    print(f"GIF salvo em {gif_path}")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
