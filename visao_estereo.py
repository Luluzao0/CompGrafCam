import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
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
    fig, ax = plt.subplots(figsize=(6, 6))
    scatter_left = ax.scatter([], [], c="crimson", label="Câmera esquerda")
    scatter_right = ax.scatter([], [], c="royalblue", label="Câmera direita")

    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_xlabel("x projetado")
    ax.set_ylabel("y projetado")
    ax.grid(True, linestyle="--", linewidth=0.5)
    ax.legend(loc="upper right")

    def update(tx: float):
        left_proj = project_points((build_camera(-0.5) @ P_WORLD.T).T)
        right_proj = project_points((build_camera(tx) @ P_WORLD.T).T)

        scatter_left.set_offsets(np.c_[left_proj[:, 0], left_proj[:, 1]])
        scatter_right.set_offsets(np.c_[right_proj[:, 0], right_proj[:, 1]])
        disparity = abs(tx - (-0.5))
        ax.set_title(f"Visão estéreo (baseline {disparity:.2f} u)")
        return scatter_left, scatter_right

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
