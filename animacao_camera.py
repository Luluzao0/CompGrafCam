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


def rotate_y(theta: float) -> np.ndarray:
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    return np.array([
        [cos_t, 0, sin_t, 0],
        [0, 1, 0, 0],
        [-sin_t, 0, cos_t, 0],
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


def make_camera_matrix(angle_deg: float) -> np.ndarray:
    base_translation = translate(-0.5, -0.5, -2.0)
    rot_x = rotate_x(np.radians(20))
    rot_y = rotate_y(np.radians(angle_deg))
    return rot_y @ rot_x @ base_translation


def main() -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_xlabel("x projetado")
    ax.set_ylabel("y projetado")
    ax.set_title("Câmera girando ao redor do eixo Y")
    ax.grid(True, linestyle="--", linewidth=0.5)

    scatter = ax.scatter([], [], c="mediumseagreen")

    def update(frame: float):
        camera_matrix = make_camera_matrix(frame)
        points_camera = (camera_matrix @ P_WORLD.T).T
        projected = project_points(points_camera)
        scatter.set_offsets(np.c_[projected[:, 0], projected[:, 1]])
        ax.set_title(f"Câmera girando ao redor do eixo Y: {frame:.1f}°")
        return scatter,

    angles = np.linspace(-30, 30, num=60)
    # Guardamos a referência para evitar que o GC cancele a animação.
    anim = FuncAnimation(fig, update, frames=angles, interval=100, blit=True, repeat=True)

    gif_path = Path(__file__).with_name("animacao_camera.gif")
    anim.save(gif_path, writer=PillowWriter(fps=12))
    print(f"GIF salvo em {gif_path}")

    plt.show()

    return anim


if __name__ == "__main__":
    main()
