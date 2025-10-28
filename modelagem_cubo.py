import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D  # Mantém o backend 3D ativo
from pathlib import Path


# Pontos do cubo no mundo real (homogêneos para facilitar as matrizes)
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
    """Translada a cena para mover a câmera no mundo."""
    return np.array([
        [1, 0, 0, tx],
        [0, 1, 0, ty],
        [0, 0, 1, tz],
        [0, 0, 0, 1]
    ], dtype=float)


def rotate_x(theta: float) -> np.ndarray:
    """Rotação em torno do eixo X (radianos)."""
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    return np.array([
        [1, 0, 0, 0],
        [0, cos_t, -sin_t, 0],
        [0, sin_t, cos_t, 0],
        [0, 0, 0, 1]
    ], dtype=float)


def rotate_z(theta: float) -> np.ndarray:
    """Rotação em torno do eixo Z (radianos)."""
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    return np.array([
        [cos_t, -sin_t, 0, 0],
        [sin_t, cos_t, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], dtype=float)


def project_points(points_camera: np.ndarray, focal_length: float = 1.0) -> np.ndarray:
    """Aplica projeção perspectiva simples com distância focal f."""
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
    """Gira a câmera em torno de Z para notar a mudança na projeção."""
    t_b = translate(-0.5, -0.5, -2.0)
    r_x = rotate_x(np.radians(20))
    r_z = rotate_z(np.radians(angle_deg))
    return r_z @ r_x @ t_b


def main() -> None:
    fig = plt.figure(figsize=(10, 5))

    ax_world = fig.add_subplot(1, 2, 1, projection="3d")
    scatter_world = ax_world.scatter(P_WORLD[:, 0], P_WORLD[:, 1], P_WORLD[:, 2], c="royalblue")
    ax_world.set_title("Cubo no mundo real")
    ax_world.set_xlabel("X")
    ax_world.set_ylabel("Y")
    ax_world.set_zlabel("Z")
    ax_world.view_init(elev=30, azim=45)

    ax_image = fig.add_subplot(1, 2, 2)
    scatter_image = ax_image.scatter([], [], c="tomato")
    ax_image.set_xlim(-2, 2)
    ax_image.set_ylim(-2, 2)
    ax_image.set_xlabel("x (pixels arbitrários)")
    ax_image.set_ylabel("y (pixels arbitrários)")
    ax_image.grid(True, linestyle="--", linewidth=0.5)

    def update(angle: float):
        camera_matrix = make_camera_matrix(angle)
        points_camera = (camera_matrix @ P_WORLD.T).T
        projected = project_points(points_camera, focal_length=1.0)

        scatter_world._offsets3d = (P_WORLD[:, 0], P_WORLD[:, 1], P_WORLD[:, 2])
        scatter_image.set_offsets(np.c_[projected[:, 0], projected[:, 1]])
        ax_image.set_title(f"Projeção perspectiva (rotação Z {angle:.1f}°)")
        return scatter_world, scatter_image

    angles = np.linspace(0, 40, num=50)
    update(angles[0])
    anim = FuncAnimation(fig, update, frames=angles, interval=100, blit=False, repeat=True)

    gif_path = Path(__file__).with_name("modelagem_cubo.gif")
    anim.save(gif_path, writer=PillowWriter(fps=12))
    print(f"GIF salvo em {gif_path}")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
