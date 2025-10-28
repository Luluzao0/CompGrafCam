import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D  # Mantém o backend 3D ativo
from pathlib import Path


CUBE = np.array([
    [0.0, 0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0, 1.0],
    [1.0, 1.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 1.0],
    [1.0, 0.0, 1.0, 1.0],
    [1.0, 1.0, 1.0, 1.0],
    [0.0, 1.0, 1.0, 1.0],
], dtype=float)

TARGET = np.array([0.5, 0.5, 0.5], dtype=float)


def make_homogeneous(points: np.ndarray) -> np.ndarray:
    return np.column_stack((points, np.ones(points.shape[0], dtype=float)))


def rotate_y(theta: float) -> np.ndarray:
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    return np.array([
        [cos_t, 0.0, sin_t, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-sin_t, 0.0, cos_t, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)


def rotate_z(theta: float) -> np.ndarray:
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    return np.array([
        [cos_t, -sin_t, 0.0, 0.0],
        [sin_t, cos_t, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)


def look_at(camera_pos: np.ndarray, target: np.ndarray, up: np.ndarray | None = None) -> np.ndarray:
    camera_pos = np.asarray(camera_pos, dtype=float)
    target = np.asarray(target, dtype=float)
    up_vec = np.array(up if up is not None else (0.0, 1.0, 0.0), dtype=float)

    forward = target - camera_pos
    forward_norm = np.linalg.norm(forward)
    if forward_norm < 1e-8:
        raise ValueError("camera_pos e target não podem coincidir.")
    forward /= forward_norm

    right = np.cross(up_vec, forward)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-8:
        up_vec = np.array((0.0, 0.0, 1.0), dtype=float)
        right = np.cross(up_vec, forward)
        right /= np.linalg.norm(right)
    else:
        right /= right_norm

    true_up = np.cross(forward, right)

    view = np.eye(4, dtype=float)
    view[0, :3] = right
    view[1, :3] = true_up
    view[2, :3] = -forward
    view[:3, 3] = -view[:3, :3] @ camera_pos
    return view


def project_points(points_camera: np.ndarray, focal_length: float = 1.2) -> np.ndarray:
    projection = np.array([
        [focal_length, 0.0, 0.0, 0.0],
        [0.0, focal_length, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=float)

    hom = (projection @ points_camera.T).T
    z = hom[:, 2]
    safe = np.abs(z) > 1e-6
    hom[~safe, :2] = np.nan
    hom[safe, 0] /= z[safe]
    hom[safe, 1] /= z[safe]
    return hom


def build_pyramid() -> np.ndarray:
    base = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=float)
    apex = np.array([[0.5, 0.5, 1.2]], dtype=float)
    points = np.vstack((base, apex))
    points[:, 2] *= 0.8
    return make_homogeneous(points)


def build_sphere(samples_lat: int = 8, samples_lon: int = 14) -> np.ndarray:
    lats = np.linspace(1e-3, np.pi - 1e-3, samples_lat)
    lons = np.linspace(0.0, 2.0 * np.pi, samples_lon, endpoint=False)
    radius = 0.45
    coords = []
    for theta in lats:
        for phi in lons:
            x = radius * np.sin(theta) * np.cos(phi)
            y = radius * np.sin(theta) * np.sin(phi)
            z = radius * np.cos(theta)
            coords.append((0.5 + x, 0.5 + y, 0.5 + z))
    return make_homogeneous(np.array(coords, dtype=float))


def build_random_cloud(num_points: int = 80, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    points = rng.uniform(0.0, 1.0, size=(num_points, 3))
    return make_homogeneous(points)


def camera_orbit(angle: float, radius: float = 2.3) -> np.ndarray:
    height = 0.5 + 0.4 * np.sin(angle * 0.7)
    x = TARGET[0] + radius * np.cos(angle)
    y = TARGET[1] + height
    z = TARGET[2] + radius * np.sin(angle)
    return np.array([x, y, z], dtype=float)


def generate_camera_variations_gif(frames: int = 80) -> None:
    angles = np.linspace(0.0, 2.0 * np.pi, frames, endpoint=False)
    orbit_positions = np.array([camera_orbit(a) for a in angles])
    baseline_view = look_at(np.array([0.5, 0.5, 2.0], dtype=float), TARGET)

    fig = plt.figure(figsize=(12, 4.5))
    ax_world = fig.add_subplot(1, 3, 1, projection="3d")
    ax_world.scatter(CUBE[:, 0], CUBE[:, 1], CUBE[:, 2], c="royalblue")
    ax_world.plot(orbit_positions[:, 0], orbit_positions[:, 1], orbit_positions[:, 2], "--", color="gray")
    camera_marker = ax_world.scatter([], [], [], c="tomato", s=60)
    ax_world.set_xlim(0.0, 1.6)
    ax_world.set_ylim(-0.2, 2.0)
    ax_world.set_zlim(-0.2, 2.0)
    ax_world.set_xlabel("X")
    ax_world.set_ylabel("Y")
    ax_world.set_zlabel("Z")
    ax_world.view_init(elev=28, azim=40)

    ax_proj_z = fig.add_subplot(1, 3, 2)
    scatter_z = ax_proj_z.scatter([], [], c="mediumseagreen")
    ax_proj_z.set_xlim(-2.0, 2.0)
    ax_proj_z.set_ylim(-2.0, 2.0)
    ax_proj_z.grid(True, linestyle="--", linewidth=0.5)
    ax_proj_z.set_xlabel("x projetado")
    ax_proj_z.set_ylabel("y projetado")

    ax_proj_combo = fig.add_subplot(1, 3, 3)
    scatter_combo = ax_proj_combo.scatter([], [], c="indianred")
    ax_proj_combo.set_xlim(-2.0, 2.0)
    ax_proj_combo.set_ylim(-2.0, 2.0)
    ax_proj_combo.grid(True, linestyle="--", linewidth=0.5)
    ax_proj_combo.set_xlabel("x projetado")
    ax_proj_combo.set_ylabel("y projetado")

    def update(idx: int):
        angle = angles[idx]
        angle_deg = np.degrees(angle)
        camera_pos = orbit_positions[idx]

        orbit_view = look_at(camera_pos, TARGET)
        baseline_rot = rotate_z(np.radians(0.6 * angle_deg)) @ baseline_view
        orbit_combined = rotate_y(np.radians(15.0 * np.sin(angle))) @ rotate_z(np.radians(0.9 * angle_deg)) @ orbit_view

        baseline_proj = project_points((baseline_rot @ CUBE.T).T)
        orbit_proj = project_points((orbit_combined @ CUBE.T).T)

        scatter_z.set_offsets(np.c_[baseline_proj[:, 0], baseline_proj[:, 1]])
        scatter_combo.set_offsets(np.c_[orbit_proj[:, 0], orbit_proj[:, 1]])

        camera_marker._offsets3d = ([camera_pos[0]], [camera_pos[1]], [camera_pos[2]])
        ax_world.set_title(f"Órbita da câmera — frame {idx + 1}/{frames}")
        ax_proj_z.set_title(f"Rotação apenas em Z ({0.6 * angle_deg:.1f}°)")
        ax_proj_combo.set_title("Translação + rotações Y/Z combinadas")
        return scatter_z, scatter_combo, camera_marker

    anim = FuncAnimation(fig, update, frames=frames, interval=120, blit=False, repeat=True)

    gif_path = Path(__file__).with_name("camera_variacoes.gif")
    anim.save(gif_path, writer=PillowWriter(fps=12))
    print(f"GIF salvo em {gif_path}")

    plt.tight_layout()
    plt.close(fig)


def generate_shape_sequence_gif(frames_per_shape: int = 28) -> None:
    shapes = [
        ("Cubo", CUBE),
        ("Pirâmide", build_pyramid()),
        ("Esfera aproximada", build_sphere()),
        ("Nuvem aleatória", build_random_cloud()),
    ]

    frame_specs = []
    for idx, _ in enumerate(shapes):
        frame_specs.extend([(idx, step) for step in range(frames_per_shape)])

    view = look_at(np.array([1.4, 1.7, 2.4], dtype=float), TARGET)

    fig = plt.figure(figsize=(10, 4.5))
    ax_world = fig.add_subplot(1, 2, 1, projection="3d")
    ax_world.set_xlim(0.0, 1.2)
    ax_world.set_ylim(0.0, 1.2)
    ax_world.set_zlim(0.0, 1.2)
    ax_world.set_xlabel("X")
    ax_world.set_ylabel("Y")
    ax_world.set_zlabel("Z")
    ax_world.view_init(elev=30, azim=35)

    ax_proj = fig.add_subplot(1, 2, 2)
    ax_proj.set_xlim(-2.0, 2.0)
    ax_proj.set_ylim(-2.0, 2.0)
    ax_proj.grid(True, linestyle="--", linewidth=0.5)
    ax_proj.set_xlabel("x projetado")
    ax_proj.set_ylabel("y projetado")

    world_scatter = ax_world.scatter([], [], [], c="royalblue")
    proj_scatter = ax_proj.scatter([], [], c="tomato")

    def update(frame_info: tuple[int, int]):
        nonlocal world_scatter, proj_scatter
        shape_idx, step = frame_info
        shape_name, points = shapes[shape_idx]

        projected = project_points((view @ points.T).T)

        world_scatter.remove()
        proj_scatter.remove()
        world_scatter = ax_world.scatter(points[:, 0], points[:, 1], points[:, 2], c="royalblue", s=30)
        proj_scatter = ax_proj.scatter(projected[:, 0], projected[:, 1], c="tomato", s=30)

        ax_world.set_title(f"Objeto 3D: {shape_name}")
        ax_proj.set_title("Projeção perspectiva da cena atual")
        return world_scatter, proj_scatter

    anim = FuncAnimation(fig, update, frames=frame_specs, interval=140, blit=False, repeat=True)

    gif_path = Path(__file__).with_name("objetos_variados.gif")
    anim.save(gif_path, writer=PillowWriter(fps=10))
    print(f"GIF salvo em {gif_path}")

    plt.tight_layout()
    plt.close(fig)


def main() -> None:
    generate_camera_variations_gif()
    generate_shape_sequence_gif()


if __name__ == "__main__":
    main()
