import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button


# ---------- Linear algebra core ----------

def link_transform(angle, length):
    """Homogeneous 3x3 transform: rotate by `angle`, then move `length` along the new x-axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [c, -s, length * c],
        [s,  c, length * s],
        [0,  0, 1.0],
    ])


def forward_kinematics(t1, t2, L1, L2):
    T1 = link_transform(t1, L1)
    T2 = link_transform(t2, L2)
    T = T1 @ T2
    return T1, T2, T, T1[:2, 2], T[:2, 2]


def jacobian(t1, t2, L1, L2):
    s1, c1 = np.sin(t1), np.cos(t1)
    s12, c12 = np.sin(t1 + t2), np.cos(t1 + t2)
    return np.array([
        [-L1 * s1 - L2 * s12, -L2 * s12],
        [ L1 * c1 + L2 * c12,  L2 * c12],
    ])


def inverse_kinematics(x, y, L1, L2, elbow_down=False):
    """Analytic IK. If the target is out of reach, returns the closest configuration."""
    r2 = x * x + y * y
    c2_raw = (r2 - L1**2 - L2**2) / (2 * L1 * L2)
    reachable = abs(c2_raw) <= 1.0
    c2 = np.clip(c2_raw, -1.0, 1.0)
    s2 = (-1 if elbow_down else 1) * np.sqrt(1 - c2**2)
    t2 = np.arctan2(s2, c2)
    t1 = np.arctan2(y, x) - np.arctan2(L2 * s2, L1 + L2 * c2)
    return t1, t2, reachable


def format_matrix(M):
    rows = ["[" + "  ".join(f"{v:7.3f}" for v in row) + "]" for row in M]
    return "\n".join("  " + r for r in rows)


# ---------- Interface ----------

class ArmApp:
    def __init__(self):
        self.elbow_down = False
        self.target = None
        self.dragging = False
        self.busy = False  # guards against slider callbacks firing while we set values

        self.fig = plt.figure(figsize=(12, 7))
        self.fig.canvas.manager.set_window_title("Robot Arm Simulator")

        self.ax = self.fig.add_axes([0.04, 0.30, 0.52, 0.66])
        self.info_ax = self.fig.add_axes([0.60, 0.30, 0.38, 0.66])
        self.info_ax.axis("off")
        self.info_text = self.info_ax.text(
            0.0, 1.0, "", family="monospace", fontsize=9, va="top"
        )

        slider_specs = [
            ("theta1 (deg)", -180, 180, 45, 1),
            ("theta2 (deg)", -170, 170, 60, 1),
            ("L1", 1.0, 5.0, 3.0, 0.1),
            ("L2", 1.0, 5.0, 2.5, 0.1),
        ]
        self.sliders = []
        for i, (label, lo, hi, init, step) in enumerate(slider_specs):
            axis = self.fig.add_axes([0.10, 0.22 - i * 0.05, 0.42, 0.025])
            s = Slider(axis, label, lo, hi, valinit=init, valstep=step)
            s.on_changed(self.on_slider)
            self.sliders.append(s)
        self.s_t1, self.s_t2, self.s_L1, self.s_L2 = self.sliders

        self.elbow_button = Button(self.fig.add_axes([0.60, 0.08, 0.16, 0.05]), "Elbow down")
        self.elbow_button.on_clicked(self.toggle_elbow)

        self.reset_button = Button(self.fig.add_axes([0.80, 0.08, 0.16, 0.05]), "Reset")
        self.reset_button.on_clicked(self.reset)

        self.fig.canvas.mpl_connect("button_press_event", self.on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)

        self.update()

    # --- helpers ---

    def current_params(self):
        return (
            np.deg2rad(self.s_t1.val),
            np.deg2rad(self.s_t2.val),
            self.s_L1.val,
            self.s_L2.val,
        )

    def set_angles_from_ik(self, x, y):
        L1, L2 = self.s_L1.val, self.s_L2.val
        t1, t2, reachable = inverse_kinematics(x, y, L1, L2, self.elbow_down)
        self.busy = True
        self.s_t1.set_val(round(np.rad2deg(np.arctan2(np.sin(t1), np.cos(t1)))))
        self.s_t2.set_val(round(np.rad2deg(np.arctan2(np.sin(t2), np.cos(t2)))))
        self.busy = False
        return reachable

    # --- event handlers ---

    def on_slider(self, _val):
        if self.busy:
            return
        self.update()

    def toggle_elbow(self, _event):
        self.elbow_down = not self.elbow_down
        self.elbow_button.label.set_text("Elbow up" if self.elbow_down else "Elbow down")
        if self.target is not None:
            self.set_angles_from_ik(*self.target)
        self.update()

    def reset(self, _event):
        self.target = None
        self.busy = True
        self.s_t1.set_val(45)
        self.s_t2.set_val(60)
        self.s_L1.set_val(3.0)
        self.s_L2.set_val(2.5)
        self.busy = False
        self.update()

    def on_press(self, event):
        if event.inaxes is self.ax and event.button == 1:
            self.dragging = True
            self.handle_target(event)

    def on_motion(self, event):
        if self.dragging and event.inaxes is self.ax:
            self.handle_target(event)

    def on_release(self, _event):
        self.dragging = False

    def handle_target(self, event):
        self.target = (event.xdata, event.ydata)
        self.set_angles_from_ik(*self.target)
        self.update()

    # --- drawing ---

    def update(self):
        t1, t2, L1, L2 = self.current_params()
        T1, T2, T, joint, end = forward_kinematics(t1, t2, L1, L2)
        J = jacobian(t1, t2, L1, L2)
        det = np.linalg.det(J)

        ax = self.ax
        ax.clear()
        reach = L1 + L2 + 0.5
        ax.set_xlim(-reach, reach)
        ax.set_ylim(-reach, reach)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="gray", lw=0.8)
        ax.axvline(0, color="gray", lw=0.8)

        # Reachable workspace ring
        theta = np.linspace(0, 2 * np.pi, 300)
        ax.plot((L1 + L2) * np.cos(theta), (L1 + L2) * np.sin(theta),
                ":", color="gray", lw=0.8)
        ax.plot(abs(L1 - L2) * np.cos(theta), abs(L1 - L2) * np.sin(theta),
                ":", color="gray", lw=0.8)

        pts = np.array([[0, 0], joint, end])
        ax.plot(pts[:, 0], pts[:, 1], "-o", lw=6, ms=8, color="#2f4a6d")

        if self.target is not None:
            ax.plot(*self.target, "o", color="#c2410c", ms=10, mfc="none", mew=2)
            ax.plot(*self.target, "o", color="#c2410c", ms=3)

        ax.set_title("Click or drag to set a target")

        reached_note = ""
        if self.target is not None:
            err = np.linalg.norm(np.array(self.target) - end)
            reached_note = "reachable" if err < 1e-2 else "unreachable: closest pose shown"

        singular = abs(det) < 1e-3
        status = "SINGULAR (det J = 0)" if singular else "non-singular"
        self.info_text.set_text(
            "T1 = Rot(theta1) . Trans(L1)\n"
            f"{format_matrix(T1)}\n\n"
            "T2 = Rot(theta2) . Trans(L2)\n"
            f"{format_matrix(T2)}\n\n"
            "T = T1 . T2\n"
            f"{format_matrix(T)}\n\n"
            "Jacobian J\n"
            f"{format_matrix(J)}\n\n"
            f"det J = {det:.4f}  ({status})\n"
            f"Tip position: x = {end[0]:.3f}, y = {end[1]:.3f}\n"
            f"{reached_note}"
        )
        self.fig.canvas.draw_idle()


def main():
    app = ArmApp()  # keep a reference so the widgets stay responsive
    plt.show()


if __name__ == "__main__":
    main()
