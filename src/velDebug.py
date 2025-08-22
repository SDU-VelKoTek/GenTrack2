import matplotlib.pyplot as plt
from collections import deque
import numpy as np

class VelocityOnlinePlot:
    def __init__(self, target_id, M=50):
        """
        target_id: ID of the target to track
        M: number of latest frames to show
        """
        self.target_id = target_id
        self.M = M
        self.vel_history = [deque(maxlen=M) for _ in range(4)]  # dx, dy, dw, dh

        plt.ion()
        self.fig, self.axs = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
        self.lines = []
        labels = ["dx", "dy", "dw", "dh"]
        for i, ax in enumerate(self.axs):
            line, = ax.plot([], [], 'b-', lw=2)
            self.lines.append(line)
            ax.set_ylabel(labels[i])
            ax.set_ylim(-10, 10)  # adjust based on expected velocity range
            ax.grid(True)
        self.axs[-1].set_xlabel("Recent frames (most recent = right)")

    def update(self, track_ids, velocities):
        # get velocity of the target
        if self.target_id in track_ids:
            idx = np.where(track_ids == self.target_id)[0][0]
            vel = velocities[idx]  # [dx, dy, dw, dh]
        else:
            vel = [0, 0, 0, 0]  # or np.nan

        # append to history
        for i in range(4):
            self.vel_history[i].append(vel[i])

        x = list(range(-len(self.vel_history[0]) + 1, 1))  # 0 = most recent

        # update plot
        for i in range(4):
            self.lines[i].set_xdata(x)
            self.lines[i].set_ydata(self.vel_history[i])
            self.axs[i].set_xlim(-self.M + 1, 0)
            vmin, vmax = min(self.vel_history[i]), max(self.vel_history[i])
            if vmin == vmax:
                vmin -= 1
                vmax += 1
            self.axs[i].set_ylim(vmin - 1, vmax + 1)

        plt.pause(0.01)