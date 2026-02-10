'''
GenTrack2: An Improved Hybrid Approach for Multi-Object Tracking
Maintenance: Toan Van Nguyen, email: toanvn@mmmi.sdu.dk
'''

import matplotlib.pyplot as plt
from collections import deque
import numpy as np

class VelocityOnlinePlot:
    def __init__(self, target_id, M=50, integratedVel=True):
        """
        target_id: ID of the target using for velocity debugging
        M: number of latest frames to display in graphs
        integratedVel: show combined 2D displacement or full velocity
        """
        self.target_id = target_id
        self.M = M
        self.integratedVel = integratedVel

        # Determine number of channels and labels
        if self.integratedVel:
            self.n_channels = 3
            self.labels = ["dX", "dw", "dh"]
        else:
            self.n_channels = 4
            self.labels = ["du", "dv", "dw", "dh"]

        # Initialize history and plotting
        self.vel_history = [deque(maxlen=M) for _ in range(self.n_channels)]
        plt.ion()
        self.fig, self.axs = plt.subplots(self.n_channels, 1, figsize=(8, 10), sharex=True)
        self.lines = []

        for i, ax in enumerate(self.axs):
            line, = ax.plot([], [], 'b-', lw=2)
            self.lines.append(line)
            ax.set_ylabel(self.labels[i])
            ax.set_ylim(-10, 10)  # initial range
            ax.grid(True)

        self.axs[0].set_title(f"Velocity of object (ID: {self.target_id}) in image pixel coordinates", fontsize=14)
        self.axs[-1].set_xlabel("Frames (right is most recent)")

    def update(self, track_ids, velocities):
        # get velocity of the target
        if self.target_id in track_ids:
            idx = np.where(track_ids == self.target_id)[0][0]
            vel = velocities[idx]
        else:
            vel = [0, 0, 0, 0]


        # append to history
        if self.integratedVel:
            tmp_vel = [np.linalg.norm(vel[:2]), vel[2], vel[3]]
        else:
            tmp_vel = vel[:self.n_channels]

        for i in range(self.n_channels):
            self.vel_history[i].append(tmp_vel[i])

        x = list(range(-len(self.vel_history[0]) + 1, 1))  # 0 = most recent

        # update plot
        for i in range(self.n_channels):
            self.lines[i].set_xdata(x)
            self.lines[i].set_ydata(self.vel_history[i])
            self.axs[i].set_xlim(-self.M + 1, 0)
            vmin, vmax = min(self.vel_history[i]), max(self.vel_history[i])
            if vmin == vmax:
                vmin -= 1
                vmax += 1
            self.axs[i].set_ylim(vmin - 1, vmax + 1)

        plt.pause(0.01)

