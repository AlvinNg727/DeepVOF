import matplotlib.pyplot as plt
import numpy as np

# DATASET_IMG_PATH = "./data/dataset/kitti/data_odometry_gray"
# DATASET_PATH = "./data/dataset/kitti"
DATASET_PATH = "./data/dataset/cityscapes/city"

sequence = "05"
# pose = np.loadtxt(f"{DATASET_PATH}/dataset/poses/{sequence}.txt")
pose = np.loadtxt(f"{DATASET_PATH}/frankfurt/1/poses.txt")

pose = pose.reshape(-1, 3, 4)

# Translation is the last column of each 3x4 camera pose matrix.
trajectory = pose[:, :, 3]
x, y, z = trajectory[:, 0], trajectory[:, 1], trajectory[:, 2]

rot = pose[0][:, :3]
trans = pose[0][:, 3]

print(f"Pose: {pose[0]}")
print(f"Rotation: {rot}")
print(f"Translation: {trans}")

# 3D trajectory plot
fig = plt.figure()
ax = plt.axes(projection="3d")
ax.plot3D(x, y, z, color="tab:blue", linewidth=1.5)
ax.scatter(x[0], y[0], z[0], color="green", s=40, label="start")
ax.scatter(x[-1], y[-1], z[-1], color="red", s=40, label="end")
ax.set_title(f"KITTI Sequence {sequence} Pose Trajectory")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.legend()

# Keep axis scale comparable so the geometry is not visually distorted.
ax.set_box_aspect((np.ptp(x), np.ptp(y), np.ptp(z) if np.ptp(z) > 0 else 1.0))

plt.show()
