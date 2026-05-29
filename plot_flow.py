import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as F
from torchvision.utils import flow_to_image

plt.rcParams["savefig.bbox"] = "tight"


SEQ_ID = "03"


def plot(imgs, **imshow_kwargs):
    if not isinstance(imgs[0], list):
        # Make a 2d grid even if there's just 1 row
        imgs = [imgs]

    num_rows = len(imgs)
    num_cols = len(imgs[0])
    _, axs = plt.subplots(nrows=num_rows, ncols=num_cols, squeeze=False)
    for row_idx, row in enumerate(imgs):
        for col_idx, img in enumerate(row):
            ax = axs[row_idx, col_idx]
            img = F.to_pil_image(img.to("cpu"))
            ax.imshow(np.asarray(img), **imshow_kwargs)
            ax.set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])

    plt.tight_layout()


def load_flow_image(path: str) -> torch.Tensor:
    flow_img = np.load(path)["flow"]  # (2, H, W)
    return flow_to_image(torch.from_numpy(flow_img))  # (3, H, W)


if __name__ == "__main__":
    for file in os.listdir(
        f"./data/preprocessed_flow/raft_flow_20260405_223622/{SEQ_ID}"
    ):
        if file.endswith(".npz"):
            print(f"Loading flow from: {file}")
            flow_vis = load_flow_image(
                f"./data/preprocessed_flow/raft_flow_20260405_223622/{SEQ_ID}/{file}"
            )  # (3, H, W)
            # plot([flow_vis])
            bgr_image = cv2.cvtColor(
                flow_vis.permute(1, 2, 0).numpy(), cv2.COLOR_RGB2BGR
            )
            cv2.imshow("Flow Visualization", bgr_image)
            cv2.waitKey(0)  # Wait for a key press to close the window
