#!/bin/bash

# Usage: ./setup_dataset.sh <kitti_gray_zip> <kitti_pose_zip>
kitti_gray_zip=$1
kitti_pose_zip=$2

# Create dataset directory if it doesn't exist
mkdir -p data/dataset/kitti

# Unzip the grayscale images
unzip -q "$kitti_gray_zip" -d data/dataset/kitti/

# Unzip the pose files
unzip -q "$kitti_pose_zip" -d data/dataset/kitti/

# remove unused files
for seq in {11..21}; do
	rm -rf "data/dataset/kitti/dataset/sequences/$seq"
done