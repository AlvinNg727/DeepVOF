#!/bin/bash

if [ "$#" -ne 2 ]; then
	echo "Usage: ./setup_dataset.sh <kitti_color_zip> <kitti_pose_zip>"
	exit 1
fi

kitti_color_zip=$1
kitti_pose_zip=$2

# Create dataset directory if it doesn't exist
mkdir -p data/dataset/kitti

# Unzip the color images
unzip -q "$kitti_color_zip" -d data/dataset/kitti/

# Unzip the pose files
unzip -q "$kitti_pose_zip" -d data/dataset/kitti/

# remove unused files
for seq in {11..21}; do
	rm -rf "data/dataset/kitti/dataset/sequences/$seq"
done