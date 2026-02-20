import numpy as np


def get_camera_parameters(pred_cam, bbox):
    # Get intrinsic and extrinsic parameters from PARE/VIBE output
    FOCAL_LENGTH = 5000.0
    CROP_SIZE = 224

    bbox_cx, bbox_cy, bbox_w, bbox_h = bbox
    assert bbox_w == bbox_h

    bbox_size = bbox_w
    bbox_x = bbox_cx - bbox_w / 2.0
    bbox_y = bbox_cy - bbox_h / 2.0

    scale = bbox_size / CROP_SIZE

    cam_intrinsics = np.eye(3)
    cam_intrinsics[0, 0] = FOCAL_LENGTH * scale
    cam_intrinsics[1, 1] = FOCAL_LENGTH * scale
    cam_intrinsics[0, 2] = bbox_size / 2.0 + bbox_x
    cam_intrinsics[1, 2] = bbox_size / 2.0 + bbox_y

    cam_s, cam_tx, cam_ty = pred_cam
    trans = [cam_tx, cam_ty, 2 * FOCAL_LENGTH / (CROP_SIZE * cam_s + 1e-9)]

    cam_extrinsics = np.eye(4)
    cam_extrinsics[:3, 3] = trans

    return cam_intrinsics, cam_extrinsics
