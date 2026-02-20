import os

import cv2
import numpy as np
import tqdm

import smplx
import torch
import torch.nn.functional as F

from torch.utils.data import Dataset

from configs.config import cfg

from datasets.utils.body_util_smplx import (
    approx_gaussian_bone_volumes,
    body_pose_to_body_RTs,
    get_canonical_global_tfms,
)
from datasets.utils.camera_util import (
    apply_global_tfm_to_camera,
    get_rays_from_KRT,
    rays_intersect_3d_bbox,
    rotate_camera_by_frame_idx,
)
from datasets.utils.image_util import load_image
from datasets.utils.rotation_util import matrix_to_axis_angle


class HumanNeRFDataset(Dataset):
    """
    Dataset class adapted from HumanNeRF.
    """

    def __init__(
        self,
        args,
        bgcolor=None,
        ray_shoot_mode="image",
        test_poses=None,
        test=False,
        freeview=False,
        frame_idx_freeview=0,
        total_frames_freeview=100,
    ):
        self.bgcolor = bgcolor
        self.ray_shoot_mode = ray_shoot_mode
        self.args = args

        self.freeview = freeview
        self.frame_idx_freeview = frame_idx_freeview
        self.total_frames_freeview = total_frames_freeview

        # smpl_dir_path = os.path.join(
        #     os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "models/smpl"
        # )

        # smpl_model = SMPL(sex="male", model_dir=smpl_dir_path)

        # Create SMPL-X model
        smplx_dir_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "models/smplx"
        )
        smplx_path = os.path.dirname(smplx_dir_path)  # "./models/"
        model_params = dict(
            model_path=smplx_path,
            model_type="smplx",
            create_global_orient=True,
            create_body_pose=True,
            create_betas=True,
            num_betas=10,
            create_left_hand_pose=True,
            create_right_hand_pose=True,
            use_pca=False,
            flat_hand_mean=False,
            create_expression=True,
            num_expression_coeffs=10,
            num_pca_comps=12,
            create_jaw_pose=True,
            create_leye_pose=True,
            create_reye_pose=True,
            create_transl=False,
        )
        smplx_model = smplx.create(**model_params)

        self.frames = [
            os.path.join(self.args.data, "frames", fname)
            for fname in sorted(os.listdir(os.path.join(self.args.data, "frames")))
            if fname.endswith(".png")
        ]  # [560:560+300]
        self.masks = [fname.replace("/frames/", "/masks/") for fname in self.frames]
        self.segmentation = [
            fname.replace("/frames/", "/segmentation/")
            for fname in self.frames
        ]

        # Load ExPose fitting results
        self.data_paths = [
            fname.replace("/frames/", "/expose/").replace(".png", ".npz")
            for fname in self.frames
        ]
        data = self.load_data(self.data_paths)

        self.Rh = []
        self.Th = []
        self.poses = []
        self.poses_hands = []
        self.expressions = []
        self.joints = []
        self.joints_hands = []
        self.tpose_joints = []
        self.tpose_joints_hands = []
        self.cam_intrinsics = []
        self.cam_extrinsics = []

        if test_poses is not None:
            self.frames = self.frames[: len(test_poses["body_pose"])]  # ["body_pose"])]
            self.masks = self.masks[: len(test_poses["body_pose"])]  # ["body_pose"])]
            # data["pose"] = data["pose"][: len(test_poses)]
            # data["pose"] = test_poses
            #     test_poses - test_poses.mean(axis=0) + data["pose"].mean(axis=0)
            # )

            # expression=i[j][165:265].unsqueeze_(dim=0) if exp else expression,
            # jaw_pose=i[j][0:3].unsqueeze_(dim=0),
            # leye_pose=i[j][3:6].unsqueeze_(dim=0),
            # reye_pose=i[j][6:9].unsqueeze_(dim=0),
            # global_orient=i[j][9:12].unsqueeze_(dim=0),
            # body_pose=i[j][12:75].unsqueeze_(dim=0),
            # left_hand_pose=i[j][75:120].unsqueeze_(dim=0),
            # right_hand_pose=i[j][120:165].unsqueeze_(dim=0),

            # body_pose = np.array([matrix_to_axis_angle(torch.from_numpy(data["body_pose"][i])).reshape(-1).numpy() for i in range(len(self.frames))])
            # global_orient = np.array([matrix_to_axis_angle(torch.from_numpy(data["global_orient"][i])).reshape(-1).numpy() for i in range(len(self.frames))])
            # test_poses[:, 12:75] = test_poses[:, 12:75] - test_poses[:, 12:75].mean(axis=0) + body_pose.mean(axis=0)
            # test_poses[:, 9:12] = test_poses[:, 9:12] - test_poses[:, 9:12].mean(axis=0) + global_orient.mean(axis=0)

        for i in range(len(self.frames)):
            if test_poses is None:
            
                poses = matrix_to_axis_angle(
                    torch.from_numpy(data["body_pose"][i])
                ).reshape(-1)
                global_orient = matrix_to_axis_angle(
                    torch.from_numpy(data["global_orient"][i])
                ).reshape(-1)
                jaw_pose = matrix_to_axis_angle(
                    torch.from_numpy(data["jaw_pose"][i])
                ).reshape(-1)
                left_hand_pose = matrix_to_axis_angle(
                    torch.from_numpy(data["left_hand_pose"][i])
                ).reshape(-1)
                right_hand_pose = matrix_to_axis_angle(
                    torch.from_numpy(data["right_hand_pose"][i])
                ).reshape(-1)
                expression = torch.from_numpy(data["expression"][i])
            else:

                # # poses = torch.from_numpy(test_poses[i, 3:])
                poses = matrix_to_axis_angle(
                    torch.from_numpy(test_poses["body_pose"][i])
                ).reshape(-1)
                global_orient = matrix_to_axis_angle(
                    torch.from_numpy(test_poses["global_orient"][i])
                ).reshape(-1)
                jaw_pose = matrix_to_axis_angle(
                    torch.from_numpy(test_poses["jaw_pose"][i])
                ).reshape(-1)
                left_hand_pose = matrix_to_axis_angle(
                    torch.from_numpy(test_poses["left_hand_pose"][i])
                ).reshape(-1)
                right_hand_pose = matrix_to_axis_angle(
                    torch.from_numpy(test_poses["right_hand_pose"][i])
                ).reshape(-1)
                expression = torch.from_numpy(test_poses["expression"][i])

                ## Normalize expression
                # exp_orig = torch.from_numpy(data["expression"][i])
                # expression = (expression / expression.std(0)) * exp_orig.std(0)
                # expression = expression - expression.mean(0) + exp_orig.mean(0)

                # poses_orig = matrix_to_axis_angle(
                #     torch.from_numpy(data["body_pose"][i])
                # ).reshape(-1)
                # poses = (poses / poses.std(0)) * poses_orig.std(0)
                # poses = poses - poses.mean(0) + poses_orig.mean(0)

                # global_orient_orig = matrix_to_axis_angle(
                #     torch.from_numpy(data["global_orient"][i])
                # ).reshape(-1)
                # global_orient = (
                #     global_orient / global_orient.std(0)
                # ) * global_orient_orig.std(0)
                # global_orient = (
                #     global_orient - global_orient.mean(0) + global_orient_orig.mean(0)
                # )

                ## Normalize jaw
                # jaw_pose_orig = matrix_to_axis_angle(
                #     torch.from_numpy(data["jaw_pose"][i])
                # ).reshape(-1)
                # jaw_pose = (jaw_pose / jaw_pose.std(0)) * jaw_pose_orig.std(0)
                # jaw_pose = jaw_pose - jaw_pose.mean(0) + jaw_pose_orig.mean(0)
                # left_hand_pose_orig = matrix_to_axis_angle(
                #     torch.from_numpy(data["left_hand_pose"][i])
                # ).reshape(-1)
                # left_hand_pose = (
                #     left_hand_pose / left_hand_pose.std(0)
                # ) * left_hand_pose_orig.std(0)
                # left_hand_pose = (
                #     left_hand_pose
                #     - left_hand_pose.mean(0)
                #     + left_hand_pose_orig.mean(0)
                # )
                # right_hand_pose_orig = matrix_to_axis_angle(
                #     torch.from_numpy(data["right_hand_pose"][i])
                # ).reshape(-1)
                # right_hand_pose = (
                #     right_hand_pose / right_hand_pose.std(0)
                # ) * right_hand_pose_orig.std(0)
                # right_hand_pose = (
                #     right_hand_pose
                #     - right_hand_pose.mean(0)
                #     + right_hand_pose_orig.mean(0)
                # )

                # global_orient_orig = torch.from_numpy(data["global_orient"][i]).squeeze()
                # poses_orig = torch.from_numpy(data["body_pose_axis"][i])
                # poses = (poses / poses.std(0)) * poses_orig.std(0)
                # poses = poses - poses.mean(0) + poses_orig.mean(0)
                # global_orient = (
                #     global_orient / global_orient.std(0)
                # ) * global_orient_orig.std(0)
                # global_orient = (
                #     global_orient - global_orient.mean(0) + global_orient_orig.mean(0)
                # )

                # jaw_pose_orig = torch.from_numpy(data["jaw_pose"][i])
                # jaw_pose = (jaw_pose / jaw_pose.std(0)) * jaw_pose_orig.std(0)
                # jaw_pose = jaw_pose - jaw_pose.mean(0) + jaw_pose_orig.mean(0)
                # left_hand_pose_orig = torch.from_numpy(
                #     np.einsum(
                #         "bi,ij->bj",
                #         data["left_hand_pose"][i][None],
                #         left_hand_c[:12, :],
                #     )
                # ).squeeze()
                # right_hand_pose_orig = torch.from_numpy(
                #     np.einsum(
                #         "bi,ij->bj",
                #         data["right_hand_pose"][i][None],
                #         right_hand_c[:12, :],
                #     )
                # ).squeeze()
                # left_hand_pose = (
                #     left_hand_pose / left_hand_pose.std(0)
                # ) * left_hand_pose_orig.std(0)
                # left_hand_pose = (
                #     left_hand_pose
                #     - left_hand_pose.mean(0)
                #     + left_hand_pose_orig.mean(0)
                # )
                # right_hand_pose = (
                #     right_hand_pose / right_hand_pose.std(0)
                # ) * right_hand_pose_orig.std(0)
                # right_hand_pose = (
                #     right_hand_pose
                #     - right_hand_pose.mean(0)
                #     + right_hand_pose_orig.mean(0)
                # )

            betas = torch.from_numpy(data["betas"][i])

            if test_poses is not None:
                K = np.array(
                    [
                        [
                            test_poses["focal_length_in_px"][0],
                            0.0,
                            test_poses["center"][0, 0],
                        ],
                        [
                            0.0,
                            test_poses["focal_length_in_px"][0],
                            test_poses["center"][0, 1],
                        ],
                        [0.0, 0.0, 1.0],
                    ]
                )
                E = np.array(
                    [
                        [1.0, 0.0, 0.0, test_poses["transl"][0, 0]],
                        [0.0, 1.0, 0.0, test_poses["transl"][0, 1]],
                        [0.0, 0.0, 1.0, test_poses["transl"][0, 2]],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                )
            else:
                K = np.array(
                    [
                        [data["focal_length_in_px"][i], 0.0, data["center"][i, 0]],
                        [0.0, data["focal_length_in_px"][i], data["center"][i, 1]],
                        [0.0, 0.0, 1.0],
                    ]
                )
                E = np.array(
                    [
                        [1.0, 0.0, 0.0, data["transl"][i, 0]],
                        [0.0, 1.0, 0.0, data["transl"][i, 1]],
                        [0.0, 0.0, 1.0, data["transl"][i, 2]],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                )

            # joints = smplx_model(
            #     betas=betas[None],
            #     expression=expression[None],
            #     jaw_pose=jaw_pose[None],
            #     # leye_pose=pred[:, 3:6],
            #     # reye_pose=pred[:, 6:9],
            #     global_orient=global_orient[None],
            #     body_pose=poses[None],
            #     left_hand_pose=left_hand_pose[None],
            #     right_hand_pose=right_hand_pose[None],
            #     return_verts=True,
            # )["joints"][0]

            # from smplx.joint_names import JOINT_NAMES

            # Get T-pose joints
            tpose_joints = smplx_model(
                betas=betas[None],
                expression=torch.zeros_like(expression[None]),
                jaw_pose=torch.zeros_like(jaw_pose[None]),
                # leye_pose=pred[:, 3:6],
                # reye_pose=pred[:, 6:9],
                global_orient=torch.zeros_like(global_orient[None]),
                body_pose=torch.zeros_like(poses[None]),
                left_hand_pose=torch.zeros_like(left_hand_pose[None]),
                right_hand_pose=torch.zeros_like(right_hand_pose[None]),
                return_verts=True,
            )["joints"][0]

            # Only body
            # tpose_joints = torch.cat(
            #     (tpose_joints[:22], tpose_joints[25:26], tpose_joints[40:41]), dim=0
            # )
            tpose_joints = tpose_joints[:22]
            # Body and hands
            # tpose_joints = tpose_joints[:55]
            # tpose_joints_hands = torch.cat(
            #     (tpose_joints[20:22], tpose_joints[25:55]), dim=0
            # )
            tpose_joints = tpose_joints.detach().numpy()
            # tpose_joints_hands = tpose_joints_hands.detach().numpy()

            # get global Rh, Th
            pelvis_pos = tpose_joints[0].copy()
            Th = pelvis_pos
            Rh = global_orient.detach().numpy().copy()

            # get refined T-pose joints
            tpose_joints = tpose_joints - pelvis_pos[None, :]

            # remove global rotation from body pose
            global_orient[:] = 0

            # get posed joints using body poses without global rotation
            joints = smplx_model(
                betas=betas[None],
                expression=expression[None],
                jaw_pose=jaw_pose[None],
                # leye_pose=pred[:, 3:6],
                # reye_pose=pred[:, 6:9],
                global_orient=global_orient[None],
                body_pose=poses[None],
                left_hand_pose=left_hand_pose[None],
                right_hand_pose=right_hand_pose[None],
                return_verts=True,
            )["joints"][0]

            # Only body
            # joints = torch.cat((joints[:22], joints[25:26], joints[40:41]), dim=0)
            joints = joints[:22]
            # Body and hands
            # joints = joints[:55]
            # joints_hands = torch.cat((joints[20:22], joints[25:55]), dim=0)
            joints = joints.detach().numpy()
            # joints_hands = joints_hands.detach().numpy()

            joints = joints - pelvis_pos[None, :]

            self.Rh.append(Rh)
            self.Th.append(Th)
            self.poses.append(
                np.concatenate(
                    (
                        global_orient,
                        poses,
                        # jaw_pose,
                        # np.zeros_like(jaw_pose),  # left eye
                        # np.zeros_like(jaw_pose),  # right eye
                        # left_hand_pose,
                        # right_hand_pose,
                    )
                )
            )
            self.poses_hands.append(
                np.concatenate(
                    (
                        # poses,
                        left_hand_pose,
                        right_hand_pose,
                    )
                )
            )
            self.expressions.append(
                np.concatenate(
                    (
                        jaw_pose,
                        expression,
                    )
                )
            )
            self.joints.append(joints)
            # self.joints_hands.append(joints_hands)
            self.tpose_joints.append(tpose_joints)
            # self.tpose_joints_hands.append(tpose_joints_hands)
            self.cam_intrinsics.append(K)
            self.cam_extrinsics.append(E)

        if test:
            # Temporal smoothing for test
            self.kernel_size = 5
            self.poses = np.stack(self.poses)
            self.poses = self.smoothen_SG(self.poses, n=2, kernel_size=self.kernel_size)
            self.Rh = np.stack(self.Rh)
            rh_sign = np.sign(self.Rh)
            rh_sign_0 = rh_sign[0][0]
            for i_rh in range(self.Rh.shape[0]):
                if rh_sign[i_rh][0] != rh_sign_0:
                    self.Rh[i_rh] = self.Rh[i_rh - 1]
            self.Rh = self.smoothen_SG(self.Rh, n=2, kernel_size=self.kernel_size)
            self.Th = np.stack(self.Th)
            self.Th = self.smoothen_SG(self.Th, n=2, kernel_size=self.kernel_size)
            self.tpose_joints = np.stack(self.tpose_joints).reshape(
                len(self.tpose_joints), -1
            )
            self.tpose_joints = self.smoothen_SG(
                self.tpose_joints, n=2, kernel_size=self.kernel_size
            ).reshape(self.tpose_joints.shape[0], 22, 3)
            self.cam_intrinsics = (
                np.stack(self.cam_intrinsics)
                .astype(np.float32)
                .reshape(len(self.cam_intrinsics), -1)
            )
            self.cam_intrinsics = self.smoothen_SG(
                self.cam_intrinsics, n=2, kernel_size=self.kernel_size
            ).reshape(self.cam_intrinsics.shape[0], 3, 3)
            self.cam_extrinsics = (
                np.stack(self.cam_extrinsics)
                .astype(np.float32)
                .reshape(len(self.cam_extrinsics), -1)
            )
            self.cam_extrinsics = self.smoothen_SG(
                self.cam_extrinsics, n=2, kernel_size=self.kernel_size
            ).reshape(self.cam_extrinsics.shape[0], 4, 4)

        avg_betas = torch.from_numpy(np.mean(data["betas"], axis=0))
        template_joints = smplx_model(
            betas=avg_betas[None],
            expression=torch.zeros_like(expression[None]),
            jaw_pose=torch.zeros_like(jaw_pose[None]),
            # leye_pose=pred[:, 3:6],
            # reye_pose=pred[:, 6:9],
            global_orient=torch.zeros_like(global_orient[None]),
            body_pose=torch.zeros_like(poses[None]),
            left_hand_pose=torch.zeros_like(left_hand_pose[None]),
            right_hand_pose=torch.zeros_like(right_hand_pose[None]),
            return_verts=True,
        )["joints"][0]

        # Only body
        # template_joints = torch.cat(
        #     (template_joints[:22], template_joints[25:26], template_joints[40:41]),
        #     dim=0,
        # )
        template_joints = template_joints[:22]
        # Body and hands
        # template_joints = template_joints[:55]
        # template_joints_hands = torch.cat(
        #     (template_joints[20:22], template_joints[25:55]), dim=0
        # )
        self.canonical_joints = template_joints.detach().numpy()
        # self.canonical_joints_hands = template_joints_hands.detach().numpy()

        _, self.canonical_bbox = self.load_canonical_joints()

        self.motion_weights_priors = approx_gaussian_bone_volumes(
            self.canonical_joints,
            self.canonical_bbox["min_xyz"],
            self.canonical_bbox["max_xyz"],
            grid_size=cfg.mweight_volume.volume_size,
        ).astype("float32")

        self.bbox = self.get_bbox()

        self.in_E, self.in_K = [], []
        self.in_dst_Rs, self.in_dst_Ts = [], []
        self.src_imgs = []

        print(f" -- Total Frames: {len(self.frames)}")

    @staticmethod
    def smoothen_SG(tensor, n=2, kernel_size=5):
        m = int((kernel_size - 1) / 2)
        tensor = torch.from_numpy(tensor)
        # Gaussian smoothing (low-pass filtering)
        sigma = 1.0
        fltr = np.arange(-(kernel_size // 2), kernel_size // 2 + 1)
        fltr = np.exp(-0.5 * fltr**2 / sigma**2)
        sg_filter = torch.from_numpy(fltr).float() / np.sum(fltr)
        # sg_filter = torch.from_numpy(savgol_coeffs(kernel_size, n)).float()
        sg_filter = sg_filter.view(1, 1, -1)  # .to(tensor.device)
        sg_filter = sg_filter.repeat(tensor.shape[1], 1, 1)

        with torch.no_grad():
            tensor = tensor.permute(1, 0).unsqueeze(0)  # [None, ...]
            padding = int((kernel_size - 1) / 2)
            p1d = (padding, padding)
            tensor = F.pad(tensor, pad=p1d, mode="replicate")
            tensor = F.conv1d(
                input=tensor, weight=sg_filter, padding=0, groups=tensor.shape[1]
            )

            return tensor.squeeze().permute(1, 0).contiguous().numpy()

    def load_data(self, data_paths):
        data = {}
        print("Loading data...")
        for i, path in tqdm.tqdm(enumerate(data_paths)):
            data_for_frame = np.load(path, allow_pickle=True)
            for key, value in data_for_frame.items():
                if key in ["fname", "full_pose"]:
                    continue
                if i == 0:
                    data[key] = [value]
                else:
                    data[key].append(value)
        for key, value in data.items():
            data[key] = np.array(value).astype(np.float32)
        return data

    def load_canonical_joints(self):
        canonical_bbox = self.skeleton_to_bbox(self.canonical_joints)
        return self.canonical_joints, canonical_bbox

    @staticmethod
    def skeleton_to_bbox(skeleton):
        min_xyz = np.min(skeleton, axis=0) - cfg.bbox_offset
        max_xyz = np.max(skeleton, axis=0) + cfg.bbox_offset

        return {"min_xyz": min_xyz, "max_xyz": max_xyz}

    def get_bbox(self):
        boxes = []
        for j in self.joints:
            bbox = self.skeleton_to_bbox(j)
            boxes.append(bbox)
        return boxes

    def query_dst_skeleton(self, index):
        return {
            "poses": self.poses[index],
            "tpose_joints": self.tpose_joints[index],
            # "poses_hands": self.poses_hands[index],
            # "tpose_joints_hands": self.tpose_joints_hands[index],
            "bbox": self.bbox[index].copy(),
            "Rh": self.Rh[index],
            "Th": self.Th[index],
        }

    def get_freeview_camera(self, frame_idx, freeview_idx, total_frames, trans=None):
        E = rotate_camera_by_frame_idx(
            extrinsics=self.cam_extrinsics[frame_idx],
            frame_idx=freeview_idx,
            period=total_frames,
            trans=trans,
            rotate_axis="y",
            inv_angle=False,
        )
        K = self.cam_intrinsics[frame_idx].copy()
        K[:2] *= cfg.resize_img_scale
        return K, E

    @staticmethod
    def select_rays(select_inds, rays_o, rays_d, ray_img, ray_seg, near, far):
        rays_o = rays_o[select_inds]
        rays_d = rays_d[select_inds]
        ray_img = ray_img[select_inds]
        ray_seg = ray_seg[select_inds]
        near = near[select_inds]
        far = far[select_inds]
        return rays_o, rays_d, ray_img, ray_seg, near, far

    def get_patch_ray_indices(
        self,
        N_patch,
        ray_mask,
        subject_mask,
        hands_mask,
        arms_mask,
        bbox_mask,
        patch_size,
        H,
        W,
        sample_hand_ratio=0.2,
    ):
        assert subject_mask.dtype == bool
        assert hands_mask.dtype == bool
        assert arms_mask.dtype == bool
        assert bbox_mask.dtype == bool

        bbox_exclude_subject_mask = np.bitwise_and(
            bbox_mask, np.bitwise_not(subject_mask)
        )

        list_ray_indices = []
        list_mask = []
        list_xy_min = []
        list_xy_max = []

        total_rays = 0
        patch_div_indices = [total_rays]
        for _n in range(N_patch):
            # let p = cfg.patch.sample_subject_ratio
            # prob p: we sample on subject area
            # prob (1-p): we sample on non-subject area but still in bbox
            if np.random.rand(1)[0] < cfg.patch.sample_subject_ratio:
                candidate_mask = subject_mask
                if np.random.rand(1)[0] < cfg.patch.sample_arm_ratio:
                    candidate_mask = arms_mask
                elif np.random.rand(1)[0] < sample_hand_ratio and hands_mask.sum() > 0:
                    candidate_mask = hands_mask
            else:
                candidate_mask = bbox_exclude_subject_mask

            ray_indices, mask, xy_min, xy_max = self._get_patch_ray_indices(
                ray_mask, candidate_mask, patch_size, H, W
            )

            assert len(ray_indices.shape) == 1
            total_rays += len(ray_indices)

            list_ray_indices.append(ray_indices)
            list_mask.append(mask)
            list_xy_min.append(xy_min)
            list_xy_max.append(xy_max)

            patch_div_indices.append(total_rays)

        select_inds = np.concatenate(list_ray_indices, axis=0)
        patch_info = {
            "mask": np.stack(list_mask, axis=0),
            "xy_min": np.stack(list_xy_min, axis=0),
            "xy_max": np.stack(list_xy_max, axis=0),
        }
        patch_div_indices = np.array(patch_div_indices)

        return select_inds, patch_info, patch_div_indices

    def _get_patch_ray_indices(self, ray_mask, candidate_mask, patch_size, H, W):
        assert len(ray_mask.shape) == 1
        assert ray_mask.dtype == bool
        assert candidate_mask.dtype == bool

        valid_ys, valid_xs = np.where(candidate_mask)

        # determine patch center
        select_idx = np.random.choice(valid_ys.shape[0], size=[1], replace=False)[0]
        center_x = valid_xs[select_idx]
        center_y = valid_ys[select_idx]

        # determine patch boundary
        half_patch_size = patch_size // 2
        x_min = np.clip(a=center_x - half_patch_size, a_min=0, a_max=W - patch_size)
        x_max = x_min + patch_size
        y_min = np.clip(a=center_y - half_patch_size, a_min=0, a_max=H - patch_size)
        y_max = y_min + patch_size

        sel_ray_mask = np.zeros_like(candidate_mask)
        sel_ray_mask[y_min:y_max, x_min:x_max] = True

        #####################################################
        ## Below we determine the selected ray indices
        ## and patch valid mask

        sel_ray_mask = sel_ray_mask.reshape(-1)
        inter_mask = np.bitwise_and(sel_ray_mask, ray_mask)
        select_masked_inds = np.where(inter_mask)

        masked_indices = np.cumsum(ray_mask) - 1
        select_inds = masked_indices[select_masked_inds]

        inter_mask = inter_mask.reshape(H, W)

        return (
            select_inds,
            inter_mask[y_min:y_max, x_min:x_max],
            np.array([x_min, y_min]),
            np.array([x_max, y_max]),
        )

    def load_image(self, index, bg_color):
        imagepath = self.frames[index]
        orig_img = np.array(load_image(imagepath))

        maskpath = self.masks[index]
        alpha_mask = np.array(load_image(maskpath, "rb"))

        segpath = self.segmentation[index]
        ## Remove flip for zju-mocap
        seg = cv2.flip(np.array(load_image(segpath, "rb")), 1)

        hands_mask = np.zeros_like(seg)
        hands_mask[seg[..., 2] == 31] = 255.0
        hands_mask[seg[..., 2] == 42] = 255.0

        arms_mask = np.zeros_like(seg)
        arms_mask[seg[..., 2] == 159] = 255.0
        arms_mask[seg[..., 2] == 170] = 255.0
        arms_mask[seg[..., 2] == 180] = 255.0
        arms_mask[seg[..., 2] == 191] = 255.0
        arms_mask[seg[..., 2] == 201] = 255.0
        arms_mask[seg[..., 2] == 212] = 255.0
        arms_mask[seg[..., 2] == 223] = 255.0
        arms_mask[seg[..., 2] == 233] = 255.0

        seg2 = np.zeros((seg.shape[0], seg.shape[1]), dtype=np.float32)
        seg2[seg[..., 2] == 31] = 1  # hands
        seg2[seg[..., 2] == 42] = 1
        seg2[seg[..., 2] == 159] = 2  # arms
        seg2[seg[..., 2] == 170] = 2
        seg2[seg[..., 2] == 180] = 2
        seg2[seg[..., 2] == 191] = 2
        seg2[seg[..., 2] == 201] = 2
        seg2[seg[..., 2] == 212] = 2
        seg2[seg[..., 2] == 223] = 2
        seg2[seg[..., 2] == 233] = 2
        seg2[seg[..., 2] == 244] = 3  # head
        seg2[seg[..., 2] == 255] = 3
        seg2[seg[..., 2] == 0] = 4  # background
        # seg2[..., 0] = seg[..., 2]
        # seg2[..., 1] = seg[..., 2]
        # seg2[..., 2] = seg[..., 2]
        # seg2 = seg2 / 255.0

        # # undistort image
        # if frame_name in self.cameras and "distortions" in self.cameras[frame_name]:
        #     K = self.cameras[frame_name]["intrinsics"]
        #     D = self.cameras[frame_name]["distortions"]
        #     orig_img = cv2.undistort(orig_img, K, D)
        #     alpha_mask = cv2.undistort(alpha_mask, K, D)

        alpha_mask = alpha_mask / 255.0
        hands_mask = hands_mask / 255.0
        arms_mask = arms_mask / 255.0
        img = alpha_mask * orig_img + (1.0 - alpha_mask) * bg_color[None, None, :]
        if cfg.resize_img_scale != 1.0:
            img = cv2.resize(
                img,
                None,
                fx=cfg.resize_img_scale,
                fy=cfg.resize_img_scale,
                interpolation=cv2.INTER_LANCZOS4,
            )
            alpha_mask = cv2.resize(
                alpha_mask,
                None,
                fx=cfg.resize_img_scale,
                fy=cfg.resize_img_scale,
                interpolation=cv2.INTER_LINEAR,
            )
            orig_img = cv2.resize(
                orig_img,
                None,
                fx=cfg.resize_img_scale,
                fy=cfg.resize_img_scale,
                interpolation=cv2.INTER_LANCZOS4,
            )
            hands_mask = cv2.resize(
                hands_mask,
                None,
                fx=cfg.resize_img_scale,
                fy=cfg.resize_img_scale,
                interpolation=cv2.INTER_LINEAR,
            )
            arms_mask = cv2.resize(
                arms_mask,
                None,
                fx=cfg.resize_img_scale,
                fy=cfg.resize_img_scale,
                interpolation=cv2.INTER_LINEAR,
            )
            seg2 = cv2.resize(
                seg2,
                None,
                fx=cfg.resize_img_scale,
                fy=cfg.resize_img_scale,
                interpolation=cv2.INTER_NEAREST,
            )

        return img, alpha_mask, orig_img, hands_mask, arms_mask, seg2

    def sample_patch_rays(
        self,
        img,
        seg,
        H,
        W,
        subject_mask,
        hands_mask,
        arms_mask,
        bbox_mask,
        ray_mask,
        rays_o,
        rays_d,
        ray_img,
        ray_seg,
        near,
        far,
        sample_hand_ratio=0.2,
    ):
        select_inds, patch_info, patch_div_indices = self.get_patch_ray_indices(
            N_patch=cfg.patch.N_patches,
            ray_mask=ray_mask,
            subject_mask=subject_mask,
            hands_mask=hands_mask,
            arms_mask=arms_mask,
            bbox_mask=bbox_mask,
            patch_size=cfg.patch.size,
            H=H,
            W=W,
            sample_hand_ratio=sample_hand_ratio,
        )

        rays_o, rays_d, ray_img, ray_seg, near, far = self.select_rays(
            select_inds, rays_o, rays_d, ray_img, ray_seg, near, far
        )

        targets = []
        targets_seg = []
        for i in range(cfg.patch.N_patches):
            x_min, y_min = patch_info["xy_min"][i]
            x_max, y_max = patch_info["xy_max"][i]
            targets.append(img[y_min:y_max, x_min:x_max])
            targets_seg.append(seg[y_min:y_max, x_min:x_max])
        target_patches = np.stack(targets, axis=0)  # (N_patches, P, P, 3)
        target_patches_seg = np.stack(targets_seg, axis=0)

        patch_masks = patch_info["mask"]  # boolean array (N_patches, P, P)

        return (
            rays_o,
            rays_d,
            ray_img,
            ray_seg,
            near,
            far,
            target_patches,
            target_patches_seg,
            patch_masks,
            patch_div_indices,
        )

    @staticmethod
    def rotate_bbox(bbox, rmtx):
        min_x, min_y, min_z = bbox["min_xyz"]
        max_x, max_y, max_z = bbox["max_xyz"]

        bbox_pts = np.array(
            [
                [min_x, min_y, min_z],
                [min_x, min_y, max_z],
                [min_x, max_y, min_z],
                [min_x, max_y, max_z],
                [max_x, min_y, min_z],
                [max_x, min_y, max_z],
                [max_x, max_y, min_z],
                [max_x, max_y, max_z],
            ]
        )

        rotated_bbox_pts = bbox_pts.dot(rmtx)
        rotated_bbox = {
            "min_xyz": np.min(rotated_bbox_pts, axis=0),
            "max_xyz": np.max(rotated_bbox_pts, axis=0),
        }

        return rotated_bbox

    def __len__(self):
        if self.freeview:
            return self.total_frames_freeview
        else:
            return len(self.frames)

    def __getitem__(self, idx):
        if self.freeview:
            cam_idx = idx
            idx = self.frame_idx_freeview

        frame_name = self.frames[idx]
        results = {"frame_name": frame_name}

        if self.bgcolor is None:
            bgcolor = (np.random.rand(3) * 255.0).astype("float32")
        else:
            bgcolor = np.array(self.bgcolor, dtype="float32")

        # if self.ray_shoot_mode == "image":
        cfg.resize_img_scale = 0.5
        sample_hand_ratio = cfg.patch.sample_hand_ratio
        # if self.ray_shoot_mode == "patch":
        #     cfg.resize_img_scale = 1.0
        # if np.random.rand(1)[0] < cfg.patch.sample_hand_ratio:
        #     cfg.resize_img_scale = 4.0
        #     sample_hand_ratio = 1.0

        img, alpha, orig_img, hands_mask, arms_mask, seg2 = self.load_image(
            idx, bgcolor
        )
        img = (img / 255.0).astype("float32")

        results.update(
            {
                "img": orig_img,
                "alpha": alpha,
                "hands_mask": hands_mask,
                "arms_mask": arms_mask,
                "seg2": seg2,
            }
        )

        H, W = img.shape[0:2]

        dst_skel_info = self.query_dst_skeleton(idx)
        dst_bbox = dst_skel_info["bbox"]
        dst_poses = dst_skel_info["poses"]
        dst_tpose_joints = dst_skel_info["tpose_joints"]
        # dst_poses_hands = dst_skel_info["poses_hands"]
        # dst_tpose_joints_hands = dst_skel_info["tpose_joints_hands"]

        # if True:
        #     # T-pose
        #     dst_bbox = self.canonical_bbox.copy()
        #     dst_poses = np.zeros_like(dst_poses)
        #     dst_tpose_joints = self.canonical_joints.copy()
        #     # rotate body
        #     angle = 2 * np.pi / 100 * cam_idx
        #     add_rmtx = cv2.Rodrigues(np.array([0, -angle, 0], dtype='float32'))[0]
        #     root_rmtx = cv2.Rodrigues(dst_poses[:3])[0]
        #     new_root_rmtx = add_rmtx@root_rmtx
        #     dst_poses[:3] = cv2.Rodrigues(new_root_rmtx)[0][:, 0]
        #     # rotate boundinig box
        #     dst_bbox = self.rotate_bbox(dst_bbox, add_rmtx)

        if self.freeview:
            K, E = self.get_freeview_camera(
                frame_idx=idx,
                freeview_idx=cam_idx,
                total_frames=self.total_frames_freeview,
                trans=dst_skel_info["Th"],
            )
        else:
            K = self.cam_intrinsics[idx][:3, :3].copy()
            K[:2] *= cfg.resize_img_scale
            E = self.cam_extrinsics[idx]

        E = apply_global_tfm_to_camera(
            E=E, Rh=dst_skel_info["Rh"], Th=dst_skel_info["Th"]
        )
        R = E[:3, :3]
        T = E[:3, 3]

        rays_o, rays_d = get_rays_from_KRT(H, W, K, R, T)
        ray_img = img.reshape(-1, 3)
        ray_seg = seg2.reshape(-1)  # , 3)
        rays_o = rays_o.reshape(-1, 3)  # (H, W, 3) --> (N_rays, 3)
        rays_d = rays_d.reshape(-1, 3)

        # (selected N_samples, ), (selected N_samples, ), (N_samples, )
        near, far, ray_mask = rays_intersect_3d_bbox(dst_bbox, rays_o, rays_d)
        rays_o = rays_o[ray_mask]
        rays_d = rays_d[ray_mask]
        ray_img = ray_img[ray_mask]
        ray_seg = ray_seg[ray_mask]

        near = near[:, None].astype("float32")
        far = far[:, None].astype("float32")

        if self.ray_shoot_mode == "image":
            pass
        elif self.ray_shoot_mode == "patch":
            (
                rays_o,
                rays_d,
                ray_img,
                ray_seg,
                near,
                far,
                target_patches,
                target_patches_seg,
                patch_masks,
                patch_div_indices,
            ) = self.sample_patch_rays(
                img=img,
                seg=seg2,
                H=H,
                W=W,
                subject_mask=alpha[:, :, 0] > 0.0,
                hands_mask=hands_mask[:, :, 0] > 0.0,
                arms_mask=arms_mask[:, :, 0] > 0.0,
                bbox_mask=ray_mask.reshape(H, W),
                ray_mask=ray_mask,
                rays_o=rays_o,
                rays_d=rays_d,
                ray_img=ray_img,
                ray_seg=ray_seg,
                near=near,
                far=far,
                sample_hand_ratio=sample_hand_ratio,
            )
        else:
            assert False, f"Invalid Ray Shoot Mode: {self.ray_shoot_mode}"

        batch_rays = np.stack([rays_o, rays_d], axis=0)

        results.update(
            {
                "img_width": W,
                "img_height": H,
                "ray_mask": ray_mask,
                "rays": batch_rays,
                "near": near,
                "far": far,
                "bgcolor": bgcolor,
            }
        )

        if self.ray_shoot_mode == "patch":
            results.update(
                {
                    "patch_div_indices": patch_div_indices,
                    "patch_masks": patch_masks,
                    "target_patches": target_patches,
                    "target_patches_seg": target_patches_seg,
                }
            )

        # if self.split == "test":
        results["target_rgbs"] = ray_img
        results["target_seg"] = ray_seg

        dst_Rs, dst_Ts = body_pose_to_body_RTs(dst_poses, dst_tpose_joints)
        cnl_gtfms = get_canonical_global_tfms(self.canonical_joints)
        # dst_Rs_hands, dst_Ts_hands = body_pose_to_body_RTs(
        #     dst_poses_hands, dst_tpose_joints_hands
        # )
        # cnl_gtfms_hands = get_canonical_global_tfms(self.canonical_joints_hands)
        results.update(
            {
                "dst_Rs": dst_Rs,
                "dst_Ts": dst_Ts,
                "cnl_gtfms": cnl_gtfms,
                # "dst_Rs_hands": dst_Rs_hands,
                # "dst_Ts_hands": dst_Ts_hands,
                # "cnl_gtfms_hands": cnl_gtfms_hands,
            }
        )
        results.update(
            {
                "poses": dst_poses,
                "tpose_joints": dst_tpose_joints,
                # "poses_hands": dst_poses_hands,
                # "tpose_joints_hands": dst_tpose_joints_hands,
            }
        )

        results["motion_weights_priors"] = self.motion_weights_priors.copy()

        # get the bounding box of canonical volume
        min_xyz = self.canonical_bbox["min_xyz"].astype("float32")
        max_xyz = self.canonical_bbox["max_xyz"].astype("float32")
        results.update(
            {
                "cnl_bbox_min_xyz": min_xyz,
                "cnl_bbox_max_xyz": max_xyz,
                "cnl_bbox_scale_xyz": 2.0 / (max_xyz - min_xyz),
            }
        )
        assert np.all(results["cnl_bbox_scale_xyz"] >= 0)

        # 1. ignore global orientation
        # 2. add a small value to avoid all zeros
        dst_posevec_69 = dst_poses[3:] + 1e-2
        results.update(
            {
                "dst_posevec": dst_posevec_69,
                "dst_posevec_hands": self.poses_hands[idx],
                "dst_posevec_face": self.expressions[idx],
            }
        )

        return results


class MultiHumanNeRFDataset(Dataset):
    """Multiple identities"""

    def __init__(
        self,
        args,
        bgcolor=None,
        ray_shoot_mode="image",
        test_poses=None,
        test=False,
        freeview=False,
        frame_idx_freeview=0,
        total_frames_freeview=100,
    ):
        self.identities = [
            "1149_13",
            # "1197_03",
            # "1213_01",
            # "1217_10",
            # "1219_04",
            # "1223_09",
            # "1276_14",
            # "1281_13",
            # "1322_09",
            # "1335_03",
            # "392",
            # "387",
        ]
        parent_data_dir = args.data
        self.datasets = {}
        self.all_frames = []
        self.freeview = freeview
        self.frame_idx_freeview = frame_idx_freeview
        self.total_frames_freeview = total_frames_freeview
        for _id in self.identities:
            if test and args.identity is not None and _id != args.identity:
                continue
            args.data = os.path.join(parent_data_dir, _id)
            self.datasets[_id] = HumanNeRFDataset(
                args,
                bgcolor=bgcolor,
                ray_shoot_mode=ray_shoot_mode,
                test=test,
                test_poses=test_poses,
                freeview=freeview,
                frame_idx_freeview=frame_idx_freeview,
                total_frames_freeview=total_frames_freeview,
            )
            self.all_frames += self.datasets[_id].frames
            print(_id, len(self.datasets[_id].frames))
        args.data = parent_data_dir
        print(f" -- Total Frames: {len(self.all_frames)}")

    def __len__(self):
        # return np.sum([len(self.datasets[_id].frames) for _id in self.identities])
        if self.freeview:
            return self.total_frames_freeview
        else:
            return len(self.all_frames)

    def __getitem__(self, idx):
        # identity = np.random.choice(self.identities)
        frame_name = self.all_frames[idx]
        identity = frame_name.split("/")[-3]
        frame_idx = int(
            frame_name.split("/")[-1][:-4].replace("frame_", "")
        )  # - 400  # - 330 # - 560
        results = self.datasets[identity].__getitem__(frame_idx)
        results["identity"] = identity
        return results
