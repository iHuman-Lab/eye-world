from collections import deque

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .eye_gaze_process import eye_gaze_to_density_image


def _normalize_min_max(x):
    return (x - torch.min(x)) / (torch.max(x) - torch.min(x))


class Resize:
    def __init__(self, config):
        if config.get("grey_scale", True):
            self.transform = transforms.Compose(
                [
                    transforms.Resize((config["size_x"], config["size_y"])),
                    transforms.Grayscale(num_output_channels=1),
                    transforms.ToTensor(),
                    transforms.Lambda(_normalize_min_max),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((config["size_x"], config["size_y"])),
                    transforms.ToTensor(),
                    transforms.Lambda(_normalize_min_max),
                ]
            )

    def reset(self):
        pass

    def __call__(self, sample):
        img, eye_gazes, action = sample

        # ✅ Handle different input types safely
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)  # numpy → PIL

        elif isinstance(img, torch.Tensor):
            # If it's already a tensor, make sure shape is (C, H, W)
            if img.ndim == 3 and img.shape[0] not in [1, 3]:
                # likely (H, W, C) → convert
                img = img.permute(2, 0, 1)

        # PIL images pass through untouched

        img = self.transform(img)

        return img, eye_gazes, action


"""    def __call__(self, sample):
        img, eye_gazes, action = sample
        img = self.transform(img)

        return img, eye_gazes, action"""


class Stack:
    def __init__(self, config):
        self.stack_len = config["stack_length"]
        self.stack = deque(maxlen=self.stack_len)
        self.config = config

    def reset(self):
        self.stack.clear()

    def __call__(self, sample):
        img, eye_gazes, action = sample
        if len(self.stack) < self.stack_len:
            while len(self.stack) < self.stack_len:
                self.stack.append(img)
        else:
            self.stack.append(img)
        stacked = torch.cat(list(self.stack), dim=0)
        if self.config.get("eye_density", False):
            gaze_out = eye_gaze_to_density_image(img.shape, eye_gazes, self.config)
        else:
            gaze_out = eye_gazes
            # gaze_out = eye_gazes[-1]

        return stacked, gaze_out


class StackWithLabels:
    """
    Stacks images, gaze, and actions in temporal order.

    Output ordering:
        [t-3, t-2, t-1, t]

    Therefore:
        stacked_action[-1] == action for newest frame t
    """

    def __init__(self, config):
        self.stack_len = config["stack_length"]
        self.config = config

        self.img_stack = deque(maxlen=self.stack_len)
        self.gaze_stack = deque(maxlen=self.stack_len)
        self.action_stack = deque(maxlen=self.stack_len)
        # Per-frame gaze density maps, cached so each frame's (expensive)
        # fixation detection + density map runs once, not stack_len times.
        self.density_stack = deque(maxlen=self.stack_len)

    def reset(self):
        self.img_stack.clear()
        self.gaze_stack.clear()
        self.action_stack.clear()
        self.density_stack.clear()

    def __call__(self, sample):
        img, eye_gaze, action = sample

        # -----------------------------------------------------
        # INITIAL STACK
        # -----------------------------------------------------
        # When the first frame arrives, duplicate it so that
        # the stack immediately has stack_len entries.
        #
        # Example:
        # [frame_0, frame_0, frame_0, frame_0]
        #
        # and:
        # [action_0, action_0, action_0, action_0]
        # -----------------------------------------------------

        use_density = self.config.get("eye_density", False)
        density = None
        if use_density:
            density = eye_gaze_to_density_image(img.shape, eye_gaze, self.config)

        if len(self.img_stack) < self.stack_len:
            while len(self.img_stack) < self.stack_len:
                self.img_stack.append(img)
                self.gaze_stack.append(eye_gaze)
                self.action_stack.append(action)
                self.density_stack.append(density)

        else:
            # IMPORTANT:
            # Everything gets appended in the SAME direction.
            #
            # deque(maxlen=N) automatically removes the
            # oldest item from the left.
            self.img_stack.append(img)
            self.gaze_stack.append(eye_gaze)
            self.action_stack.append(action)
            self.density_stack.append(density)

        # -----------------------------------------------------
        # IMAGE STACK
        # -----------------------------------------------------
        #
        # Temporal order:
        #
        # [oldest, ..., newest]
        #
        # For 4 RGB frames:
        #
        # 4 * 3 channels = 12 channels
        #
        # Result:
        # (12, H, W)
        # -----------------------------------------------------

        stacked_img = torch.cat(
            list(self.img_stack),
            dim=0,
        )

        # -----------------------------------------------------
        # ACTION STACK
        # -----------------------------------------------------
        #
        # Temporal order is now identical to image_stack:
        #
        # [action t-3,
        #  action t-2,
        #  action t-1,
        #  action t]
        #
        # Therefore:
        #
        # stacked_action[-1]
        #
        # is the action associated with the newest frame.
        # -----------------------------------------------------

        stacked_action = torch.tensor(
            list(self.action_stack),
            dtype=torch.long,
        )

        # -----------------------------------------------------
        # GAZE STACK
        # -----------------------------------------------------

        if self.config.get("eye_density", False):
            stacked_gaze = torch.cat(
                list(self.density_stack),
                dim=0,
            )

        else:
            stacked_gaze = torch.tensor(
                list(self.gaze_stack),
                dtype=torch.float32,
            )

        return (
            stacked_img,
            stacked_gaze,
            stacked_action,
        )


class ComposePreprocessor:
    def __init__(self, preprocessors):
        self.preprocessors = preprocessors

    def reset(self):
        for p in self.preprocessors:
            p.reset()

    def __call__(self, sample):
        for p in self.preprocessors:
            sample = p(sample)

        return sample
