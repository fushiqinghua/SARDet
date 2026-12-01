# Ultralytics YOLO 🚀, AGPL-3.0 license

import torch
import torch.nn.functional as F
import numpy as np
from copy import copy

from ultralytics.models.yolo.multimodal.val import MultiModalDetectionValidator
from ultralytics.data.multimodal.precision_contract import (
    apply_dataset_precision_contract,
    extract_batch_precision_contract,
)
from ultralytics.utils import LOGGER, colorstr


class MultiModalSemSegValidator(MultiModalDetectionValidator):
    """Validator for YOLOMM semantic segmentation with dense pixel-level metrics."""

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None):
        super().__init__(dataloader, save_dir, pbar=None, args=args, _callbacks=_callbacks)
        self.ignore_index = int(getattr(args, "ignore_index", 255))

    def init_metrics(self, model):
        nc = model.yaml["nc"]
        self.confusion_matrix = torch.zeros((nc, nc), dtype=torch.int64, device=self.device)
        self.names = model.names
        self.nc = nc
        self.seen = 0
        self.skipped_images = 0

    def preprocess(self, batch):
        batch["img"] = batch["img"].to(self.device, non_blocking=True)
        raw_dtype = batch["img"].dtype
        batch["img"] = apply_dataset_precision_contract(
            batch["img"].float(), extract_batch_precision_contract(batch), raw_dtype=raw_dtype
        )
        batch["sem_mask"] = batch["sem_mask"].to(self.device, non_blocking=True).long()
        batch["img"] = batch["img"].half() if self.args.half else batch["img"].float()
        return batch

    def postprocess(self, preds):
        if isinstance(preds, (tuple, list)):
            return preds[0]
        return preds

    def update_metrics(self, preds, batch):
        logits = preds if preds.ndim == 4 else preds[0]
        target = batch["sem_mask"]
        if tuple(logits.shape[-2:]) != tuple(target.shape[-2:]):
            logits = F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=False)

        pred_labels = logits.argmax(dim=1).long()

        valid = target != self.ignore_index
        if not valid.any():
            self.skipped_images += 1
            LOGGER.warning(f"SemSeg validator: image {batch.get('im_file', '?')} is all ignore, skipping.")
            return

        # Update confusion matrix
        for t, p in zip(target[valid].cpu(), pred_labels[valid].cpu()):
            t_c = t.item()
            p_c = p.item()
            if 0 <= t_c < self.nc and 0 <= p_c < self.nc:
                self.confusion_matrix[t_c, p_c] += 1

    def get_stats(self):
        conf = self.confusion_matrix.float()
        tp = conf.diag()
        pos_gt = conf.sum(1)
        pos_pred = conf.sum(0)
        union = pos_gt + pos_pred - tp

        valid_iou = union > 0
        valid_acc = pos_gt > 0

        iou = tp[valid_iou] / union[valid_iou].clamp_min(1)
        acc = tp[valid_acc] / pos_gt[valid_acc].clamp_min(1)
        dice = (2 * tp[valid_iou]) / (pos_gt[valid_iou] + pos_pred[valid_iou]).clamp_min(1)
        pixel_acc = tp.sum() / conf.sum().clamp_min(1)

        return {
            "metrics/mIoU": iou.mean().item() if iou.numel() > 0 else 0.0,
            "metrics/mAcc": acc.mean().item() if acc.numel() > 0 else 0.0,
            "metrics/pixel_acc": pixel_acc.item(),
            "metrics/mean_dice": dice.mean().item() if dice.numel() > 0 else 0.0,
        }

    def finalize_metrics(self, *args, **kwargs):
        pass

    def print_results(self):
        stats = self.get_stats()
        LOGGER.info(
            f"{colorstr('SemSeg metrics:')} "
            f"mIoU={stats['metrics/mIoU']:.4f}, "
            f"mAcc={stats['metrics/mAcc']:.4f}, "
            f"pixel_acc={stats['metrics/pixel_acc']:.4f}, "
            f"mean_dice={stats['metrics/mean_dice']:.4f}"
        )
        if self.skipped_images:
            LOGGER.info(f"SemSeg: {self.skipped_images} image(s) skipped (all ignore)")
