"""SuperPoint and LightGlue in native RGB and calibrated geometry coordinates."""

import torch
import torch.nn.functional as F
from lightglue import SuperPoint


def interior(valid):
    invalid = F.pad((~valid).float()[None, None], (1, 1, 1, 1), value=1)
    return F.max_pool2d(invalid, 3, stride=1)[0, 0] == 0


def supported(mask, uv):
    h, w = mask.shape
    lo, hi = uv.floor().long(), uv.ceil().long()
    x, y = lo.T
    xx, yy = hi.T
    inside = (x >= 0) & (y >= 0) & (xx < w) & (yy < h)
    x, xx = x.clamp(0, w - 1), xx.clamp(0, w - 1)
    y, yy = y.clamp(0, h - 1), yy.clamp(0, h - 1)
    return inside & mask[y, x] & mask[y, xx] & mask[yy, x] & mask[yy, xx]


class SparseFeatures:
    def __init__(self, device):
        self.model = (
            SuperPoint(
                max_num_keypoints=None, detection_threshold=0.0005, nms_radius=4, remove_borders=4
            )
            .eval()
            .to(device)
        )

    @torch.inference_mode()
    def extract(self, image, camera, valid=None):
        out = self.model.extract(image, resize=None)
        xy, desc, scores = [out[k][0] for k in ("keypoints", "descriptors", "keypoint_scores")]
        if valid is not None:
            keep = supported(interior(valid), xy)
            xy, desc, scores = xy[keep], desc[keep], scores[keep]
        if len(xy) > 2048:
            ix = scores.topk(2048).indices
            xy, desc, scores = xy[ix], desc[ix], scores[ix]
        size = xy.new_tensor(camera.size)
        xy = xy * (size / xy.new_tensor(image.shape[-2:][::-1]))
        return dict(
            keypoints=xy[None],
            descriptors=desc[None],
            keypoint_scores=scores[None],
            image_size=size[None],
        )
