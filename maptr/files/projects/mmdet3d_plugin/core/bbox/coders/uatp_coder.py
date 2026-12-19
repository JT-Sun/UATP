from mmdet.core.bbox import BaseBBoxCoder
from mmdet.core.bbox.builder import BBOX_CODERS

from .nms_free_coder import denormalize_2d_bbox, denormalize_2d_betas, denormalize_2d_pts

@BBOX_CODERS.register_module()
class MapTRUATPCoder(BaseBBoxCoder):
    """Decode dual-head MapTR predictions."""

    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=100,
                 score_threshold=None,
                 num_classes=10):
        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.post_center_range = post_center_range
        self.max_num = max_num
        self.score_threshold = score_threshold
        self.num_classes = num_classes

    def encode(self):
        pass

    def decode_single(self, cls_scores, cls_scores1, bbox_preds, pts_preds, pts_betas):
        """Decode dual-head MapTR predictions."""
        max_num = self.max_num

        scores = cls_scores.sigmoid()
        scores1 = cls_scores1.sigmoid()

        selected_scores, indexs = scores.view(-1).topk(max_num)
        selected_scores1 = scores1.view(-1)[indexs]
        labels = indexs % self.num_classes
        bbox_index = indexs // self.num_classes
        bbox_preds = bbox_preds[bbox_index]
        pts_preds = pts_preds[bbox_index]
        pts_betas = pts_betas[bbox_index]

        final_box_preds = denormalize_2d_bbox(bbox_preds, self.pc_range)
        final_pts_preds = denormalize_2d_pts(pts_preds, self.pc_range)
        final_pts_betas = denormalize_2d_betas(pts_betas, self.pc_range)

        final_scores = selected_scores
        final_scores1 = selected_scores1
        final_preds = labels

        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold
            tmp_score = self.score_threshold
            while thresh_mask.sum() == 0:
                tmp_score *= 0.9
                if tmp_score < 0.01:
                    thresh_mask = final_scores > -1
                    break
                thresh_mask = final_scores >= tmp_score

        if self.post_center_range is not None:
            post_center_range = scores.new_tensor(self.post_center_range)
            mask = (final_box_preds[..., :4] >=
                    post_center_range[:4]).all(1)
            mask &= (final_box_preds[..., :4] <=
                     post_center_range[4:]).all(1)

            if self.score_threshold:
                mask &= thresh_mask

            boxes3d = final_box_preds[mask]
            scores = final_scores[mask]
            scores1 = final_scores1[mask]
            pts = final_pts_preds[mask]
            betas = final_pts_betas[mask]
            labels = final_preds[mask]

            all_scores = cls_scores[bbox_index][mask]
            all_scores1 = cls_scores1[bbox_index][mask]
            predictions_dict = {
                'bboxes': boxes3d,
                'scores': scores,
                'scores1': scores1,
                'labels': labels,
                'pts': pts,
                'betas': betas,

                'all_scores': all_scores,
                'all_scores1': all_scores1
            }

        else:
            raise NotImplementedError(
                'Set post_center_range to decode UATP map predictions.')
        return predictions_dict

    def decode(self, preds_dicts):
        """Decode dual-head MapTR predictions."""
        all_cls_scores = preds_dicts['all_cls_scores'][-1]
        all_cls_scores1 = preds_dicts['all_cls_scores1'][-1]
        all_bbox_preds = preds_dicts['all_bbox_preds'][-1]
        all_pts_preds = preds_dicts['all_pts_preds'][-1]
        all_pts_betas = preds_dicts['all_pts_betas'][-1]
        batch_size = all_cls_scores.size()[0]
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(
                self.decode_single(all_cls_scores[i], all_cls_scores1[i], all_bbox_preds[i], all_pts_preds[i], all_pts_betas[i]))
        return predictions_list
