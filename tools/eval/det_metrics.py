import numpy as np
import torch

from UniMD3D.models.framework.heads.loss.iou_3d import RotatedIoU3DLoss

def average_precision(recalls, precisions, mode='area'):
    """Calculate average precision (for single or multiple scales).
    
    Args:
        recalls (np.ndarray): Recalls with shape (num_scales, num_dets) or (num_dets,).
        precisions (np.ndarray): Precisions with shape (num_scales, num_dets) or (num_dets,).
        mode (str): Mode for calculating average precision. 'area' calculates the area 
            under the precision-recall curve. '11points' calculates the average 
            precision of recalls at [0, 0.1, ..., 1]. Defaults to 'area'.
            
    Returns:
        np.ndarray: Calculated average precision for each scale.
    """
    if recalls.ndim == 1:
        recalls = recalls[np.newaxis, :]
        precisions = precisions[np.newaxis, :]

    assert recalls.shape == precisions.shape
    assert recalls.ndim == 2

    num_scales = recalls.shape[0]
    ap = np.zeros(num_scales, dtype=np.float32)
    if mode == 'area':
        zeros = np.zeros((num_scales, 1), dtype=recalls.dtype)
        ones = np.ones((num_scales, 1), dtype=recalls.dtype)
        mrec = np.hstack((zeros, recalls, ones))
        mpre = np.hstack((zeros, precisions, zeros))
        for i in range(mpre.shape[1] - 1, 0, -1):
            mpre[:, i - 1] = np.maximum(mpre[:, i - 1], mpre[:, i])
        for i in range(num_scales):
            ind = np.where(mrec[i, 1:] != mrec[i, :-1])[0]
            ap[i] = np.sum(
                (mrec[i, ind + 1] - mrec[i, ind]) * mpre[i, ind + 1])
    elif mode == '11points':
        for i in range(num_scales):
            for thr in np.arange(0, 1 + 1e-3, 0.1):
                precs = precisions[i, recalls[i, :] >= thr]
                prec = precs.max() if precs.size > 0 else 0
                ap[i] += prec
            ap /= 11
    else:
        raise ValueError('Unrecognized mode, only "area" and "11points" are supported')
    return ap

def bbox_overlaps_3d_axis_aligned(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """
    Computes axis-aligned 3D Intersection over Union (IoU) between two sets of boxes.
    
    This function utilizes a vectorized bounding box approach to quickly calculate overlap 
    volumes between two tensors of bounding boxes, assuming zero rotation (yaw = 0).
    
    Args:
        boxes_a (torch.Tensor): Tensor of shape (N, >=6) representing the first set of boxes.
            The first 6 columns must be (x, y, z, dx, dy, dz), where (x, y, z) is the center.
        boxes_b (torch.Tensor): Tensor of shape (M, >=6) representing the second set of boxes.
            The first 6 columns must be in the same format as `boxes_a`.
            
    Returns:
        torch.Tensor: A tensor of shape (N, M) containing the IoU values for each pairwise combination.
    """
    N = boxes_a.shape[0]
    M = boxes_b.shape[0]
    
    if N == 0 or M == 0:
        return torch.zeros((N, M), device=boxes_a.device)
    
    # Expand to (N, M, 6+)
    boxes_a = boxes_a.unsqueeze(1).expand(-1, M, -1)
    boxes_b = boxes_b.unsqueeze(0).expand(N, -1, -1)
    
    # Min/Max coordinates (AABB)
    a_min = boxes_a[..., :3] - boxes_a[..., 3:6] / 2
    a_max = boxes_a[..., :3] + boxes_a[..., 3:6] / 2
    
    b_min = boxes_b[..., :3] - boxes_b[..., 3:6] / 2
    b_max = boxes_b[..., :3] + boxes_b[..., 3:6] / 2
    
    inter_min = torch.maximum(a_min, b_min)
    inter_max = torch.minimum(a_max, b_max)
    
    inter_dims = torch.clamp(inter_max - inter_min, min=0)
    inter_vol = inter_dims[..., 0] * inter_dims[..., 1] * inter_dims[..., 2]
    
    vol_a = boxes_a[..., 3] * boxes_a[..., 4] * boxes_a[..., 5]
    vol_b = boxes_b[..., 3] * boxes_b[..., 4] * boxes_b[..., 5]
    
    union_vol = vol_a + vol_b - inter_vol
    
    iou = inter_vol / torch.clamp(union_vol, min=1e-8)
    return iou

def bbox_overlaps_3d_yaw_rotated(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """
    Computes rotated 3D Intersection over Union (IoU) between two sets of boxes.
    
    This function leverages the CUDA-accelerated RotatedIoU3DLoss backend to compute 
    accurate overlap volumes between 3D bounding boxes that include a yaw rotation angle.
    
    Args:
        boxes_a (torch.Tensor): Tensor of shape (N, 7) representing the first set of boxes.
            The columns must be (x, y, z, w, l, h, yaw).
        boxes_b (torch.Tensor): Tensor of shape (M, 7) representing the second set of boxes.
            The columns must be (x, y, z, w, l, h, yaw).
            
    Returns:
        torch.Tensor: A tensor of shape (N, M) containing the computed IoU values.
    """
    N = boxes_a.shape[0]
    M = boxes_b.shape[0]
    
    if N == 0 or M == 0:
        return torch.zeros((N, M), device=boxes_a.device)
    
    boxes_a_expanded = boxes_a.unsqueeze(1).expand(N, M, 7).reshape(-1, 7)
    boxes_b_expanded = boxes_b.unsqueeze(0).expand(N, M, 7).reshape(-1, 7)
    
    iou_flat = RotatedIoU3DLoss.diff_iou_rotated_3d(boxes_a_expanded, boxes_b_expanded)
    iou = iou_flat.reshape(N, M)
    return iou


def eval_det_cls_3d(pred, gt, iou_thr, iou_func, ap_mode='11points'):
    """
    Evaluates detection metrics (Precision, Recall, AP) for a single class across multiple images.
    
    This matches predictions to ground truth boxes by iterating over predictions arranged by 
    descending confidence score, marking True Positives (TP) and False Positives (FP) based 
    on the provided IoU thresholds.
    
    Args:
        pred (dict): Dictionary mapping `img_id` to a tuple `(boxes, scores)` for the predictions.
        gt (dict): Dictionary mapping `img_id` to `boxes` for the ground truth.
        iou_thr (list of float): List of Intersection over Union (IoU) thresholds for evaluation.
        iou_func (callable): Function responsible for computing the IoU matrix between `pred` and `gt` boxes.
        ap_mode (str): AP calculation mode ('11points' or 'area'). Defaults to '11points'.
            
    Returns:
        list of tuple: A list of tuples `(recall, precision, ap)` corresponding to each IoU threshold.
    """
    class_recs = {}
    npos = 0
    for img_id in gt.keys():
        bbox = gt[img_id]
        cur_gt_num = 0 if bbox is None else bbox.shape[0]
        det = [[False] * cur_gt_num for _ in iou_thr]
        npos += cur_gt_num
        class_recs[img_id] = {'bbox': bbox, 'det': det}

    for img_id in pred.keys():
        if img_id not in class_recs:
            class_recs[img_id] = {'bbox': None, 'det': [[] for _ in iou_thr]}

    image_ids = []
    confidence = []
    ious = []
    for img_id in pred.keys():
        pred_boxes, scores = pred[img_id]
        cur_num = 0 if pred_boxes is None else pred_boxes.shape[0]
        if cur_num == 0:
            continue
            
        gt_boxes = class_recs[img_id]['bbox']
        if gt_boxes is not None and gt_boxes.shape[0] > 0:
            with torch.no_grad():
                iou_matrix = iou_func(pred_boxes, gt_boxes).cpu().numpy()
        else:
            iou_matrix = np.zeros((cur_num, 0))
            
        for i in range(cur_num):
            image_ids.append(img_id)
            confidence.append(scores[i].item())
            ious.append(iou_matrix[i])

    confidence = np.array(confidence)
    if len(confidence) > 0:
        sorted_ind = np.argsort(-confidence)
        image_ids = [image_ids[x] for x in sorted_ind]
        ious = [ious[x] for x in sorted_ind]
        confidence = confidence[sorted_ind]

    nd = len(image_ids)
    tp_thr = [np.zeros(nd) for _ in iou_thr]
    fp_thr = [np.zeros(nd) for _ in iou_thr]
    
    for d in range(nd):
        img_id = image_ids[d]
        R = class_recs[img_id]
        iou_max = -np.inf
        BBGT = R['bbox']
        cur_iou = ious[d]

        jmax = -1
        if BBGT is not None and BBGT.shape[0] > 0:
            jmax = np.argmax(cur_iou)
            iou_max = cur_iou[jmax]

        for iou_idx, thresh in enumerate(iou_thr):
            if iou_max > thresh:
                if not R['det'][iou_idx][jmax]:
                    tp_thr[iou_idx][d] = 1.
                    R['det'][iou_idx][jmax] = 1
                else:
                    fp_thr[iou_idx][d] = 1.
            else:
                fp_thr[iou_idx][d] = 1.

    ret = []
    for iou_idx, thresh in enumerate(iou_thr):
        fp = np.cumsum(fp_thr[iou_idx])
        tp = np.cumsum(tp_thr[iou_idx])
        recall = tp / float(npos) if npos > 0 else np.zeros_like(tp)
        precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
        ap = average_precision(recall, precision, mode=ap_mode)[0]
        ret.append((recall, precision, ap))

    return ret

def print_table(table_data, logger=None):
    """
    Formats and prints tabular data in a standard ANSI table format, aligning columns.
    
    Args:
        table_data (list of list of str/float): The rows of the table to be printed.
        logger (Logger, optional): The logger to use for output. Prints to stdout if not provided.
    """
    if not table_data:
        return
    col_widths = [max(len(str(item)) for item in col) for col in zip(*table_data)]
    table_str = []
    for row_idx, row in enumerate(table_data):
        formatted_row = " | ".join(str(item).ljust(width) for item, width in zip(row, col_widths))
        table_str.append(f"| {formatted_row} |")
        if row_idx == 0 or row_idx == len(table_data) - 2:  # Header and footer separator
            separator = "-+-".join("-" * width for width in col_widths)
            table_str.append(f"+-{separator}-+")
    
    table_str_output = "\n".join(table_str)
    if logger is not None and hasattr(logger, 'info'):
        logger.info('\n' + table_str_output)
    else:
        print('\n' + table_str_output)


def compute_mAP_3d(gt_annos, dt_annos, metric, label2cat, iou_func, logger=None, ap_mode='11points', print_results=True):
    """
    Computes per-class and overall mean Average Precision (mAP) for a batch of 3D detection outputs.
    
    Collects predictions and ground truths across the evaluation dataset, computes overlaps using 
    the provided `iou_func`, and calculates precision, recall, and AP for varied IoU thresholds.
    Prints a formatted table summarizing the results if successful (and if print_results is True).
    
    Args:
        gt_annos (list of dict): Ground truth annotations for each evaluated scene. Required keys:
            - `gt_boxes_3d` (torch.Tensor): (M, K) bounding box tensor.
            - `gt_labels_3d` (torch.Tensor): (M,) labels tensor.
        dt_annos (list of dict): Detection outputs for each evaluated scene. Required keys:
            - `pred_boxes_3d` (torch.Tensor): (N, K) bounding box prediction tensor.
            - `pred_labels_3d` (torch.Tensor): (N,) prediction labels.
            - `pred_scores_3d` (torch.Tensor): (N,) prediction confidence scores.
        metric (list of float): List of IoU thresholds at which to evaluate AP (e.g., [0.25, 0.5]).
        label2cat (dict): Dictionary mapping integer class labels back to category string names.
        iou_func (callable): Function computing the pairwise overlap matrix.
        logger (Logger, optional): Logger to use for outputting the results table.
        ap_mode (str): Mode for calculating average precision ('11points' or 'area').
        
    Returns:
        dict: A dictionary mapping string metric identifiers (e.g., 'mAP_0.25', 'classA_AP_0.50') 
            to their corresponding calculated float values.
    """
    assert len(dt_annos) == len(gt_annos)
    pred = {}
    gt = {}
    
    for img_id in range(len(dt_annos)):
        det_anno = dt_annos[img_id]
        labels = det_anno.get('pred_labels_3d', torch.empty(0))
        boxes = det_anno.get('pred_boxes_3d', torch.empty((0, 7)))
        scores = det_anno.get('pred_scores_3d', torch.empty(0))
        
        for idx in range(len(labels)):
            label = int(labels[idx].item())
            box = boxes[idx:idx+1]
            score = scores[idx:idx+1]
            if label not in pred:
                pred[label] = {}
            if img_id not in pred[label]:
                pred[label][img_id] = ([], [])
            pred[label][img_id][0].append(box)
            pred[label][img_id][1].append(score)
            
        gt_anno = gt_annos[img_id]
        gt_boxes = gt_anno.get('gt_boxes_3d', torch.empty((0, 7)))
        gt_labels = gt_anno.get('gt_labels_3d', torch.empty(0))
        
        for idx in range(len(gt_labels)):
            label = int(gt_labels[idx].item())
            box = gt_boxes[idx:idx+1]
            if label not in gt:
                gt[label] = {}
            if img_id not in gt[label]:
                gt[label][img_id] = []
            gt[label][img_id].append(box)
            
    # Concat lists
    for cls_id in pred.keys():
        for img_id in pred[cls_id].keys():
            b, s = pred[cls_id][img_id]
            pred[cls_id][img_id] = (torch.cat(b), torch.cat(s))
            
    for cls_id in gt.keys():
        for img_id in gt[cls_id].keys():
            gt[cls_id][img_id] = torch.cat(gt[cls_id][img_id])

    ret_values = {}
    for classname in gt.keys():
        if classname in pred:
            ret_values[classname] = eval_det_cls_3d(pred[classname], gt[classname], metric, iou_func, ap_mode)
            
    ap = [{} for _ in metric]
    rec = [{} for _ in metric]
    
    for label in gt.keys():
        for iou_idx, _ in enumerate(metric):
            if label in pred:
                recall, precision, cur_ap = ret_values[label][iou_idx]
                ap[iou_idx][label] = cur_ap
                rec[iou_idx][label] = recall
            else:
                ap[iou_idx][label] = 0.0
                rec[iou_idx][label] = np.zeros(1)

    ret_dict = {}
    header = ['classes']
    valid_classes = list(ap[0].keys())
    if len(valid_classes) > 0:
        table_columns = [[label2cat.get(label, str(label)) for label in valid_classes] + ['Overall']]
    else:
        table_columns = [['Overall']]
        
    for i, iou_thresh in enumerate(metric):
        header.append(f'AP_{iou_thresh:.2f}')
        header.append(f'AR_{iou_thresh:.2f}')
        rec_list = []
        for label in valid_classes:
            ret_dict[f'{label2cat.get(label, str(label))}_AP_{iou_thresh:.2f}'] = float(ap[i][label])
            
        mean_ap = float(np.mean(list(ap[i].values()))) if len(ap[i]) > 0 else 0.0
        ret_dict[f'mAP_{iou_thresh:.2f}'] = mean_ap

        if len(valid_classes) > 0:
            table_columns.append(list(map(float, list(ap[i].values()))) + [mean_ap])
        else:
            table_columns.append([mean_ap])
        table_columns[-1] = [f'{x:.4f}' for x in table_columns[-1]]

        for label in valid_classes:
            last_rec = float(rec[i][label][-1]) if len(rec[i][label]) > 0 else 0.0
            ret_dict[f'{label2cat.get(label, str(label))}_rec_{iou_thresh:.2f}'] = last_rec
            rec_list.append(last_rec)
            
        mean_ar = float(np.mean(rec_list)) if len(rec_list) > 0 else 0.0
        ret_dict[f'mAR_{iou_thresh:.2f}'] = mean_ar

        if len(valid_classes) > 0:
            table_columns.append(list(map(float, rec_list)) + [mean_ar])
        else:
            table_columns.append([mean_ar])
        table_columns[-1] = [f'{x:.4f}' for x in table_columns[-1]]

    table_data = [header] + list(zip(*table_columns))
    if print_results:
        print_table(table_data, logger)
            
    return ret_dict

def evaluate_map_3d_yaw_rotated(dt_annos, gt_annos, metric, label2cat, logger=None, ap_mode='11points', print_results=True):
    """
    Convenience wrapper to compute 3D Object Detection mAP for Yaw-Rotated bounding boxes
    where boxes possess 7 attributes (x, y, z, w, l, h, yaw).
    
    Args:
        dt_annos (list of dict): Evaluation detection outputs.
        gt_annos (list of dict): Ground truth box dictionaries.
        metric (list of float): IoU evaluation thresholds.
        label2cat (dict): Mapping from class IDs to semantic labels.
        logger (Logger, optional): Logger for metric outputs.
        ap_mode (str): AP calculation mode ('11points' or 'area'). Defaults to '11points'.
        
    Returns:
        dict: Collected evaluation metrics containing AP and AR results.
    """
    return compute_mAP_3d(gt_annos, dt_annos, metric, label2cat, bbox_overlaps_3d_yaw_rotated, logger, ap_mode, print_results)

def evaluate_map_3d_axis_aligned(dt_annos, gt_annos, metric, label2cat, logger=None, ap_mode='11points', print_results=True):
    """
    Convenience wrapper to compute 3D Object Detection mAP for Axis-Aligned bounding boxes
    where boxes possess at least 6 geometric attributes (x, y, z, dx, dy, dz).
    
    Args:
        dt_annos (list of dict): Evaluation detection outputs.
        gt_annos (list of dict): Ground truth box dictionaries.
        metric (list of float): IoU evaluation thresholds.
        label2cat (dict): Mapping from class IDs to semantic labels.
        logger (Logger, optional): Logger for metric outputs.
        ap_mode (str): AP calculation mode ('11points' or 'area'). Defaults to '11points'.
        
    Returns:
        dict: Collected evaluation metrics containing AP and AR results.
    """
    return compute_mAP_3d(gt_annos, dt_annos, metric, label2cat, bbox_overlaps_3d_axis_aligned, logger, ap_mode, print_results)
