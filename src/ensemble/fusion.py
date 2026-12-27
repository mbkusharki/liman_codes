import torch
from torchvision.ops import nms

def fuse_detections(det_frcnn, det_mrcnn, det_retina, iou_thresh=0.5, min_votes=2):
    all_boxes, all_scores, all_labels, all_src = [], [], [], []
    for src_name, dets in [("frcnn", det_frcnn), ("mrcnn", det_mrcnn), ("retina", det_retina)]:
        boxes = dets.get("boxes", torch.empty((0,4)))
        scores = dets.get("scores", torch.empty((0,)))
        labels = dets.get("labels", torch.empty((0,), dtype=torch.long))
        n = boxes.shape[0]
        all_boxes.append(boxes); all_scores.append(scores); all_labels.append(labels)
        src_id = {"frcnn":0,"mrcnn":1,"retina":2}[src_name]
        all_src.append(torch.full((n,), src_id, dtype=torch.long))

    if not all_boxes:
        return {"boxes": torch.empty((0,4)), "scores": torch.empty(0), "labels": torch.empty(0, dtype=torch.long), "votes": torch.empty(0, dtype=torch.long)}

    boxes = torch.cat(all_boxes, 0) if all_boxes else torch.empty((0,4))
    scores= torch.cat(all_scores,0) if all_scores else torch.empty(0)
    labels= torch.cat(all_labels,0) if all_labels else torch.empty(0, dtype=torch.long)
    srcs  = torch.cat(all_src,  0) if all_src   else torch.empty(0, dtype=torch.long)

    out_b, out_s, out_l, out_v = [], [], [], []
    for c in labels.unique():
        idx = torch.where(labels==c)[0]
        if idx.numel()==0: continue
        b, s = boxes[idx], scores[idx]
        keep = nms(b, s, iou_thresh)
        for k in keep:
            ref = b[k].unsqueeze(0)
            ious = box_iou(ref, b)[0]
            votes = srcs[idx][ious>=iou_thresh].unique().numel()
            if votes >= min_votes:
                out_b.append(b[k]); out_s.append(s[k]); out_l.append(c); out_v.append(torch.tensor(votes))
    if not out_b:
        return {"boxes": torch.empty((0,4)), "scores": torch.empty(0), "labels": torch.empty(0, dtype=torch.long), "votes": torch.empty(0, dtype=torch.long)}
    return {"boxes": torch.stack(out_b), "scores": torch.stack(out_s), "labels": torch.stack(out_l), "votes": torch.stack(out_v)}

def box_iou(boxes1, boxes2):
    area1 = (boxes1[:,2]-boxes1[:,0]).clamp(min=0) * (boxes1[:,3]-boxes1[:,1]).clamp(min=0)
    area2 = (boxes2[:,2]-boxes2[:,0]).clamp(min=0) * (boxes2[:,3]-boxes2[:,1]).clamp(min=0)
    lt = torch.max(boxes1[:,None,:2], boxes2[:,:2]); rb = torch.min(boxes1[:,None,2:], boxes2[:,2:])
    wh = (rb-lt).clamp(min=0); inter = wh[:,:,0]*wh[:,:,1]
    union = area1[:,None]+area2-inter
    return inter/union.clamp(min=1e-6)
