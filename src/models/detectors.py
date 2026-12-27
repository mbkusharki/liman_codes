import torch, torchvision

def load_faster_rcnn(score_thresh=0.35):
    m = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    m.eval(); [p.requires_grad_(False) for p in m.parameters()]
    m.score_thresh = score_thresh
    return m

def load_mask_rcnn(score_thresh=0.35):
    m = torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT")
    m.eval(); [p.requires_grad_(False) for p in m.parameters()]
    m.score_thresh = score_thresh
    return m

def load_retinanet(score_thresh=0.35):
    m = torchvision.models.detection.retinanet_resnet50_fpn(weights="DEFAULT")
    m.eval(); [p.requires_grad_(False) for p in m.parameters()]
    m.score_thresh = score_thresh
    return m