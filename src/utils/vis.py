from PIL import ImageDraw
import numpy as np

def draw_boxes(img, boxes, labels=None, scores=None, class_names=None):
    # img is a PIL Image or numpy array. If numpy, convert to PIL.
    if not hasattr(img, "draw"):
        from PIL import Image
        if isinstance(img, np.ndarray):
             img = Image.fromarray(img)
    
    draw = ImageDraw.Draw(img)
    
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = map(int, b.tolist())
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
        
        if scores is not None:
            txt = f"{scores[i]:.2f}"
            # Draw text - using default font if no specific font requirement
            draw.text((x1, max(0, y1-10)), txt, fill=(0, 255, 0))
            
    return np.array(img)