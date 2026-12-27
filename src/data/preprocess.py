import torchvision.transforms as T
from PIL import Image

def img_to_tensor(img: Image.Image):
    return T.functional.pil_to_tensor(img).float()/255.0
    # return T.functional.pil_to_tensor(img).float()