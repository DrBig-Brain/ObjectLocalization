import torch
import streamlit as st
import cv2
from model import CNN
from PIL import Image
from torchvision import transforms
import numpy as np

model = CNN()
model.load_state_dict(torch.load('model.pth',map_location=torch.device('cpu')))
model.eval()

st.title("Image Localization:")

img_file = st.file_uploader("upload image:",type=['jpg','jpeg','png'])

to_tensor = transforms.Compose([
    transforms.Resize((227,227)),
    transforms.ToTensor()
])

classes = ['cucumber','eggplant','mushroom']

if img_file is not None:
    image = Image.open(img_file).convert("RGB")
    st.image(image,caption='uploaded image')
    img_tensor = to_tensor(image).unsqueeze(0)
    with torch.no_grad():
        out = model(img_tensor)
        prob = torch.nn.functional.softmax(out[0],dim=1)
        class_pred = torch.argmax(prob)
        box = out[1][0]

    box = box.numpy()
    box = box.astype(int)
    
    xmin = box[0]
    xmax = box[1]
    ymin = box[2]
    ymax = box[3]

    st.write(f"xmin:{xmin},xmax:{xmax},ymin:{ymin},ymax:{ymax}")
    img_cv = img_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()  # (H,W,C)
    img_cv = (img_cv * 255).astype(np.uint8)  # scale to 0-255
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)  # OpenCV uses BGR

    cv2.rectangle(img_cv, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
    text = classes[class_pred.item()]
    text_x = xmin
    text_y = ymin-5
    cv2.putText(img_cv,text,(text_x,text_y),fontFace=cv2.FONT_HERSHEY_SIMPLEX,fontScale=0.7,color=(0,255,0),thickness=2)

    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)

    st.image(img_rgb, caption='Predicted Bounding Box')
    cv2.imshow('image',img_rgb)