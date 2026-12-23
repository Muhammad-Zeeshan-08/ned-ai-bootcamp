"""AI Prediction Studio: integrate the Week 4 CNN and character autocomplete checkpoints."""
from pathlib import Path
import html
import torch
from torch import nn
import streamlit as st
from PIL import Image
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[3]
VISION_PATH = ROOT / "week4/chapter-03-cnns/mini-project/artifacts/resnet18_cifar10_best.pt"
TEXT_PATH = ROOT / "week4/chapter-04-transformers-and-autocomplete/mini-project/artifacts/tiny_char_model.pt"
CLASS_NAMES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]
CORPUS = [
    "machine learning helps people solve problems",
    "i am interested in machine learning",
    "machine vision recognises objects in images",
    "students build useful software with python",
    "neural networks learn patterns from examples",
    "attention helps a model use earlier context",
    "autocomplete predicts what may come next",
    "write code test ideas and improve the model",
    "deep learning models learn useful representations",
    "a small model can still teach a big idea",
    "practice makes difficult concepts easier to understand",
]
TEXT = "\n".join(CORPUS).lower() + "\n"
CHARS = sorted(set(TEXT))
STOI = {c: i for i, c in enumerate(CHARS)}
ITOS = {i: c for c, i in STOI.items()}

def make_vision_model():
    """Create the same ResNet18 architecture used by the Chapter 3 trainer."""
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model

class TinyCharModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(CHARS),24)
        self.rnn = nn.GRU(24,48,batch_first=True)
        self.head = nn.Linear(48,len(CHARS))
    def forward(self,x):
        output,_ = self.rnn(self.emb(x))
        return self.head(output[:,-1])

@st.cache_resource
def load_vision():
    if not VISION_PATH.exists(): return None
    checkpoint = torch.load(VISION_PATH, map_location="cpu", weights_only=True)
    model = make_vision_model()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model

@st.cache_resource
def load_text():
    if not TEXT_PATH.exists(): return None
    checkpoint = torch.load(TEXT_PATH,map_location="cpu",weights_only=True)
    if checkpoint.get("chars") != CHARS: return None
    model = TinyCharModel()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model

def predict_image(image,model):
    # Use preprocessing from the same pretrained ResNet18 weight set as training.
    transform = ResNet18_Weights.DEFAULT.transforms()
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor)[0],dim=0)
    values,indices = probabilities.topk(3)
    return [(CLASS_NAMES[i],float(v)) for v,i in zip(values,indices)]

def complete_text(prefix,model,temperature=.8):
    if not prefix or model is None: return ""
    context=[STOI[c] for c in prefix.lower() if c in STOI]
    if not context: return ""
    generated=[]
    for _ in range(28):
        x=torch.tensor([context[-24:]],dtype=torch.long)
        with torch.no_grad():
            probabilities=torch.softmax(model(x)[0]/max(temperature,.05),dim=-1)
        next_id=int(torch.multinomial(probabilities,1).item())
        char=ITOS[next_id]
        if char=="\n": break
        generated.append(char); context.append(next_id)
    return "".join(generated)

st.set_page_config(page_title="AI Prediction Studio",page_icon="🧪",layout="wide")
st.title("AI Prediction Studio")
st.caption("Two independent learned models: one sees images; one suggests text continuations.")
vision_tab,text_tab,about_tab=st.tabs(["Image classifier · Chapter 3","Autocomplete · Chapter 4","Model notes"])

with vision_tab:
    st.subheader("CIFAR-10 image classifier")
    vision_model=load_vision()
    if vision_model is None:
        st.info("Train the Chapter 3 model first: python week4/chapter-03-cnns/train.py")
    upload=st.file_uploader("Upload an image",type=["png","jpg","jpeg"],key="vision-upload")
    if upload:
        image=Image.open(upload).convert("RGB")
        st.image(image,width=280)
        if vision_model is not None:
            predictions=predict_image(image,vision_model)
            st.metric("Top prediction",predictions[0][0],f"{predictions[0][1]:.1%} confidence")
            st.dataframe([{"class":name,"probability":f"{prob:.1%}"} for name,prob in predictions],hide_index=True)
    st.caption("The demo resizes uploads to 32×32 and applies the same normalization used in training.")

with text_tab:
    st.subheader("Next-character autocomplete")
    text_model=load_text()
    if text_model is None:
        st.info("Train the Chapter 4 model first: python week4/chapter-04-transformers-and-autocomplete/train.py")
    prefix=st.text_input("Start typing",key="text-prefix",placeholder="machine")
    temperature=st.slider("Sampling temperature",.2,1.5,.8,.1)
    suggestion=complete_text(prefix,text_model,temperature) if text_model else ""
    st.markdown("**Ghost-text preview**")
    st.markdown(
        f'<div style="font:1.35rem monospace;padding:14px;border:1px solid #8885;border-radius:9px;overflow-wrap:anywhere">'
        f'<span>{html.escape(prefix)}</span><span style="color:#999">{html.escape(suggestion)}</span></div>',
        unsafe_allow_html=True
    )
    c1,c2=st.columns(2)
    with c1:
        if st.button("Accept continuation",disabled=not bool(suggestion)):
            st.session_state["accepted_text"]=prefix+suggestion
    with c2:
        if st.button("Dismiss",disabled=not bool(suggestion)):
            st.session_state["accepted_text"]=""
    if st.session_state.get("accepted_text"):
        st.success("Accepted: "+st.session_state["accepted_text"])
    st.caption("This small character-level model is a teaching demo. It may produce awkward or repeated text.")

with about_tab:
    st.markdown("""
    **Vision model:** a small CNN trained on a capped CIFAR-10 subset.

    **Text model:** a small GRU trained to predict the next character from a short context.

    These models do not share weights or exchange data. The app demonstrates two inference experiences in one interface.

    **Limitations:** both datasets and training runs are small; predictions can be wrong. Do not use this demo for consequential decisions or private student data.
    """)
