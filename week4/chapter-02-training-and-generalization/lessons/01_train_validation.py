"""Use stratified validation data to estimate generalization."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
x,y=load_iris(return_X_y=True)
xt,xv,yt,yv=train_test_split(x,y,test_size=.2,random_state=42,stratify=y)
print("train",xt.shape,"validation",xv.shape)
