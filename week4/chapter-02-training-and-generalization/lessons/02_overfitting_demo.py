"""A deep tree can memorise training examples."""
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
x,y=make_moons(n_samples=500,noise=.3,random_state=7)
xt,xv,yt,yv=train_test_split(x,y,test_size=.3,random_state=42)
for depth in [1,2,4,None]:
 m=DecisionTreeClassifier(max_depth=depth,random_state=42).fit(xt,yt)
 print(depth,round(accuracy_score(yt,m.predict(xt)),3),round(accuracy_score(yv,m.predict(xv)),3))
