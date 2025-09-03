import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
import matplotlib.pyplot as plt
import time
import random
import pickle
from sklearn.metrics import roc_curve, auc,roc_auc_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import KFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier

df=pd.read_csv('/home/mytsl01807/Downloads/breast-cancer.csv')
print(df.head())
print(df.describe())

df.set_index(['id'],inplace=True)
df['diagnosis']=df['diagnosis'].map({'M':1,'B':0})
print(df.tail())

print(df.isnull().sum())
corr=df.corr()
print(corr)

x=df.iloc[:,df.columns!='diagnosis']
y=df.iloc[:,df.columns=='diagnosis']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=40)

y_test=y_test.values.ravel()
y_train=y_train.values.ravel()

modelfit=RandomForestClassifier(random_state=40)

# np.random.seed(40)
# start=time.time()

# param={'max_depth':[2,3,4,5],
#        'bootstrap':[True,False],
#        'max_features':['auto','sqrt','log2',None],
#        'criterion':['gini','entropy']}

# gridsearch=GridSearchCV(modelfit,cv=10,param_grid=param,n_jobs=3)

# gridsearch.fit(x_train,y_train)
# end=time.time()
# print("Best param \n",gridsearch.best_params_)
# print("Time taken \n",end-start)

print(modelfit.set_params(criterion='gini',max_depth= 4,max_features='sqrt'))

# modelfit.set_params(warm_start=True,oob_score=True)

# min_estimators=15
# max_estimators=1000

# error = {}

# for i in range(min_estimators,max_estimators + 1):
#        modelfit.set_params(n_estimators = i)
#        modelfit.fit(x_train,y_train)

#        oob_error=1-modelfit.oob_score_
#        error[i]=oob_error
       
# print("error of 600 trees \n",error[600])
# estimators=list(error.keys())
# errors=list(error.values())

# plt.figure(figsize=(10,6))
# plt.plot(estimators,errors,marker='o',linestyle='-',color='b')
# plt.show()

modelfit.set_params(n_estimators=600,bootstrap=True,warm_start=False,oob_score=False)
print(x_train.shape)
modelfit.fit(x_train,y_train)

print(x_test.shape)
pred_test = modelfit.predict(x_test)
print(pred_test.shape)

# print(pred_test)
# cm=confusion_matrix(pred_test,y_test)
# disp=ConfusionMatrixDisplay(confusion_matrix=cm)
# disp.plot()
# plt.show()

# Predict probabilities
y_prob = modelfit.predict_proba(x_test)
print(y_prob.shape)
y_prob_positive = y_prob[:,1]
print(y_prob_positive.shape)
print(x_test.shape)

# Check the class order
print(modelfit.classes_)  # Output: [0 1]


fpr,tpr,threshold=roc_curve(y_test,y_prob_positive)
auc = roc_auc_score(y_test, y_prob_positive)
plt.figure(figsize=(10, 6))
plt.plot(fpr, tpr, color='b', label='ROC Curve')
plt.plot([0, 1], [0, 1], color='r', linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()
print(f"The Area Under the Curve (AUC) is: {auc:.2f}")

def print_classification_report(predictions, alg_name):
       print(classification_report(predictions, y_test))

class_report=print_classification_report(pred_test,'Random Forest')

with open("modelfit.pkl","wb") as f:
	pickle.dump(modelfit,f)
