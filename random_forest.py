import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix,classification_report

#create data
data={
    "income":[5,6,7,8,3,4,5,3,7,8],
    "creditscore":[720,650,710,640,780,690,701,720,689,697],
    "loanamount":[10,8,15,12,6,4,11,15,8,10],
    "employeement":["sal","self","emplyed","sal","self","emplyed","sal","self","emplyed","sal"],
    "loanstatus":["yes","no","yes","no","yes","no","yes","no","yes","no"]
}

#convert above dictionary to tble format using pandas
df=pd.DataFrame(data)
#print(df)

#convert the categorical data to numerical form using lableencoder
le=LabelEncoder()
le_target=LabelEncoder()
df['employeement']=le.fit_transform(df['employeement'])
df['loanstatus']=le_target.fit_transform(df['loanstatus'])

#print(df)

#split dataset as per the supervised learning
x=df[['income','creditscore','loanamount','employeement']]

#target column
y=df['loanstatus']

#printing input features and target column
#print(x)
#print(y)

#splitdataset a 4 folders for cross validation using train_test_split()
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.4)
print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)

#create rondom forest model using buildin class
model=RandomForestClassifier(n_estimators=100,criterion='gini')
model.fit(x_train,y_train)

#predict
y_pred=model.predict(x_test)

#print confusion matrix
print("Confusion matrix:\n",confusion_matrix(y_test,y_pred))
print("\nClassification Report:\n",classification_report(y_test,y_pred))