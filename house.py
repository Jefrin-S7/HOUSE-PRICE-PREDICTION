import pandas as pd
df=pd.read_csv('House Price Prediction Dataset.csv')

print(df.head())
print(df.shape)


print(df.isna().sum())

print("duplicate values")
print(df.duplicated().sum())

#preprocessing
from sklearn.preprocessing import LabelEncoder
lab=LabelEncoder()
df['Location']=lab.fit_transform(df['Location'])
df['Condition']=lab.fit_transform(df['Condition'])
df['Garage']=lab.fit_transform(df['Garage'])
print(df)

#feature seleection
cor=df.corr()
print("data corelation:",cor)

cor_label=cor["Price"].abs()
print("output corelatrrion:",cor_label)

c=0.002
selfea=cor_label[cor_label>c].index
print("data structure",selfea)

#slicing
df=df.loc[:,selfea]
print("slicing",df)

#data partition
x=df.drop(['Price'],axis=1)
print(x)

y=df['Price']
print(y)


from imblearn.over_sampling import SMOTE
s=SMOTE()
x,y=s.fit_resample(x,y)
print(y.value_counts())


from sklearn.model_selection import train_test_split
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=0)
print(xtrain.shape)
print(ytrain.shape)
print(xtest.shape)
print(ytest.shape)


# from sklearn.svm import SVC
# model=SVC()

from sklearn.ensemble import RandomForestRegressor
model=RandomForestRegressor(n_estimators=100)

model.fit(xtrain,ytrain)

ypred=model.predict(xtest)

from sklearn.metrics import accuracy_score,mean_absolute_percentage_error
print("accuracy:",accuracy_score(ytest,ypred))

print("mape:",mean_absolute_percentage_error(ytest,ypred))