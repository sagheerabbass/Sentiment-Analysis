from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score,f1_score,recall_score


data=load_iris()
x=data.data 
y=data.target 


x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)


model=KNeighborsRegressor(n_neighbors=3)
model.fit(x_train,y_train)

y_pred=model.predict(x_test)
y_pred = (y_pred > 0.5).astype(int)

print("Mean Absolute Error:",mean_absolute_error(y_test,y_pred))
print('Mean Squared Error:',mean_squared_error(y_test,y_pred))
print('R2 Score:',r2_score(y_test,y_pred))
print('F1 Score:',f1_score(y_test,y_pred,average='weighted'))
print('Recall Score:',recall_score(y_test,y_pred,average='weighted'))