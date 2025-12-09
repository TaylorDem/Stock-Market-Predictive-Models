import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression 
from sklearn.metrics import mean_squared_error, r2_score, classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve
from sklearn.svm import SVC, SVR
from sklearn.ensemble import RandomForestClassifier
import yfinance as yf

def gather_data(ticker: str, start: str = "2010-01-01", end: str = "2020-01-01"):
    df = yf.download(ticker, start=start, end=end, auto_adjust=True)
    df.reset_index(inplace=True)
    return df


def prep_data(df: pd.DataFrame) -> pd.DataFrame:
    dataf = df.copy()
    # convert date to ordinal (or numeric).
    dataf["DateOrd"] = dataf["Date"].map(pd.Timestamp.toordinal)
    # add some columns for the close difference for 1 day and difference over 5 days.
    dataf["Return1"] = dataf["Close"].pct_change(1)
    dataf["Return5"] = dataf["Close"].pct_change(5)
    # moving averages as well if possible.
    dataf["MA5"] = dataf["Close"].rolling(window=5).mean()
    dataf["MA10"] = dataf["Close"].rolling(window=10).mean()
    # drop the null data.
    dataf = dataf.dropna()
    return dataf



"""
this ticker string determines which stock is being downloaded.
common ones:
AAPL  -Apple
MSFT  -Microsoft
TSLA  -Tesla
GOOGL -Google
AMZN  -Amazon
NVDA  -NVIDIA
"""

ticker = "AAPL"
rawData = gather_data(ticker, start="2010-01-01", end="2020-01-01")
print("\n\nRaw Data Imported...", end="\n")
print(rawData.head(), end="\n\n")
print(rawData.describe(), end="\n\n")
print(rawData.info(), end="\n\n")
cleanData = prep_data(rawData)
print("\nCleaned Data...", end="\n")
print(cleanData.head(), end="\n\n")
print(cleanData.describe(), end="\n\n")
print(cleanData.info(), end="\n\n")


#plot heatmap of the features correlation
plt.figure(figsize=(14,10))
plt.imshow(cleanData.corr(numeric_only=True), aspect='auto', cmap='Blues')
plt.title("Cleaned Data Correlation Heatmap")
plt.colorbar()
plt.xlabel("Features")
plt.xticks(range(len(cleanData.corr(numeric_only=True).columns)), cleanData.corr(numeric_only=True).columns, rotation=45, ha='right')
plt.ylabel("Row Index")
plt.yticks(range(len(cleanData.corr(numeric_only=True).columns)), cleanData.corr(numeric_only=True).columns)
plt.tight_layout()
plt.show()


features = ["DateOrd", "Open", "High", "Low", "Volume", "Return1", "Return5", "MA5", "MA10"]
x = cleanData[features].values
y = cleanData["Close"].values

#Linear Regression
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, shuffle=False)
linR = LinearRegression()
linR.fit(X_train, y_train)
linR_y_pred = linR.predict(X_test)
mse_linR = mean_squared_error(y_test, linR_y_pred)
r2_linR = r2_score(y_test, linR_y_pred)
print("\n\nLinear Regression\n\n")
print("Test MSE:", mse_linR)
print("Test R²:", r2_linR)
#plot the predictions
test_dates = cleanData["Date"].iloc[len(X_train):]
plt.figure(figsize=(10, 5))
plt.plot(test_dates, y_test, label="Actual")
plt.plot(test_dates, linR_y_pred, label="Predicted")
plt.title("Linear Regression: Predicted vs Actual")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.legend()
plt.show()


#SVR - Support Vector Regression
X_Scaler = StandardScaler()
Y_Scaler = StandardScaler()
X_scaled = X_Scaler.fit_transform(x)
Y_scaled = Y_Scaler.fit_transform(y.reshape(-1, 1)).ravel()
svr_X_train, svr_X_test, svr_y_train, svr_y_test = train_test_split(X_scaled, Y_scaled, test_size=0.2, random_state=42)
svr = SVR(kernel="rbf", C=1.0, epsilon=0.1)
svr.fit(svr_X_train, svr_y_train)
svr_y_pred_scaled = svr.predict(svr_X_test)
svr_y_pred = Y_Scaler.inverse_transform(svr_y_pred_scaled.reshape(-1, 1))
svr_y_true = Y_Scaler.inverse_transform(svr_y_test.reshape(-1, 1))
mse_svr = mean_squared_error(svr_y_true, svr_y_pred)
r2_svr = r2_score(svr_y_true, svr_y_pred)
print("\n\nSupport Vector Regression\n\n")
print("MSE:", mse_svr)
print("R2 Score:", r2_svr)
#plot the predictions
test_dates = cleanData["Date"].iloc[len(svr_X_train):]
plt.figure(figsize=(10, 5))
plt.plot(test_dates, svr_y_true, label="Actual")
plt.plot(test_dates, svr_y_pred, label="Predicted")
plt.title("Support Vector Regression: Predicted vs Actual")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.legend()
plt.show()


#add Increase/Decrease (1/0) values for classification models
cleanData["Increase"] = (cleanData["Close"]-cleanData["Open"]) > 0
x = cleanData[features].values
y = cleanData["Increase"].values
print("\n\nCounts of the increase(1) vs decrease(0): \n", cleanData['Increase'].value_counts())
#resplit
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, shuffle=False)
print("\n\nCounts of the increase(1) vs decrease(0) after the Training/Testing split: \n", pd.Series(y_train).value_counts())


#Logistic Regression
logR = LogisticRegression(max_iter=10000)
logR.fit(X_train, y_train)
logR_y_pred = logR.predict(X_test)
logR_y_prob = logR.predict_proba(X_test)[:,1]
auc_logR = roc_auc_score(y_test, logR_y_prob)
fpr_LogR, tpr_LogR, thresholds = roc_curve(y_test, logR_y_prob)
print("\n\nLogistic Regression\n\n")
print("AUC-ROC:", auc_logR)
print("Accuracy:", accuracy_score(y_test, logR_y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, logR_y_pred))
print("Classification Report:")
print(classification_report(y_test, logR_y_pred))


#SVM
svm = SVC(probability=True)
svm.fit(X_train, y_train)
svm_y_pred = svm.predict(X_test)
svm_y_prob = svm.predict_proba(X_test)[:, 1]
auc_svm = roc_auc_score(y_test, svm_y_prob)
fpr_svm, tpr_svm, thresholds = roc_curve(y_test, svm_y_prob)
print("\n\nSVM\n\n")
print("AUC-ROC:", auc_svm)
print("Accuracy:", accuracy_score(y_test, svm_y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, svm_y_pred))
print("Classification Report:")
print(classification_report(y_test, svm_y_pred))



#Random Forest
print("\nRandom Forest")
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
rf_y_pred = rf.predict(X_test)
rf_y_prob = rf.predict_proba(X_test)[:, 1]
auc_rf = roc_auc_score(y_test, rf_y_prob)
fpr_rf, tpr_rf, thresholds = roc_curve(y_test, rf_y_prob)
print("AUC-ROC:", auc_rf)
print("Accuracy:", accuracy_score(y_test, rf_y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, rf_y_pred))
print("Classification Report:")
print(classification_report(y_test, rf_y_pred))


#plot the ROC curves
plt.plot(fpr_LogR, tpr_LogR, label='Logistic Regression', color='skyblue')
plt.plot(fpr_svm, tpr_svm, label='SVM', color='green')
plt.plot(fpr_rf, tpr_rf, label='Random Forest', color='salmon')
plt.plot([0,1], [0,1], 'k--')  #line for visual
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()


#plot accuracy rating
accuracies = {'Logistic Regression': accuracy_score(y_test, logR_y_pred),
              'SVM': accuracy_score(y_test, svm_y_pred),
              'Random Forest': accuracy_score(y_test, rf_y_pred)
}
plt.bar(accuracies.keys(), accuracies.values(), color=['skyblue', 'lightgreen', 'salmon'])
plt.title("Classification Accuracies")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()