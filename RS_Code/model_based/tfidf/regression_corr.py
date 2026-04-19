import numpy as np
import pandas as pd
import smogn
import matplotlib.pyplot as plt
import seaborn
import warnings

from random import shuffle
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Dense, LSTM, concatenate, Dropout
from keras.models import Sequential, Model
from keras.metrics import MeanAbsoluteError, MeanSquaredError, RootMeanSquaredError
from joblib import dump, load

warnings.filterwarnings('ignore')

df = pd.read_csv('TFIDF.csv', encoding='utf-8')
df.dropna(subset=['tfidf_user_final'], inplace=True)

columns_to_drop = ['lawyer_id', 'lawyer_base', 'lawyer_date_license', 'lawyer_pdate(lawyers.date_license)', 'lawyer_specialty_title', 'lawyer_cooperations', 'lawyer_shahre_daftar', 'lawyer_title', 'lawyer_university', 'lawyer_university_num', 'lawyer_shahre_daftar_fa', 'lawyer_Address', 'lawyer_cordinates', 'lawyer_longitude', 'lawyer_Experience', 'lawyer_Moshavereh_gheyr', 'lawyer_cooperations_num', 'lawyer_cooperations_num_decimal', 'user_id', 'user_type', 'user_name_city', 'user_IF(st.stitle is null,specialties2.title,st.stitle)', 'user_description', 'user_created_at', 'user_type_Moshaver', 'user_type_Moshaver_Vakil',
                   'user_type_Moshaver_gharardad', 'user_type_Eslah_gharardad', 'user_type_Barresy_gharardad', 'user_type_dadkhast', 'user_type_ezharname', 'user_type_shekvaye', 'user_type_layehe', 'user_preprocess', 'user_normalized', 'user_stopwords_removed', 'user_formal_sentense', 'user_final', 'user_Latitude', 'user_longitude', 'user_shahr', 'user_Address', 'user_cordinates', 'comment_point', 'comment_description', 'comment_created_at', 'comment_label', 'comment_preprocess', 'comment_normalized', 'comment_spellcheck', 'comment_stopwords_removed', 'comment_formal_sentense', 'comment_final', 'applicant_id', 'user_spellcheck']

df.drop(columns_to_drop, axis=1, inplace=True)
temp_size = 0

tfidf_matrix = (
    df['tfidf_user_final']
    .str.strip('[]')
    .str.split(',', expand=True)
    .astype(float)
)

tfidf_matrix.columns = tfidf_matrix.columns.astype(str)

df = pd.concat([df.drop('tfidf_user_final', axis=1), tfidf_matrix], axis=1)

columns = tfidf_matrix.shape[1]

columns = temp_size
new_df = smogn.smoter(
    data=df,
    y='comment_point_scaled'
)
seaborn.kdeplot(df['comment_point_scaled'], label="Original")
seaborn.kdeplot(new_df['comment_point_scaled'], label="Modified")
plt.title('Distribution of comment_point_scaled')
plt.xlabel('comment_point_scaled')
plt.ylabel('Density')
plt.legend()
plt.show()

train_num = []
train_description = []
train_labels = []

test_num = []
test_description = []
test_labels = []

new_df.drop('tfidf_user_final', axis=1, inplace=True)

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

num_rows = new_df.shape[0]
train_num_rows = int(num_rows*80/100)
i = 0

for index, row in new_df.iterrows():
    temp_arr = []
    for j in range(columns):
        temp_arr.append(row[str(j)])
    temp = [row['lawyer_survey_point_average'],
            row['lawyer_survey_point_count'],
            row['lawyer_grade'],
            row['lawyer_Latitude'],
            row['lawyer_Parvandeh'],
            row['lawyer_Moshavereh_h'],
            row['lawyer_Uragh'],
            row['lawyer_Experience_raw'],
            row['user_type_lawyer']]

    if i < train_num_rows:
        train_num.append(temp)
        train_description.append(temp_arr)
        train_labels.append(row['comment_point_scaled'])
    else:
        test_num.append(temp)
        test_description.append(temp_arr)
        test_labels.append(row['comment_point_scaled'])
    i = i+1

test_description = np.array(test_description)
train_description = np.array(train_description)

test_num = np.array(test_num)
train_num = np.array(train_num)

test_labels = np.array(test_labels)
train_labels = np.array(train_labels)


# Scaling
scaler = MinMaxScaler()
train_num = scaler.fit_transform(train_num).tolist()
test_num = scaler.transform(test_num).tolist()
print('Scaling Done')

# RandomForestRegressor
param_dist = {
    'n_estimators': [100, 200, 300],
    'max_depth': [5, 10, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

# RF Description
random_search = RandomizedSearchCV(estimator=RandomForestRegressor(verbose=1
), param_distributions=param_dist, n_iter=10, cv=10, random_state=42, scoring='neg_mean_squared_error')
random_search.fit(train_description, train_labels)
rf_1 = RandomForestRegressor(**random_search.best_params_, verbose=1)
rf_1.fit(train_description, train_labels)
dump(rf_1, '../models/tfidf/corr/description_rf_tfidf.joblib')

# RF Description Metrics
y_pred = rf_1.predict(test_description)

mse_rf_description = mean_squared_error(test_labels, y_pred)
rmse_rf_description = np.sqrt(mse_rf_description)
mae_rf_description = mean_absolute_error(test_labels, y_pred)

data_metrics = {'MSE_rf_description': [mse_rf_description],
                'RMSE_rf_description': [rmse_rf_description],
                'MAE_rf_description': [mae_rf_description]}
df_metrics = pd.DataFrame(data_metrics)
df_metrics.to_csv('metrics/corr/metrics_rf_description.csv', index=False)
print('RF Description Done')

# RF Numerical
random_search = RandomizedSearchCV(estimator=RandomForestRegressor(verbose=1
), param_distributions=param_dist, n_iter=10, cv=10, random_state=42, scoring='neg_mean_squared_error')
random_search.fit(train_num, train_labels)
rf_2 = RandomForestRegressor(**random_search.best_params_, verbose=1)
rf_2.fit(train_num, train_labels)
dump(rf_2, '../models/tfidf/corr/numerical_rf_tfidf.joblib')

# RF Numerical Metrics
y_pred = rf_2.predict(test_num)

mse_rf_num = mean_squared_error(test_labels, y_pred)
rmse_rf_num = np.sqrt(mse_rf_num)
mae_rf_num = mean_absolute_error(test_labels, y_pred)

data_metrics = {'MSE_rf_num': [mse_rf_num],
                'RMSE_rf_num': [rmse_rf_num],
                'MAE_rf_num': [mae_rf_num]}
df_metrics = pd.DataFrame(data_metrics)
df_metrics.to_csv('metrics/corr/metrics_rf_numerical.csv', index=False)
print('RF Numerical Done')

# Final RF
X_train_merged = np.column_stack(
    (rf_1.predict(train_description), rf_2.predict(train_num)))

random_search = RandomizedSearchCV(estimator=RandomForestRegressor(verbose=1
), param_distributions=param_dist, n_iter=10, cv=10, random_state=42, scoring='neg_mean_squared_error')
random_search.fit(X_train_merged, train_labels)
rf_3 = RandomForestRegressor(**random_search.best_params_, verbose=1)
rf_3.fit(X_train_merged, train_labels)
dump(rf_3, '../models/tfidf/corr/final_rf_tfidf.joblib')
print('Final RF Done')

# RF Metrics
X_test_merged = np.column_stack(
    (rf_1.predict(test_description), rf_2.predict(test_num)))
y_pred = rf_3.predict(X_test_merged)

mse_rf = mean_squared_error(test_labels, y_pred)
rmse_rf = np.sqrt(mse_rf)
mae_rf = mean_absolute_error(test_labels, y_pred)

data_metrics = {'MSE_rf': [mse_rf],
                'RMSE_rf': [rmse_rf],
                'MAE_rf': [mae_rf]}
df_metrics = pd.DataFrame(data_metrics)
df_metrics.to_csv('metrics/corr/metrics_final_rf.csv', index=False)


# SVR
param_dist = {
    'kernel': ['linear', 'rbf'],
    'C': [0.1, 1, 10, 100],
    'gamma': [0.1, 1, 10, 100]
}

# SVR Description
random_search = RandomizedSearchCV(estimator=SVR(verbose=True
                                                 ), param_distributions=param_dist, n_iter=10, cv=10, random_state=42, scoring='neg_mean_squared_error')
random_search.fit(train_description, train_labels)
svr_1 = SVR(**random_search.best_params_, verbose=True)
svr_1.fit(train_description, train_labels)
dump(svr_1, '../models/tfidf/corr/description_svr_tfidf.joblib')

# SVR Description Metrics
y_pred = svr_1.predict(test_description)

mse_svr_description = mean_squared_error(test_labels, y_pred)
rmse_svr_description = np.sqrt(mse_svr_description)
mae_svr_description = mean_absolute_error(test_labels, y_pred)

data_metrics = {'MSE_svr_description': [mse_svr_description],
                'RMSE_svr_description': [rmse_svr_description],
                'MAE_svr_description': [mae_svr_description]}
df_metrics = pd.DataFrame(data_metrics)
df_metrics.to_csv('metrics/corr/metrics_svr_description.csv', index=False)
print('SVR Description Done')

# SVR Numerical
random_search = RandomizedSearchCV(estimator=SVR(verbose=True), param_distributions=param_dist,
                                   n_iter=10, cv=10, random_state=42, scoring='neg_mean_squared_error')
random_search.fit(train_num, train_labels)
svr_2 = SVR(**random_search.best_params_, verbose=True)
svr_2.fit(train_num, train_labels)
dump(svr_2, '../models/tfidf/corr/numerical_svr_tfidf.joblib')

# SVR Numerical Metrics
y_pred = svr_2.predict(test_num)

mse_svr_num = mean_squared_error(test_labels, y_pred)
rmse_svr_num = np.sqrt(mse_svr_num)
mae_svr_num = mean_absolute_error(test_labels, y_pred)

data_metrics = {'MSE_svr_num': [mse_svr_num],
                'RMSE_svr_num': [rmse_svr_num],
                'MAE_svr_num': [mae_svr_num]}
df_metrics = pd.DataFrame(data_metrics)
df_metrics.to_csv('metrics/corr/metrics_svr_num.csv', index=False)
print('SVR Numerical Done')

# Final SVR
X_train_merged = np.column_stack(
    (svr_1.predict(train_description), svr_2.predict(train_num)))
random_search = RandomizedSearchCV(estimator=SVR(verbose=True), param_distributions=param_dist,
                                   n_iter=10, cv=10, random_state=42, scoring='neg_mean_squared_error')
random_search.fit(X_train_merged, train_labels)
svr_3 = SVR(**random_search.best_params_, verbose=True)
svr_3.fit(X_train_merged, train_labels)
dump(svr_3, '../models/tfidf/corr/final_svr_tfidf.joblib')
print('Final SVR Done')

X_test_merged = np.column_stack(
    (svr_1.predict(test_description), svr_2.predict(test_num)))
y_pred = svr_3.predict(X_test_merged)

# SVR Metrics
mse_svr = mean_squared_error(test_labels, y_pred)
rmse_svr = np.sqrt(mse_svr)
mae_svr = mean_absolute_error(test_labels, y_pred)

data_metrics = {'MSE_svr': [mse_svr],
                'RMSE_svr': [rmse_svr],
                'MAE_svr': [mae_svr]}
df_metrics = pd.DataFrame(data_metrics)
df_metrics.to_csv('metrics/corr/metrics_final_svr.csv', index=False)
print('SVR Metrics Done')

# FFN
test_num = np.array(test_num)
train_num = np.array(train_num)

input_shape1 = (train_description.shape[1],)
input_shape2 = (train_num.shape[1],)

# FNN Description
model_1 = Sequential()
model_1.add(Dense(64, input_shape=input_shape1, activation='relu'))
model_1.add(Dropout(0.2))
model_1.add(Dense(32, activation='relu'))
model_1.add(Dropout(0.2))
model_1.add(Dense(16, activation='relu'))

# FNN Numerical
model_2 = Sequential()
model_2.add(Dense(64, input_shape=input_shape2, activation='relu'))
model_2.add(Dropout(0.2))
model_2.add(Dense(32, activation='relu'))
model_2.add(Dropout(0.2))
model_2.add(Dense(16, activation='relu'))

# Final FNN MODEL
concatenated = concatenate([model_1.output, model_2.output])
model_3 = Dense(8, activation='relu')(concatenated)
model_3 = Dense(1, activation='sigmoid')(model_3)

model_4 = Model(inputs=[model_1.input, model_2.input], outputs=model_3)

print('FNN is Defined')

# FNN Metrics
metrics = [MeanAbsoluteError(name='mae'), MeanSquaredError(
    name='mse'), RootMeanSquaredError(name='rmse')]

model_4.compile(optimizer='adam', loss='mse', metrics=metrics)

history = model_4.fit([train_description, train_num],
                      train_labels, epochs=15, batch_size=32)
model_4.save('../models/tfidf/corr/FNN_tfidf.h5')

mae_FNN = history.history['mae'][-1]
mse_FNN = history.history['mse'][-1]
rmse_FNN = history.history['rmse'][-1]

data_metrics = {'MSE_FNN': [mse_FNN],
                'RMSE_FNN': [rmse_FNN],
                'MAE_FNN': [mae_FNN]}
df_metrics = pd.DataFrame(data_metrics)
df_metrics.to_csv('metrics/corr/metrics_FNN.csv', index=False)
print('FNN Metrics Done')

