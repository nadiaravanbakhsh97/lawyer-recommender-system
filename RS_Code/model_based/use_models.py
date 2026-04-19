from keras.models import load_model
from joblib import load

svr_tfidf = load('models/svr_tfidf.joblib')
rf_tfidf = load('models/rf_tfidf.joblib')
lstm_tfidf = load_model('models/lstm_tfidf.h5')

svr_bert = load('models/svr_bert.joblib')
rf_bert = load('models/rf_bert.joblib')
lstm_bert = load_model('models/lstm_bert.h5')
