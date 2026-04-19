Persian Lawyer Recommendation System

Overview
This project presents a recommender system designed for an online Persian legal consultation platform. The goal of the system is to recommend suitable lawyers to users based on the legal problems they describe in Persian text.

Users submit a request describing their legal issue, and the system analyzes both the textual description and structured request features to predict which lawyers are most suitable. The recommendation is generated using two different approaches: a model-based recommendation method and a similarity-based recommendation method.

The system combines Natural Language Processing (NLP), Machine Learning, Deep Learning, and optimization techniques to model user requests and predict lawyer ratings.

Dataset
The system is built using three main types of data:

• Lawyer information: profile attributes and lawyer identifiers
• User requests: structured request information and Persian textual descriptions of legal problems
• User ratings: ratings given by users to lawyers after handling requests

Each request contains a Persian textual description of the user’s legal issue along with structured attributes.

System Architecture
The recommendation system consists of two main approaches:
Model-Based Recommendation
Similarity-Based Recommendation
Both methods use the same preprocessed dataset but generate recommendations using different algorithms.

Persian Text Preprocessing
The legal problem descriptions written in Persian are first preprocessed. This step includes cleaning and normalization of the text before feature extraction.

Typical preprocessing steps include:

• Text normalization
• Removing stopwords
• Tokenization
• Cleaning noisy characters

The preprocessing pipeline is implemented in:
data_preprocessing/user_preprocessing.py
After preprocessing, the textual data is converted into numerical representations using two different methods:
TF‑IDF Representation and BERT Representation (A transformer-based BERT model is used to generate contextual embeddings for Persian legal texts.)
These vectorization methods are implemented in:
vectorization/tfidf_vectorization.py
vectorization/bert_vectorization.py
Both approaches are tested independently.

Feature Selection
To improve model performance and reduce dimensionality, feature selection techniques are applied. Three different methods are used:

• Recursive Feature Elimination (RFE)
• Sequential Feature Selection (SFS)
• Correlation-Based Feature Selection

These techniques help identify the most informative features for predicting lawyer ratings.

Model-Based Recommendation
In the model-based approach, machine learning models are trained to predict the rating that a user would give to a lawyer for a specific legal request.

Both textual and structured features are used as model inputs.

The following models are implemented:

• Random Forest Regressor
• Support Vector Regression (SVR)
• Feedforward Neural Network (FNN)
• Long Short-Term Memory Network (LSTM)

These models learn patterns between user requests, lawyer features, and historical ratings.

Model implementations can be found in:
model_based/random_forest_model.py
model_based/svr_model.py
model_based/fnn_model.py
model_based/lstm_model.py
The models are evaluated using common regression metrics such as:

• Mean Absolute Error (MAE)
• Mean Squared Error (MSE)
• Root Mean Squared Error (RMSE)

Similarity-Based Recommendation
The similarity-based recommender predicts the rating of a lawyer by analyzing past requests that are similar to the current request.
First, the similarity between the current request x and historical requests n is calculated using cosine similarity.

Two types of similarity are computed:

• Textual similarity between legal problem descriptions

• Numerical similarity between structured request features

The overall similarity between two requests is calculated as:

Sim(x,n) = w × Sim_text(x,n) + (1 − w) × Sim_numerical(x,n)

Where w represents the weight assigned to textual similarity.
The optimal value of the similarity weight w is determined using a Genetic Algorithm.
Each chromosome in the population represents a possible value of w, and the fitness of each chromosome is evaluated based on recommendation performance.
The genetic algorithm searches for the weight that produces the best prediction accuracy.

Implementation:
similarity_based/genetic_algorithm_weight.py

Rating Prediction
The predicted rating of lawyer k for request x is computed as:

Rate(x,k) = S(x,k) / M(x,k)

Where:

S(x,k) = Σ Sim(x,n) × Rate(n,k)

M(x,k) = Σ Sim(x,n)

This approach aggregates ratings from similar historical requests handled by the same lawyer.

Incorporating Sentiment from Textual Reviews
If users provide textual reviews, sentiment information is also incorporated into the rating prediction.

Implementation:

text
similarity_based/rating_prediction.py
Evaluation Strategy
Due to the relatively small size of the dataset, traditional train-test splitting may significantly reduce the available training data.

Therefore, evaluation is performed using a strategy where each request is predicted using all other requests as reference data. This ensures that the similarity set remains sufficiently large for reliable recommendations.

