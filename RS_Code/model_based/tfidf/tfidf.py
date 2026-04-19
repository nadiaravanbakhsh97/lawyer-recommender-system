import pandas as pd
import re
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from hazm import *
from tqdm import tqdm
from parsivar import SpellCheck


df1 = pd.read_csv('final.csv', encoding='utf-8')

# Applicant Id
indexes = pd.RangeIndex(start=1, stop=len(df1)+1)
df1['applicant_id'] = indexes

# Scaling Labels
new_min = 1
new_max = 3
current_min = df1['comment_point'].min()
current_max = df1['comment_point'].max()

df1['comment_point_scaled'] = ((df1['comment_point'] - current_min) / (
    current_max - current_min)) * (new_max - new_min) + new_min



df2 = df1.copy()
df1.dropna(subset=['user_final'], inplace=True)
# tfidf
tfidf_vectorizer = TfidfVectorizer(max_features=800)
tfidf_matrix = tfidf_vectorizer.fit_transform(df1['user_final'])

final_list = []
for i in tfidf_matrix.toarray():
    final_list.append(list(i))

df1['tfidf_user_final'] = final_list

feature_names = tfidf_vectorizer.get_feature_names_out()

df_tfidf = pd.DataFrame(tfidf_matrix.toarray(), columns=feature_names)
df3 = pd.concat([df1, df_tfidf], axis=1)

df3.drop(['tfidf_user_final', 'applicant_id', 'user_id', 'lawyer_id', 'comment_point', 'comment_label', 'comment_final', 'lawyer_date_license', 'lawyer_survey_point_average', 'lawyer_survey_point_count', 'lawyer_specialty_title', 'lawyer_cooperations', 'lawyer_shahre_daftar', 'lawyer_grade', 'lawyer_university', 'lawyer_university_num', 'lawyer_shahre_daftar_fa', 'lawyer_Address', 'lawyer_cordinates', 'lawyer_Latitude', 'lawyer_longitude', 'lawyer_Experience', 'lawyer_Moshavereh_gheyr', 'lawyer_Parvandeh', 'lawyer_Moshavereh_h', 'lawyer_Uragh', 'lawyer_cooperations_num', 'lawyer_cooperations_num_decimal', 'lawyer_base', 'lawyer_pdate(lawyers.date_license)', 'user_type', 'user_IF(st.stitle is null,specialties2.title,st.stitle)',
         'user_name_city', 'user_description', 'user_type_lawyer', 'user_type_Moshaver', 'user_type_Moshaver_Vakil', 'user_type_Moshaver_gharardad', 'lawyer_title', 'user_type_Eslah_gharardad', 'user_type_Barresy_gharardad', 'user_type_dadkhast', 'user_type_ezharname', 'user_type_shekvaye', 'user_type_layehe', 'user_preprocess', 'user_normalized', 'user_stopwords_removed', 'user_formal_sentense', 'user_final', 'user_shahr', 'user_Address', 'user_cordinates', 'user_Latitude', 'user_longitude', 'lawyer_Experience_raw', 'user_created_at', 'comment_description', 'comment_created_at', 'comment_preprocess', 'comment_normalized', 'comment_final', 'comment_stopwords_removed', 'comment_formal_sentense','user_spellcheck','comment_spellcheck'], axis=1, inplace=True)

df3.to_csv('only_tfidf.csv', index=False)

merged_df = pd.merge(df2, df1, on=['user_id', 'lawyer_id', 'comment_point', 'comment_label', 'comment_final', 'lawyer_date_license', 'lawyer_survey_point_average', 'lawyer_survey_point_count', 'lawyer_specialty_title', 'lawyer_cooperations', 'lawyer_shahre_daftar', 'lawyer_grade', 'lawyer_university', 'lawyer_university_num', 'lawyer_shahre_daftar_fa', 'lawyer_Address', 'lawyer_cordinates', 'lawyer_Latitude', 'lawyer_longitude', 'lawyer_Experience', 'lawyer_Moshavereh_gheyr', 'lawyer_Parvandeh', 'lawyer_Moshavereh_h', 'lawyer_Uragh', 'lawyer_cooperations_num', 'lawyer_cooperations_num_decimal', 'lawyer_base', 'lawyer_pdate(lawyers.date_license)',
                                   'user_type', 'user_IF(st.stitle is null,specialties2.title,st.stitle)', 'user_name_city', 'user_description', 'user_type_lawyer', 'user_type_Moshaver', 'user_type_Moshaver_Vakil', 'user_type_Moshaver_gharardad', 'lawyer_title', 'user_type_Eslah_gharardad', 'user_type_Barresy_gharardad', 'user_type_dadkhast', 'user_type_ezharname', 'user_type_shekvaye', 'user_type_layehe', 'user_preprocess', 'user_normalized', 'user_stopwords_removed', 'user_formal_sentense', 'user_final', 'user_shahr', 'user_Address', 'user_cordinates', 'user_Latitude', 'user_longitude', 'lawyer_Experience_raw', 'user_created_at', 'comment_description', 'comment_created_at', 'comment_preprocess', 'comment_normalized', 'comment_final', 'comment_stopwords_removed', 'comment_formal_sentense', 'applicant_id', 'comment_point_scaled','user_spellcheck','comment_spellcheck'], how='left')

merged_df.to_csv('tfidf.csv', index=False)
# merged_df.drop(['tfidf_user_final', 'applicant_id',
#                'comment_point_scaled'], axis=1, inplace=True)
# merged_df.to_csv('final2.csv', index=False)
