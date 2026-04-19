import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from parsivar import SpellCheck
from hazm import *

data = pd.read_csv('files/users.csv', encoding='utf-8')

df = data.copy()
df = df.drop(0)


df.loc[df['type'] == 'attorney', 'type_lawyer'] = "1"
df.loc[df['type'] == 'consultation', 'type_Moshaver'] = "1"
df.loc[df['type'] == 'consultation_attorney', 'type_Moshaver_Vakil'] = "1"
df.loc[df['type'] == 'consultation_contract_regulation',
       'type_Moshaver_gharardad'] = "1"
df.loc[df['type'] == 'contract_regulation', 'type_Eslah_gharardad'] = "1"
df.loc[df['type'] == 'contract_review', 'type_Barresy_gharardad'] = "1"
df.loc[df['type'] == 'paper_complaint', 'type_dadkhast'] = "1"
df.loc[df['type'] == 'paper_declaration', 'type_ezharname'] = "1"
df.loc[df['type'] == 'paper_petition', 'type_shekvaye'] = "1"
df.loc[df['type'] == 'paper_plea', 'type_layehe'] = "1"
df = df.fillna(0)


# preprocessing
def _multiple_replace(mapping, text):
    pattern = "|".join(map(re.escape, mapping.keys()))
    return re.sub(pattern, lambda m: mapping[m.group()], str(text))


# find and replace all through mapping
def convert_ar_characters(input_str):
    mapping = {
        'ك': 'ک',
        'ى': 'ی',
        'ي': 'ی',
        'ئ': 'ی',
        'إ': 'ا',
        'أ': 'ا',
        'ة': 'ه',
        'ؤ': 'و'
    }
    return _multiple_replace(mapping, input_str)


def preprocess(text):
    text = convert_ar_characters(text)
    text = text.strip()
    text = re.sub(r'[\s]{2,}', ' ', text)
    text = re.sub(r'(\w)\1{2,}', r'\1', text)
    return (text)


tqdm.pandas()
df1['user_preprocess'] = df1['user_description'].progress_apply(preprocess)


# NORMALIZING
def text_normalizer(text):
    lemmatizer = Lemmatizer()
    text = lemmatizer.lemmatize(text)
    # normalizer = Normalizer()
    # text = normalizer.normalize(text)
    text = text.replace("‌", " ")
    return text


df1['user_normalized'] = df1['user_preprocess'].progress_apply(
    lambda x: text_normalizer(x))

# SPELL CHECK
spell_checker = SpellCheck()
res = []
for index, row in df1.iterrows():
    test = spell_checker.spell_corrector(str(row['user_normalized']))
    test = test.replace("‌", " ")
    res.append(test)
df1['user_spellcheck'] = res

# STOP WORDS 1
with open('stopwords_final.txt', 'r', encoding='utf-8') as f:
    stopwords = f.read().splitlines()

    df1['user_stopwords_removed'] = df1['user_spellcheck'].apply(lambda x: ' '.join(
        [word for word in x.split() if word not in (stopwords)]))
    df1['user_stopwords_removed'] = df1['user_stopwords_removed'].str.replace(
        '\\d+', '', regex=True)  # remove numbers
    df1['user_stopwords_removed'] = df1['user_stopwords_removed'].str.replace(
        '[a-zA-Z0-9_?,.^،؟!]|#|http\S+', '', regex=True)

# FORMAL
formal_lists = []
informal = InformalNormalizer()
for index, row in df1.iterrows():
    formal_text = informal.normalize(row['user_stopwords_removed'])
    formal_lists.append(formal_text)


def remove_wrong_formal(main_list):
    for li1 in main_list:
        for li2 in li1:
            for li3 in li2:
                if len(li3) < 2:
                    continue
                else:
                    del li3[1]

    return main_list


formal_without_wrong = remove_wrong_formal(formal_lists)


def nested_1(formal_without_wrong):
    formal_nested_1 = []
    for x in formal_without_wrong:
        if x != None and len(x):
            formal_nested_1.append(x[0])
        else:
            formal_nested_1.append('0')
    return formal_nested_1


formal_nested_1 = nested_1(formal_without_wrong)


def join_sents(main_list):
    temp_list_sentense = []
    for li1 in main_list:
        temp_list2 = []
        for li2 in li1:
            temp_list2.append(li2[0])
        temp_list_sentense.append(' '.join(temp_list2))
    return temp_list_sentense


df1['user_formal_sentense'] = join_sents(formal_nested_1)

# STOP WORDS 2
with open('stopwords_final.txt', 'r', encoding='utf-8') as f:
    stopwords = f.read().splitlines()
    df1['user_final'] = df1['user_formal_sentense'].apply(lambda x: ' '.join(
        [word for word in x.split() if word not in (stopwords)]))


replace_dict = {
    'خانومم': 'خانم', 'خانمم': 'خانم', 'خواهرم': 'خواهر',
    'برادرم': 'برادر', 'شوهرم': 'شوهر', 'پدرم': 'پدر',
    'مادرم': 'مادر', 'همسرم': 'همسر', 'پسرم': 'پسر',
    'دخترم': 'دختر', 'ووکیل': 'وکیل', 'وواریز': 'واریز',
}

pattern = re.compile('|'.join(map(re.escape, replace_dict.keys())))

def multi_replace(text):
    return pattern.sub(lambda m: replace_dict[m.group()], text)


df.to_csv("files/users_result.csv")
