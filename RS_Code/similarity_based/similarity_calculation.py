import random
import numpy as np
import pandas as pd

from scipy.stats import pearsonr


df = pd.read_csv('files/tfidf.csv', encoding='utf-8')
df.dropna(subset=['lawyer_date_license', 'tfidf_user_final'], inplace=True)


def sim(applicant, row, x):
    applicant_user_description = str(
        applicant['tfidf_user_final'].values.tolist()[0])
    user_description = str(row['tfidf_user_final'])
    applicant_user_description = applicant_user_description.replace("[", "")
    applicant_user_description = applicant_user_description.replace("]", "")

    user_description = user_description.replace("[", "")
    user_description = user_description.replace("]", "")

    user_description = user_description.split(',')
    applicant_user_description = applicant_user_description.split(',')

    user_description = list(map(float, user_description))
    applicant_user_description = list(map(float, applicant_user_description))

    sim_score_description, _ = pearsonr(
        user_description, applicant_user_description)

    applicant_user_type_lawyer = applicant['user_type_lawyer'].values.tolist()[
        0]
    applicant_user_type_Moshaver = applicant['user_type_Moshaver'].values.tolist()[
        0]
    applicant_user_type_Moshaver_Vakil = applicant['user_type_Moshaver_Vakil'].values.tolist()[
        0]
    applicant_user_type_Moshaver_gharardad = applicant['user_type_Moshaver_gharardad'].values.tolist()[
        0]
    applicant_user_type_Eslah_gharardad = applicant['user_type_Eslah_gharardad'].values.tolist()[
        0]
    applicant_user_type_Barresy_gharardad = applicant['user_type_Barresy_gharardad'].values.tolist()[
        0]
    applicant_user_type_dadkhast = applicant['user_type_dadkhast'].values.tolist()[
        0]
    applicant_user_type_ezharname = applicant['user_type_ezharname'].values.tolist()[
        0]
    applicant_user_type_shekvaye = applicant['user_type_shekvaye'].values.tolist()[
        0]
    applicant_user_type_layehe = applicant['user_type_layehe'].values.tolist()[
        0]
    applicant_user_Latitude = applicant['user_Latitude'].values.tolist()[0]
    applicant_user_longitude = applicant['user_longitude'].values.tolist()[0]

    user_type_lawyer = row['user_type_lawyer']
    user_type_Moshaver = row['user_type_Moshaver']
    user_type_Moshaver_Vakil = row['user_type_Moshaver_Vakil']
    user_type_Moshaver_gharardad = row['user_type_Moshaver_gharardad']
    user_type_Eslah_gharardad = row['user_type_Eslah_gharardad']
    user_type_Barresy_gharardad = row['user_type_Barresy_gharardad']
    user_type_dadkhast = row['user_type_dadkhast']
    user_type_ezharname = row['user_type_ezharname']
    user_type_shekvaye = row['user_type_shekvaye']
    user_type_layehe = row['user_type_layehe']
    user_Latitude = row['user_Latitude']
    user_longitude = row['user_longitude']

    user_vector = [user_type_lawyer, user_type_Moshaver, user_type_Moshaver_Vakil, user_type_Moshaver_gharardad, user_type_Eslah_gharardad,
                   user_type_Barresy_gharardad, user_type_dadkhast, user_type_ezharname, user_type_shekvaye, user_type_layehe, user_Latitude, user_longitude]

    applicant_vector = [applicant_user_type_lawyer, applicant_user_type_Moshaver, applicant_user_type_Moshaver_Vakil, applicant_user_type_Moshaver_gharardad, applicant_user_type_Eslah_gharardad,
                        applicant_user_type_Barresy_gharardad, applicant_user_type_dadkhast, applicant_user_type_ezharname, applicant_user_type_shekvaye, applicant_user_type_layehe, applicant_user_Latitude, applicant_user_longitude]

    sim_score_num, _ = pearsonr(user_vector, applicant_vector)

    sim_score = (x*sim_score_num)+((1-x)*sim_score_description)
    return sim_score




def rate_applicant(applicant_id, x):
    applicant = df[df['applicant_id'] == applicant_id]
    applicant_user_id = applicant['user_id'].values.tolist()[0]
    applicant_lawyer_id = applicant['lawyer_id'].values.tolist()[0]
    applicants = df[df['lawyer_id'] == applicant_lawyer_id]
    s, m = 0, 0
    for index, row in applicants.iterrows():
        if applicant_user_id != row['user_id']:
            if type(row['comment_final']) == float:
                similarity = sim(applicant, row, x)
                s = s+(similarity*row['comment_point'])
                m = m+similarity
            else:
                similarity = sim(applicant, row, x)
                s = s+((similarity*row['comment_label'])*0.15) + \
                    ((similarity*row['comment_point'])*0.85)
                m = m+similarity
    if m != 0:
        return s/m
    else:
        return 2.5


def evaluate(x):
    pre_rates = []
    real_rates = []
    for index, row in df.iterrows():
        pre_rate = rate_applicant(row['applicant_id'], x)
        real_rate = row['comment_point']
        pre_rates.append(pre_rate)
        real_rates.append(real_rate)


    pre_rates = np.array(pre_rates)
    real_rates = np.array(real_rates)

    dot_product = np.dot(pre_rates, real_rates)

    magnitude1 = np.sqrt(np.sum(pre_rates**2))
    magnitude2 = np.sqrt(np.sum(real_rates**2))

    cosine_similarity = dot_product / (magnitude1 * magnitude2)

    return cosine_similarity


# genetic
def fitness_function(chromosome):
    return evaluate(float(chromosome/10))


min_chromosome_value = 1
max_chromosome_value = 10

chromosome_length = 10
population_size = 25
mutation_rate = 0.1

population = [[random.randint(min_chromosome_value, max_chromosome_value)
               for _ in range(chromosome_length)] for _ in range(population_size)]

num_generations = 25
for generation in range(num_generations):
    fitness_values = [fitness_function(
        sum(individual)/chromosome_length) for individual in population]

    parents = []
    for i in range(population_size):
        tournament = random.sample(range(population_size), k=2)
        if fitness_values[tournament[0]] > fitness_values[tournament[1]]:
            parents.append(population[tournament[0]])
        else:
            parents.append(population[tournament[1]])

    offspring = []
    for i in range(population_size):
        parent1 = parents[random.randint(0, population_size - 1)]
        parent2 = parents[random.randint(0, population_size - 1)]
        crossover_point = random.randint(1, chromosome_length - 1)
        child = parent1[:crossover_point] + parent2[crossover_point:]
        for j in range(chromosome_length):
            if random.random() < mutation_rate:
                child[j] = random.randint(
                    min_chromosome_value, max_chromosome_value)
        offspring.append(child)

    population = offspring

best_individual = max(
    population, key=lambda x: fitness_function(sum(x)/chromosome_length))
best_score = fitness_function(sum(best_individual)/chromosome_length)

result = sum(best_individual)/chromosome_length * 10
print("The best score is:", best_score)
print("The result is:", result)
