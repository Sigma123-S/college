# %% [markdown]
# # Практический билет № 07 · Анализ данных

# %% [markdown]
# **ФИО, группа:** впишите свои данные

# %% [markdown]
# student_id — номер студента, attendance — посещаемость в процентах, homework — число выполненных работ из 20, study_hours — часы подготовки за неделю, passed — результат экзамена (1 — сдал, 0 — не сдал).
# 
# Поместите CSV рядом с блокнотом. В Colab загрузите data.csv через панель «Файлы». Запускайте ячейки сверху вниз. В заданиях 1–3 напишите код самостоятельно. В 4–5 замените все пропуски ____ и допишите выводы. Сохраните блокнот с результатами.

# %%
import pandas as pd
import matplotlib.pyplot as plt
file = 'data.csv'

# %% [markdown]
# ## 1. Подготовка данных · 20 баллов
# Загрузите data.csv в таблицу df. Выведите первые пять строк, типы столбцов, число пропусков по столбцам и число полных повторов. Удалите повторы. Заполните пропуски homework средним по этому столбцу после удаления повторов. Проверьте результат.

# %%
# Ваш код. Итоговую таблицу назовите df.
df = pd.read_csv(file)
print(df.head())
print(df.dtypes)
print(df.isna().sum())

print(df.duplicated().sum())

df = df.drop_duplicates()

df['homework'] = df['homework'].fillna(df['homework'].mean())

print(df.isna().sum())
print(df.duplicated().sum())
# %% [markdown]
# ## 2. Анализ данных · 10 баллов
# Найдите среднюю посещаемость, максимум часов подготовки, число и процент сдавших. Выведите ID всех, у кого посещаемость строго ниже 50%, и их количество. Объясните, почему этим студентам стоит предложить консультацию.

# %%
# Ваш код
print('Средняя посещаемость:', df['attendance'].mean())
print('Максимум часов:', df['study_hours'].max())
passed_count = (df['passed'] == 1).sum()
print('Сдали:', passed_count)
passed_percent = df['passed'].mean() * 100
print('Процент сдавших:', passed_percent)
low = df[df['attendance'] < 50]
print('ID студентов:', low['student_id'].tolist())
print('Количество:', len(low))
# %% [markdown]

# **Ваш вывод о посещаемости:** …
#Студентам с посещаемостью ниже 50% рекомендуется предложить консультацию, поскольку низкая посещаемость может свидетельствовать о недостаточном усвоении учебного материала и повышенном риске не сдать экзамен

# %% [markdown]
# ## 3. Визуализация · 10 баллов
# Постройте гистограмму посещаемости и столбчатую диаграмму числа сдавших и не сдавших. Добавьте названия, подписи осей и понятные метки классов. Запишите по одному выводу с числом для каждого графика.

# %%
# Ваши графики
plt.figure(figsize=(8, 5))

plt.hist(df['attendance'], bins=10, edgecolor='black')

plt.title('Распределение посещаемости')
plt.xlabel('Посещаемость (%)')
plt.ylabel('Количество студентов')

plt.show()

counts = df['passed'].value_counts().sort_index()

plt.figure(figsize=(8, 5))

plt.bar(
    ['Не сдали', 'Сдали'],
    [counts.get(0, 0), counts.get(1, 0)]
)

plt.title('Результаты экзамена')
plt.xlabel('Результат')
plt.ylabel('Количество студентов')

plt.show()
print('Средняя посещаемость:', round(df['attendance'].mean(), 2), '%')
print('Сдали:', counts.get(1, 0))
print('Не сдали:', counts.get(0, 0))
# %% [markdown]
# **Два вывода:** …

# %% [markdown]
# ## 4. Кластеризация и классификация · 10 баллов
# Дополните шаблон K-Means. По посещаемости и часам подготовки выделите 3 кластера. Покажите размеры групп и среднюю посещаемость. Укажите группу с самой низкой средней посещаемостью. Обучите дерево решений глубины 3 для прогноза passed.

# %%
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
# Впишите названия двух столбцов и число групп.
group_data = df[['attendance', 'study_hours']].copy()
scaled = StandardScaler().fit_transform(group_data)
km = KMeans(n_clusters=3, n_init=10, random_state=42)
group_data['cluster'] = km.fit_predict(scaled)
# Впишите метод подсчёта частот значений.
print(group_data['cluster'].value_counts())
summary = group_data.groupby('cluster')['attendance'].mean()
print(summary)

# %% [markdown]
# **Номер группы и средняя посещаемость:** …
lowest_cluster = summary.idxmin()
lowest_attendance = summary.min()

print('Группа с самой низкой посещаемостью:', lowest_cluster)
print('Средняя посещаемость:', round(lowest_attendance, 2), '%')
# %%
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Для прогноза заново читаем исходный файл. Среднее считаем только на обучении.
source = pd.read_csv(file).drop_duplicates()
features = ['attendance', 'homework', 'study_hours']
X = source[features]
y = source['passed']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)
imputer = SimpleImputer(strategy='mean')
scaler = StandardScaler()
train = scaler.fit_transform(imputer.fit_transform(X_train))
test = scaler.transform(imputer.transform(X_test))
tree3 = DecisionTreeClassifier(max_depth=3, random_state=42)
tree3.fit(train, y_train)

# %% [markdown]
# ## 5. Прогнозирование · 10 баллов
# Сравните Accuracy деревьев глубины 3 и 5 и логистической регрессии. Выберите лучший вариант, при равенстве допустим любой из лидеров. Дайте прогноз для нового студента по данным ниже. Расшифруйте прогноз, проверьте ориентир Accuracy ≥ 0,75 и дайте рекомендацию.
# Посещаемость — 87%, выполнено работ — 10, подготовка — 10 ч.

# %%
tree5 = DecisionTreeClassifier(max_depth=5, random_state=42)
tree5.fit(train, y_train)
lr = LogisticRegression(max_iter=1000)
lr.fit(train, y_train)
models = {'tree3': tree3, 'tree5': tree5, 'lr': lr}
scores = {}
for name, model in models.items():
    prediction = model.predict(test)
    scores[name] = accuracy_score(y_test, prediction)
    print(name, scores[name])

# %%
# Перенесите три числа из билета в порядке attendance, homework, study_hours.
student = pd.DataFrame([[87, 10, 10]], columns=features)
prepared = scaler.transform(imputer.transform(student))
# Введите ключ лучшей модели из словаря models.
best_name = max(scores, key=scores.get)
best = models[best_name]

print('Лучшая модель:', best_name)
print('Accuracy:', scores[best_name])
print('Ориентир Accuracy >= 0.75:',
      'достигнут' if scores[best_name] >= 0.75 else 'не достигнут')
result = best.predict(prepared)[0]
print('Прогноз', result)

# %% [markdown]
# **Ваш выбор, смысл прогноза, достижение ориентира и рекомендация преподавателю:** …
#Модель прогнозирует результат экзамена для нового студента. Значение 1 означает, что студент сдаст экзамен, значение 0 — не сдаст. 
#Для повышения вероятности успешной сдачи рекомендуется поддерживать посещаемость и регулярно выполнять домашние задания
