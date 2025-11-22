"""

Creează o aplicație web cu Streamlit care încarcă datasetul Iris(din scikit-learn), afișează statistici de bază, grafice simple și opțional antrenează un model de clasificare.

Cerințe

1) Încărcarea datelor Iris din `sklearn.datasets.load_iris()` și afișarea unui preview (primele 5 rânduri).

2) Afișarea de statistici descriptive (media, minim, maxim) pentru o coloană numerică selectată dintr-un `selectbox`.

3) Afișarea unui histogram pentru coloana numerică selectată.

4) Afișarea unui scatter plot între două coloane numeric selectate (x și y).

5) (Bonus) Antrenează rapid un model de clasificare (ex. `LogisticRegression`) cu un split train/test și afișează acuratețea.

6) (Bonus) Adaugă un filtru text pe specie (setosa/versicolor/virginica) și afișează doar rândurile care corespund.

"""

from sklearn import datasets
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
# Incarcarea datasetului Iris din scikit-learn
iris = datasets.load_iris()
# Crearea DataFrame-ului Pandas cu coloanele numerice
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names) #adauga denumirea speciei facand un matching intre valorile etichetelor speciilor si categorii
st.write(df.head()) # afisarea primelor 5 randuri in Streamlit
col_select = st.selectbox( # selectbox pentru alegerea unei coloane numerice
    "Alege o coloana:",
    iris.feature_names
)
col_data = df[col_select]
media = col_data.mean()
minim = col_data.min()
maxim = col_data.max()
st.write(f"Statistici pentru {col_select}:")
st.write("Media:", media)
st.write("Minim:", minim)
st.write("Maxim:", maxim)

fig, ax = plt.subplots()
ax.hist(col_data, color='purple', edgecolor='black')
ax.set_title(f"Histograma pentru {col_select}")
ax.set_xlabel(col_select)
ax.set_ylabel("Frecventa")
st.pyplot(fig)

x_col = st.selectbox("Alege coloana pentru axa X:", iris.feature_names)
y_col = st.selectbox("Alege coloana pentru axa Y:", iris.feature_names)
fig, ax = plt.subplots()
#plottarea fiecarei specii separat si adaugarea legenda
for species in iris.target_names:
    subset = df[df["species"] == species]
    ax.scatter(subset[x_col], subset[y_col], label=species)

ax.set_xlabel(x_col)
ax.set_ylabel(y_col)
ax.set_title(f"Scatter plot: {x_col} vs {y_col}")
ax.legend()
st.pyplot(fig)

# Pregatirea datelor
x = df[iris.feature_names]       # toate coloanele numerice
y = df["species"].cat.codes      # 0,1,2 pentru specii
# Impartirea in train/test
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.4, random_state=42
)
# Crearea si antrenarea modelului
model = LogisticRegression(max_iter=200)
model.fit(x_train, y_train)
# Prezicerea si calcularea acuratetei
y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
# Afisarea acuratetei in Streamlit
st.write(f"Acuratetea modelului Logistic Regression: {accuracy}")

# Crearea selectbox-ului pentru specie
species_options = ["Toate"] + list(iris.target_names)
selected_species = st.selectbox("Alege specia:", species_options)
# Filtrarea DataFrame-ului dupa specia selectata
if selected_species == "Toate":
    filtered_df = df  # nu filtram
else:
    filtered_df = df[df["species"] == selected_species]
# Afisarea rândurilor filtrate in Streamlit
st.write(f"Date filtrate pentru specia: {selected_species}")
st.dataframe(filtered_df)
"""
Pentru a rula programul se va utiliza in terminal(PowerShell) comanda: streamlit run, urmata de calea catre fisierul python(program.py)
"""







