import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import openpyxl
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

st.set_page_config(
    page_title="Protein Motif Analyzer",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 Анализатор белковых мотивов")
st.markdown("Интерактивный инструмент для анализа и прогнозирования структурных мотивов белков")

st.sidebar.header("⚙️ Панель управления")
uploaded_file = st.sidebar.file_uploader(
    "Загрузите файл данных",
    type=["csv", "xlsx"]
)

st.sidebar.markdown("---")
st.sidebar.write("Пример ожидаемых столбцов:")
st.sidebar.caption("motif_len, motif_type, motif_start, motif_end, organism")

if uploaded_file is None:
    st.info("Загрузите CSV- или Excel-файл слева, чтобы начать работу.")
    st.stop()

try:
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".csv"):
        try:
            df = pd.read_csv(uploaded_file)
        except Exception:
            uploaded_file.seek(0)
            try:
                df = pd.read_csv(uploaded_file, sep=";")
            except Exception:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, sep=None, engine="python")

    elif file_name.endswith(".xlsx"):
        df = pd.read_excel(uploaded_file)

    else:
        st.error("Поддерживаются только файлы CSV и XLSX.")
        st.stop()

except Exception as e:
    st.error(f"Ошибка при чтении файла: {e}")
    st.stop()

st.subheader("📋 Предпросмотр данных")
st.dataframe(df.head(10), use_container_width=True)

st.subheader("🧹 Обработка данных")
initial_shape = df.shape
df = df.drop_duplicates().dropna(how="all")
st.write(f"Размер данных до очистки: {initial_shape}")
st.write(f"Размер данных после очистки: {df.shape}")

if df.empty:
    st.error("После очистки данных не осталось строк.")
    st.stop()

filtered_df = df.copy()

# Фильтр по organism
if "organism" in filtered_df.columns:
    organism_series = filtered_df["organism"].dropna().astype(str)
    organism_options = sorted(organism_series.unique().tolist())

    if organism_options:
        selected_organisms = st.sidebar.multiselect(
            "Фильтр по организму",
            options=organism_options,
            default=[]
        )
        if selected_organisms:
            filtered_df = filtered_df[
                filtered_df["organism"].astype(str).isin(selected_organisms)
            ]

# Фильтр по motif_len
if "motif_len" in filtered_df.columns:
    filtered_df["motif_len"] = pd.to_numeric(filtered_df["motif_len"], errors="coerce")
    valid_len = filtered_df["motif_len"].dropna()

    if not valid_len.empty:
        min_len = int(valid_len.min())
        max_len = int(valid_len.max())

        selected_range = st.sidebar.slider(
            "Фильтр по длине мотива",
            min_value=min_len,
            max_value=max_len,
            value=(min_len, max_len)
        )

        filtered_df = filtered_df[
            filtered_df["motif_len"].between(selected_range[0], selected_range[1], inclusive="both")
        ]

st.subheader("📊 Данные после фильтрации")
st.write(f"Количество строк: {len(filtered_df)}")
st.dataframe(filtered_df.head(20), use_container_width=True)

if filtered_df.empty:
    st.warning("После применения фильтров данных не осталось.")
    st.stop()

st.subheader("📈 Визуализация")
col1, col2 = st.columns(2)

with col1:
    if "motif_len" in filtered_df.columns and filtered_df["motif_len"].dropna().shape[0] > 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        filtered_df["motif_len"].dropna().hist(ax=ax, bins=25)
        ax.set_title("Распределение длины мотива")
        ax.set_xlabel("Длина мотива")
        ax.set_ylabel("Количество")
        st.pyplot(fig)
    else:
        st.info("Нет столбца motif_len для построения гистограммы.")

with col2:
    if "motif_type" in filtered_df.columns and filtered_df["motif_type"].dropna().shape[0] > 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        filtered_df["motif_type"].astype(str).value_counts().head(10).plot(kind="bar", ax=ax)
        ax.set_title("Топ-10 типов мотивов")
        ax.set_xlabel("Тип мотива")
        ax.set_ylabel("Количество")
        st.pyplot(fig)
    else:
        st.info("Нет столбца motif_type для построения графика.")

if "organism" in filtered_df.columns and filtered_df["organism"].dropna().shape[0] > 0:
    fig, ax = plt.subplots(figsize=(10, 4))
    filtered_df["organism"].astype(str).value_counts().head(10).plot(kind="bar", ax=ax)
    ax.set_title("Топ-10 организмов")
    ax.set_xlabel("Организм")
    ax.set_ylabel("Количество")
    st.pyplot(fig)

st.subheader("🤖 Модель машинного обучения")

candidate_features = ["motif_len", "motif_start", "motif_end"]
available_features = [col for col in candidate_features if col in filtered_df.columns]
target = "motif_type"

st.write("Используемые признаки:", available_features if available_features else "не найдены")

if target not in filtered_df.columns:
    st.error("В данных нет столбца motif_type. Модель построить нельзя.")
    st.stop()

if not available_features:
    st.error("В данных нет подходящих числовых признаков: motif_len, motif_start, motif_end.")
    st.stop()

model_df = filtered_df[available_features + [target]].copy()

for col in available_features:
    model_df[col] = pd.to_numeric(model_df[col], errors="coerce")

model_df[target] = model_df[target].astype(str)
model_df = model_df.dropna()

if len(model_df) < 20:
    st.warning("Слишком мало данных после очистки для обучения модели.")
    st.stop()

X = model_df[available_features]
y = model_df[target]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
st.success(f"Точность модели: {accuracy:.2f}")

st.subheader("🎯 Прогноз типа мотива")

input_data = {}
input_cols = st.columns(len(available_features))

for idx, feature in enumerate(available_features):
    min_val = float(X[feature].min())
    max_val = float(X[feature].max())
    default_val = float(X[feature].median())

    with input_cols[idx]:
        input_data[feature] = st.number_input(
            f"{feature}",
            min_value=min_val,
            max_value=max_val,
            value=default_val
        )

if st.button("Предсказать", use_container_width=True):
    input_df = pd.DataFrame([input_data])
    pred_encoded = model.predict(input_df)[0]
    pred_label = label_encoder.inverse_transform([pred_encoded])[0]

    st.subheader("✅ Результат прогноза")
    st.info(f"Предсказанный тип мотива: **{pred_label}**")

st.subheader("📝 Краткий вывод")
st.write(
    "Приложение позволяет загружать датасет, фильтровать его, строить визуализации "
    "и получать прогноз типа структурного мотива на основе числовых признаков."
)