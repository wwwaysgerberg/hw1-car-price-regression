import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from preprocessing import prepare_features

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title='Стоимость автомобиля', layout='wide')


@st.cache_resource
def load_bundle():
    with (BASE / 'model.pickle').open('rb') as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    return pd.read_csv(BASE / 'eda_data.csv')


def predict(frame, bundle):
    features = prepare_features(frame)
    return bundle['model'].predict(features[bundle['features']])


st.title('Оценка стоимости автомобиля')
st.caption('Учебная модель по объявлениям. Цена выражена в индийских рупиях (INR).')
try:
    bundle = load_bundle()
    data = load_data()
except FileNotFoundError:
    st.error('Сначала выполните ноутбук, чтобы создать модель и данные для графиков.')
    st.stop()
st.caption(f"Модель: {bundle['model_name']}. Средний R² на кросс-валидации: {bundle['cv_r2']:.3f}")
tab_predict, tab_eda, tab_weights = st.tabs(['Прогноз', 'Анализ данных', 'Коэффициенты'])
with tab_predict:
    mode = st.radio('Ввод данных', ['Один автомобиль', 'CSV-файл'], horizontal=True)
    if mode == 'Один автомобиль':
        with st.form('car'):
            left, right = st.columns(2)
            with left:
                year = st.number_input('Год выпуска', 1900, 2100, 2015)
                km = st.number_input('Пробег, км', 0, 10000000, 50000, step=1000)
                mileage = st.number_input('Пробег на единицу топлива, kmpl / km/kg', 0.1, 150.0, 20.0)
                engine = st.number_input('Объём двигателя, cc', 1, 20000, 1200)
                power = st.number_input('Мощность, bhp', 0.1, 3000.0, 80.0)
            with right:
                seats = st.selectbox('Число мест', sorted(data['seats'].unique()), index=sorted(data['seats'].unique()).index(5))
                fuel = st.selectbox('Топливо', sorted(data['fuel'].unique()))
                seller = st.selectbox('Продавец', sorted(data['seller_type'].unique()))
                transmission = st.selectbox('Коробка передач', sorted(data['transmission'].unique()))
                owner = st.selectbox('Владельцы', sorted(data['owner'].unique()))
            submitted = st.form_submit_button('Рассчитать цену')
        if submitted:
            frame = pd.DataFrame([{'year': year, 'km_driven': km, 'mileage': mileage, 'engine': engine, 'max_power': power, 'seats': seats, 'fuel': fuel, 'seller_type': seller, 'transmission': transmission, 'owner': owner}])
            value = float(predict(frame, bundle)[0])
            st.metric('Оценка цены, INR', f'{value:,.0f}')
            if value < 0:
                st.warning('Модель дала отрицательную цену: для этого сочетания признаков оценка ненадёжна.')
    else:
        st.write('Загрузите CSV со столбцами как в примере. Допускаются исходные строки с единицами измерения и числовые значения. Пропуски заполняются по обучающей выборке.')
        st.download_button('Скачать пример CSV', (BASE / 'example_input.csv').read_bytes(), 'example_input.csv', 'text/csv')
        uploaded = st.file_uploader('CSV с признаками', type=['csv'])
        if uploaded is not None:
            try:
                frame = pd.read_csv(uploaded)
                if frame.empty:
                    raise ValueError('CSV не содержит строк')
                result = frame.copy()
                result['predicted_price'] = predict(frame, bundle)
                st.dataframe(result, use_container_width=True)
                st.download_button('Скачать прогнозы', result.to_csv(index=False).encode('utf-8'), 'predictions.csv', 'text/csv')
                if (result['predicted_price'] < 0).any():
                    st.warning('Есть отрицательные прогнозы. Эти объекты требуют отдельной проверки.')
            except (ValueError, TypeError, pd.errors.ParserError) as error:
                st.error(str(error))
with tab_eda:
    st.write(f'В очищенной обучающей выборке {len(data)} автомобилей.')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(np.log1p(data['selling_price']), bins=40, ax=axes[0])
    axes[0].set(xlabel='log(1 + price)', title='Price distribution')
    sns.scatterplot(data=data, x='max_power', y='selling_price', alpha=0.25, ax=axes[1])
    axes[1].set(title='Power and price')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(data.select_dtypes(include='number').corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(pd.read_csv(BASE / 'metrics.csv'), use_container_width=True)
with tab_weights:
    weights = pd.DataFrame({'Признак': bundle['feature_names'], 'Коэффициент': bundle['model'].named_steps['model'].coef_})
    weights = weights.sort_values('Коэффициент', key=abs, ascending=False)
    st.bar_chart(weights.set_index('Признак'))
    st.dataframe(weights, use_container_width=True)
    st.write('Числовые признаки стандартизованы. Их коэффициент соответствует одному стандартному отклонению. Коэффициенты OneHot-признаков показывают отличие от базовой категории. Эти величины нельзя напрямую сравнивать как универсальную важность признаков.')
    st.write('Линейная модель может ошибаться на редких и дорогих автомобилях. Неизвестные категории кодируются нулями; интервалы неопределённости не рассчитываются.')
