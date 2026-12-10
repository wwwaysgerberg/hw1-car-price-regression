import numpy as np
import pandas as pd


def prepare_features(data):
    frame = data.copy()
    required = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'seats', 'fuel', 'seller_type', 'transmission', 'owner']
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError('Отсутствуют столбцы: ' + ', '.join(missing))
    for column in ['mileage', 'engine', 'max_power']:
        frame[column] = pd.to_numeric(frame[column].astype('string').str.extract(r'([-+]?\d*\.?\d+)', expand=False), errors='coerce').astype(float)
    for column in ['year', 'km_driven', 'seats']:
        original = frame[column]
        frame[column] = pd.to_numeric(original, errors='coerce')
        if (original.notna() & frame[column].isna()).any():
            raise ValueError('Некорректное числовое значение: ' + column)
    numeric = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']
    if np.isinf(frame[numeric].to_numpy(dtype=float)).any():
        raise ValueError('Бесконечные значения недопустимы')
    if (frame[numeric] < 0).any().any():
        raise ValueError('Числовые признаки не могут быть отрицательными')
    for column in ['fuel', 'seller_type', 'transmission', 'owner']:
        frame[column] = frame[column].astype(object).where(frame[column].notna(), np.nan)
    return frame[required]
